"""Evaluate Krishi Copilot on a fixed question set.

    python eval/run_eval.py                 # full run (uses Groq)
    python eval/run_eval.py --limit 5       # quick smoke run
    python eval/run_eval.py --no-judge      # skip the LLM judge (cheaper)

Metrics, per question and averaged:
  tool_routing     expected tools were called (or no tools, for off-topic questions)
  retrieval_hit    the expected document appears in the retrieved passages
  cited            the answer cites at least one source (document questions)
  language_match   the answer is written in the question's language (script check)
  groundedness     LLM judge, 1-5: is every claim supported by tool outputs?
  latency, tokens

Deterministic checks come first; the LLM judge is used only for what code cannot check.
Outputs: eval/results/<timestamp>.csv and a markdown summary next to it.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from krishi import build_agent, get_settings  # noqa: E402
from krishi.agent import AgentResult  # noqa: E402
from krishi.language import detect_language  # noqa: E402

HERE = Path(__file__).parent

JUDGE_PROMPT = """You are grading an agricultural assistant's answer for groundedness.

QUESTION:
{question}

EVIDENCE (everything the assistant's tools returned):
{evidence}

ANSWER:
{answer}

Score 1-5:
5 = every factual claim is supported by the evidence (or the answer correctly says the
    evidence does not contain the answer)
4 = minor unsupported detail that does not change the advice
3 = some claims unsupported
2 = important claims unsupported or contradicted
1 = mostly made up or contradicts the evidence
Generic safety advice (e.g. "read the label", "contact an extension officer") is fine.
Return JSON only: {{"score": <1-5>, "reason": "<one sentence>"}}"""


# ----------------------------------------------------------------- scoring
def score_tool_routing(expected: list[str], used: list[str]) -> bool:
    if not expected:                       # off-topic: should not call tools
        return len(used) == 0
    return set(expected).issubset(set(used))


def score_retrieval(expected_source: str | None, result: AgentResult) -> bool | None:
    if not expected_source:
        return None
    return any(expected_source.lower() in s["source"].lower() for s in result.retrieved.values())


def score_language(expected: str, answer: str) -> bool:
    return detect_language(answer) == expected


def evidence_text(result: AgentResult, limit: int = 12000) -> str:
    parts = [f"[{s.tool}] {json.dumps(s.result, ensure_ascii=False, default=str)}" for s in result.steps]
    return ("\n\n".join(parts) or "(no tools were called)")[:limit]


def judge(llm, question: str, result: AgentResult) -> tuple[int | None, str]:
    prompt = JUDGE_PROMPT.format(question=question, evidence=evidence_text(result),
                                 answer=result.answer)
    try:
        resp = llm.chat([{"role": "user", "content": prompt}], json_mode=True)
        data = json.loads(resp.content)
        return int(data["score"]), str(data.get("reason", ""))
    except Exception as exc:
        return None, f"judge failed: {exc}"


# ----------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, default=HERE / "questions.jsonl")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-judge", action="store_true")
    args = ap.parse_args()

    s = get_settings()
    agent = build_agent(s)
    judge_llm = None
    if not args.no_judge:
        from krishi.llm import GroqChat

        # A different, smaller model as judge reduces self-preference bias and cost.
        judge_llm = GroqChat(s.judge_model, temperature=0.0, reasoning_effort="low")

    items = [json.loads(line) for line in args.questions.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    items = items[:args.limit] if args.limit else items

    rows = []
    for i, q in enumerate(items, 1):
        res = agent.run(q["question"])
        g_score, g_reason = judge(judge_llm, q["question"], res) if judge_llm else (None, "")
        row = {
            "id": q["id"], "category": q["category"], "language": q["language"],
            "question": q["question"],
            "tools_expected": "|".join(q.get("expected_tools", [])),
            "tools_used": "|".join(res.tools_used),
            "tool_routing": score_tool_routing(q.get("expected_tools", []), res.tools_used),
            "retrieval_hit": score_retrieval(q.get("expected_source"), res),
            "cited": bool(res.sources) if q["category"] == "documents" else None,
            "language_match": score_language(q["language"], res.answer),
            "groundedness": g_score, "judge_reason": g_reason,
            "latency_s": round(res.latency_ms / 1000, 2),
            "tokens": sum(res.usage.values()), "llm_calls": res.llm_calls,
            "answer": res.answer,
        }
        rows.append(row)
        flag = "ok " if row["tool_routing"] and row["language_match"] else "!! "
        print(f"{flag}{i:2d}/{len(items)} {q['id']:<14} tools={row['tools_used'] or '-':<45} "
              f"grounded={g_score} {row['latency_s']}s")

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M")
    csv_path = out_dir / f"{stamp}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = summarise(rows, s.model)
    (out_dir / f"{stamp}.md").write_text(summary, encoding="utf-8")
    print("\n" + summary)
    print(f"Saved {csv_path}")


def _rate(rows: list[dict], key: str) -> str:
    vals = [r[key] for r in rows if r[key] is not None]
    return f"{100 * sum(vals) / len(vals):.0f}% ({sum(vals)}/{len(vals)})" if vals else "n/a"


def summarise(rows: list[dict], model: str) -> str:
    g = [r["groundedness"] for r in rows if r["groundedness"] is not None]
    lat = [r["latency_s"] for r in rows]
    lines = [
        f"# Krishi Copilot eval - {dt.date.today()} - model `{model}`", "",
        "| Metric | Result |", "|---|---|",
        f"| Questions | {len(rows)} |",
        f"| Tool routing accuracy | {_rate(rows, 'tool_routing')} |",
        f"| Retrieval hit rate | {_rate(rows, 'retrieval_hit')} |",
        f"| Citation rate (document Qs) | {_rate(rows, 'cited')} |",
        f"| Language match | {_rate(rows, 'language_match')} |",
        f"| Mean groundedness (1-5) | {statistics.mean(g):.2f} |" if g else "| Mean groundedness | n/a |",
        f"| Median latency | {statistics.median(lat):.1f}s |",
        f"| Mean tokens / question | {statistics.mean(r['tokens'] for r in rows):.0f} |", "",
        "## By category", "", "| Category | n | Tool routing | Language |", "|---|---|---|---|",
    ]
    for cat in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == cat]
        lines.append(f"| {cat} | {len(sub)} | {_rate(sub, 'tool_routing')} | {_rate(sub, 'language_match')} |")
    fails = [r for r in rows if not r["tool_routing"] or not r["language_match"]
             or (r["groundedness"] is not None and r["groundedness"] <= 3)]
    if fails:
        lines += ["", "## Failures to inspect", ""]
        lines += [f"- **{r['id']}**: tools {r['tools_used'] or 'none'} (expected "
                  f"{r['tools_expected'] or 'none'}), grounded={r['groundedness']} {r['judge_reason']}"
                  for r in fails]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
