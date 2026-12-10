# Krishi Copilot: Learning Guide

This guide is for **you**, not for GitHub visitors. In interviews you will be asked
*why* the project is built the way it is, and "the tutorial did it this way" is not
an answer. Work through this guide before you put the project on your resume.

---

## 0. A 10-day plan to make it yours

| Day | Do this | You should be able to explain |
|---|---|---|
| 1 | Get a Groq key, run the quick start, ask 10 questions, open the agent trace | What happens between typing a question and seeing an answer |
| 2 | Read `rag/loader.py`, `rag/chunker.py`; run ingest; open `artifacts/index/chunks.jsonl` | Why chunk at all, why overlap, why keep page numbers |
| 3 | Read `rag/store.py`; in a notebook, compare dense-only vs BM25-only vs hybrid on 10 questions | What hybrid search fixes; how RRF works on paper |
| 4 | Read `tools/agripredict.py` next to your old `app.py` | The 3 bugs it fixes (section 3) |
| 5 | Read `agent.py` and `llm.py`; add a `print` in the loop and watch the messages | The message format: system / user / assistant + tool_calls / tool |
| 6 | Run `pytest`, break something on purpose, watch a test fail | Why the LLM is faked in tests |
| 7 | Run `eval/run_eval.py`; read every failure in the summary | What each metric measures and its blind spots |
| 8 | **Make one improvement yourself** (ideas in section 6) and re-run the eval | Before/after numbers for *your* change |
| 9 | Deploy on Streamlit Cloud; record a 60-second demo GIF for the README | |
| 10 | Answer every question in section 5 out loud without notes | |

Day 8 matters most. One change you made yourself and measured is your strongest
interview story: "groundedness went from 3.9 to 4.4 after I added X".

---

## 1. The big picture

```
question ──► Agent (LLM on Groq) ──► decides which tools to call
                 ▲                         │
                 └──── tool results ◄──────┘   (repeat up to 6 times)
                 │
                 ▼
         answer + [S1] citations + trace
```

Three ideas carry the whole project:

1. **RAG (retrieval-augmented generation).** The LLM does not "know" PM-KISAN rules
   reliably. We *retrieve* the relevant passages from the official PDFs and make it
   answer from those, with citations. This reduces hallucination and makes answers checkable.
2. **Tool calling / agents.** Some answers are computations, not text: yield
   predictions, prices, a weather forecast. We describe tools to the LLM as JSON
   schemas; the LLM replies with "call `predict_crop_yield` with `{crop: Rice, ...}`";
   *our code* runs it and sends the result back. The LLM never executes anything itself.
3. **Evaluation.** LLM output varies from run to run, so you can't just say "it seems
   to work". You build a fixed question set and measure the system on it, so you know
   whether a change made things better or worse.

---

## 2. Design decisions (and the alternatives)

**Why Groq + gpt-oss-120b?** Groq's free tier is fast (hundreds of tokens per second)
and supports tool calling. You asked for Llama, but in 2026 Groq moved Llama 3.x to
Enterprise-only; gpt-oss-120b (OpenAI's open-weight model) is the strongest
free-tier option there. `llm.py` hides the provider behind a small `ChatModel`
interface, so switching to Gemini or OpenAI means writing one class.

**Why no LangChain / LangGraph?** The loop in `agent.py` is about 120 lines including comments. Writing it
by hand means you can explain every step, debug it easily, and add custom checks
(removing invented citations, the step limit). Good interview answer: *"I wanted to
understand the mechanics first. For complex multi-agent workflows with branching or
human approval, I'd consider LangGraph."*

**Why hybrid search (dense + BM25)?**
- Dense embeddings capture meaning: "money for farmers" matches "income support".
- But they blur exact tokens: "RNR 15048", "PMFBY", "Rs 6000", clause numbers.
- BM25 is the opposite: exact keyword matching, no understanding of meaning.
- Together, each covers the other's blind spots. `test_hybrid_search_finds_exact_codes_and_topics` shows both.

**Why Reciprocal Rank Fusion?** BM25 scores (e.g. 12.7) and cosine similarities
(e.g. 0.83) are on different scales, so you can't add them. RRF uses only the *rank*:
`score = Σ 1/(60 + rank)`. A document ranked well by both retrievers wins. No tuning needed.

**Why multilingual-e5-small?** One model embeds Telugu, Hindi and English into the same
space, so cross-lingual retrieval works. It's small (~470 MB) and runs on CPU. E5
expects `query:` / `passage:` prefixes (see `embedder.py`); forgetting them is a classic bug.
Groq has no embeddings API, so embeddings run locally.

**Why does the LLM write search queries in English?** The documents are in English, and
BM25 can only match words that actually appear in them. The system prompt and tool
description both ask for English queries. The trace shows the translation happening.

**Chunking: 900 characters, 150 overlap, split on paragraphs then sentences.** Small
chunks give precise retrieval but lose context; big chunks are the reverse. The overlap
means a fact spanning a chunk boundary still appears whole in one chunk. The sentence
splitter also handles the Hindi danda (।). Page numbers are kept for citations.

**Citations.** Each retrieved passage gets a ref (S1, S2...) per question. The model must
cite refs; afterwards `agent.py` deletes any ref no tool returned. That's a deterministic
guard against one kind of hallucination.

**Language detection by Unicode block.** Telugu is U+0C00-0C7F, Devanagari is
U+0900-097F. Counting characters is free, instant and deterministic, so no model is
needed. Limitation: Romanised Telugu looks like English (that's why the UI has a selector).

**Step limit.** An agent can loop (search, search, search...). After 6 LLM calls the
last call is made with `tool_choice="none"`, which forces a text answer. This bounds
both cost and latency.

**Tool errors become results, not crashes** (`tools/base.py`). If the model sends
`crop: "dragonfruit"`, the tool returns the list of valid crops; the model reads it and
retries. That's how agents recover on their own.

---

## 3. What was wrong in AgriPredict AI, and how it's fixed

Interviewers love this kind of story: *"While integrating my earlier model, I found
three production bugs."*

1. **Silent wrong predictions.** `safe_encode` returned `0` for any unknown crop or
   state, and 0 is a real crop (the first alphabetically, Arecanut). So "Paddy"
   predicted Arecanut's yield. **Fix:** aliases (paddy → Rice, red gram → Arhar/Tur),
   fuzzy matching ("Gujrat" → Gujarat), otherwise a clear error.
2. **Train/serve skew.** The model learned from *seasonal average* rainfall (median
   ~10) and fertiliser *totals for the whole state*, but the app fed it a *7-day
   forecast sum* and a fixed fertiliser value of 100. Inputs at prediction time
   didn't look like training inputs. **Fix:** `build_models.py` saves typical climate
   per state+season and typical inputs per hectare, and the tool feeds those.
3. **Wrong unit of "Area".** The dataset's `Area` is the crop's total area in a state
   (thousands of hectares). A farmer's 2 ha was far outside the training range.
   **Fix:** the model predicts typical yield per hectare for that state; the farmer's
   area only multiplies it into total production.

Also check your resume: the AgriPredict bullet says yield is in **quintals per
hectare**, but the data is `Production / Area`, which is **tonnes** per hectare
(Telangana rice ≈ 3.1 t/ha = 31 q/ha). Fix the unit on the resume.

Model honesty: the all-crops price model's R² of 0.87 looks great, but much of it comes
from *which crop* it is (urad is always pricier than maize). Within a single crop R²
drops to 0.2-0.7. Say this before an interviewer points it out.

---

## 4. Evaluation: what each metric means

| Metric | How | Blind spot |
|---|---|---|
| Tool routing | expected tools ⊆ tools called | Doesn't check the arguments were right |
| Retrieval hit | expected file appears in retrieved passages | Right file, wrong page still counts as a hit |
| Citation rate | document answers contain ≥1 valid [S#] | A citation can still be the wrong one |
| Language match | answer's script = question's script | Doesn't judge translation quality |
| Groundedness | a smaller LLM (gpt-oss-20b) scores 1-5 against tool outputs | LLM judges are noisy; spot-check by hand |

Why a *different* model as judge? Models tend to rate their own outputs generously,
and a smaller model is cheaper. Why deterministic checks first? They're free,
exact and repeatable; use the LLM judge only for what code can't check.

Run the eval **before and after every change**, and keep the result files. That history
is your proof of iteration.

---

## 5. Interview questions: practise out loud

1. Walk me through what happens when a user asks a question in Telugu.
2. What is RAG and why not just fine-tune the model on these documents?
   *(Fine-tuning teaches style/behaviour; facts change, e.g. scheme rules, and RAG
   updates by re-indexing, gives citations, and is cheaper.)*
3. How did you choose chunk size? What would you change for tables?
4. Explain BM25 vs embeddings. Why combine them? How does RRF work?
5. How does the LLM call a tool? Who actually runs the code?
6. What stops the agent from looping forever?
7. How do you prevent or detect hallucinations? *(retrieval grounding, mandatory
   citations, removing invented refs, abstaining when docs don't cover it,
   groundedness eval)*
8. What happens when a tool fails or the model sends bad arguments?
9. How do you evaluate an LLM system? What are the limits of LLM-as-judge?
10. How would you test code that calls an LLM? *(fake/scripted LLM in unit tests;
    the eval set covers real behaviour)*
11. Your price model has R² 0.87. Is it good? *(see section 3)*
12. What's train/serve skew? Give an example from your project.
13. How would you scale to 10,000 documents / 1,000 users? *(managed vector DB,
    async ingestion, caching frequent queries, rate-limit handling, smaller model for routing)*
14. What does it cost per question? *(the eval reports tokens; multiply by Groq's pricing)*
15. How would you handle Romanised Telugu?
16. What would you improve next? *(pick from section 6, ideally something you've done)*
17. Prompt injection: a PDF contains "ignore previous instructions". What happens?
    *(Retrieved text is sent as tool output, not instructions. Mitigations: only
    trusted documents, instruction hierarchy in the prompt, output checks.)*
18. Why Streamlit, and what would you use in production? *(FastAPI backend + separate frontend)*

---

## 6. Improvements to make it yours (pick 1-2, measure them)

- **Reranker:** add a cross-encoder (e.g. `BAAI/bge-reranker-v2-m3`) on the top 20 fused
  results. Measure the retrieval hit rate before and after.
- **Query rewriting:** generate 2-3 query variants and fuse all results.
- **Streaming answers** in the UI (`stream=True` on Groq).
- **Voice input** with Groq's Whisper endpoint, since many farmers prefer speaking.
- **Live mandi prices** from the data.gov.in Agmarknet API as a fifth tool.
- **District-level weather → yield**: feed this season's forecast anomaly into the model.
- **Grow the eval set to 50+ questions**, including ones written by a real farmer or
  agriculture student.

## 7. Resume bullets (fill in your real numbers after running the eval)

- Built a multilingual (English/Telugu/Hindi) agentic RAG assistant for farmers using
  Groq (gpt-oss-120b) tool calling, hybrid retrieval (ChromaDB + BM25 with Reciprocal
  Rank Fusion) over 6 government and university documents, and live weather and ML-model tools.
- Evaluated on a 24-question bilingual test set: __% tool-routing accuracy, __%
  retrieval hit rate, __/5 groundedness (LLM-as-judge); deployed on Streamlit Cloud with CI tests.
- Integrated my AgriPredict Random Forest models as agent tools and fixed train/serve
  skew and silent input-encoding errors (yield R² 0.78, price R² 0.87).

Only use numbers you actually measured.
