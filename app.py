"""Krishi Copilot - Streamlit chat UI.   Run:  streamlit run app.py"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import streamlit as st

from krishi import build_agent, get_settings
from krishi.language import LANGUAGES

st.set_page_config(page_title="Krishi Copilot", page_icon="🌾", layout="wide")
S = get_settings()

# Streamlit Cloud puts secrets in st.secrets; locally a .env / shell variable works.
try:
    if "GROQ_API_KEY" in st.secrets and not os.getenv("GROQ_API_KEY"):
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:   # no secrets file locally
    pass
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

EXAMPLES = {
    "en": ["What is the expected rice yield in Telangana this Kharif for 2 acres?",
           "Who is not eligible for PM-KISAN?",
           "Should I spray pesticide on my cotton in Warangal this week?"],
    "te": ["తెలంగాణలో ఖరీఫ్ సీజన్‌లో వరి దిగుబడి ఎంత ఉంటుంది?",
           "పీఎం కిసాన్ పథకం కింద రైతులకు ఏడాదికి ఎంత డబ్బు వస్తుంది?",
           "వచ్చే వారం వరంగల్‌లో వర్షం పడుతుందా?"],
    "hi": ["महाराष्ट्र में नवंबर में मक्का का भाव क्या रहेगा?",
           "फसल बीमा योजना में किसान को कितना प्रीमियम देना होता है?",
           "अगले हफ्ते पटना में मौसम कैसा रहेगा?"],
}


@st.cache_resource(show_spinner=False)
def get_agent():
    if not Path(S.bundle_path).exists():
        # First launch (e.g. on Streamlit Cloud): train the compact models (~1 min).
        with st.spinner("First run: training AgriPredict models (about a minute)..."):
            subprocess.run([sys.executable, "scripts/build_models.py", "--compact"], check=True)
    if not (Path(S.index_dir) / "chunks.jsonl").exists() and any(Path(S.docs_dir).glob("*.pdf")):
        with st.spinner("First run: indexing documents..."):
            subprocess.run([sys.executable, "scripts/ingest.py"], check=True)
    return build_agent(S)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🌾 Krishi Copilot")
    st.caption("Scheme rules, crop practices, yield and price estimates, and live weather. "
               "English · తెలుగు · हिन्दी")
    lang_label = st.selectbox("Answer language", ["Auto-detect", *LANGUAGES.values()])
    lang = None if lang_label == "Auto-detect" else {v: k for k, v in LANGUAGES.items()}[lang_label]
    show_trace = st.toggle("Show how I got the answer", value=True)
    if st.button("New conversation"):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.caption(f"Model: `{S.model}` on Groq")

if not os.getenv("GROQ_API_KEY"):
    st.error("Set GROQ_API_KEY (free at console.groq.com/keys) in `.env` or Streamlit secrets.")
    st.stop()

try:
    agent = get_agent()
except Exception as exc:
    st.error(f"Startup failed: {exc}")
    st.stop()

with st.sidebar:
    st.caption(f"Tools: {', '.join(agent.tools)}")

if "messages" not in st.session_state:
    st.session_state.messages = []


def render_extras(msg: dict) -> None:
    if msg.get("sources"):
        with st.expander(f"Sources ({len(msg['sources'])})"):
            for ref, src in msg["sources"].items():
                st.markdown(f"**[{ref}] {src['source']}, page {src['page']}**")
                st.caption(src["text"][:600] + ("..." if len(src["text"]) > 600 else ""))
    if show_trace and msg.get("steps"):
        with st.expander(f"Agent trace: {len(msg['steps'])} tool call(s), "
                         f"{msg['latency_ms'] / 1000:.1f}s, {msg['tokens']} tokens"):
            for i, step in enumerate(msg["steps"], 1):
                st.markdown(f"**{i}. `{step['tool']}`** ({step['ms']} ms)")
                st.json({"arguments": step["arguments"], "result": step["result"]}, expanded=False)


# ---------------------------------------------------------------- chat
if not st.session_state.messages:
    st.markdown("### Ask about schemes, crops, prices or weather")
    cols = st.columns(3)
    for col, (code, qs) in zip(cols, EXAMPLES.items()):
        with col:
            st.caption(LANGUAGES[code])
            for q in qs:
                if st.button(q, key=q, use_container_width=True):
                    st.session_state.pending = q
                    st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_extras(msg)

question = st.chat_input("Type your question in English, Telugu or Hindi")
question = question or st.session_state.pop("pending", None)
if question:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                res = agent.run(question, history=history, language=lang)
            except Exception as exc:
                st.error(f"Something went wrong: {exc}")
                st.stop()
        msg = {"role": "assistant", "content": res.answer, "sources": res.sources,
               "steps": [s.__dict__ for s in res.steps], "latency_ms": res.latency_ms,
               "tokens": sum(res.usage.values())}
        st.markdown(res.answer)
        render_extras(msg)
    st.session_state.messages.append(msg)
