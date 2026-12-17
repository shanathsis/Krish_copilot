ve# 🌾 Krishi Copilot

**A multilingual AI assistant for Indian farmers.** Ask in English, Telugu or Hindi
about government schemes, crop practices, expected yield, market prices or the
weather. Krishi Copilot answers from official documents with citations, calls
ML models for yield and price estimates, and fetches a live weather forecast.

> **Live demo:**  https://krishcopilot.streamlit.app/· **Eval results:** _add after running `eval/run_eval.py`_

<!-- Add a screenshot or GIF here: docs/demo.gif -->

## What it does

| Ask | What happens |
|---|---|
| "Who is not eligible for PM-KISAN?" | Searches the official guidelines (hybrid RAG) and answers with page citations |
| "తెలంగాణలో ఖరీఫ్‌లో వరి దిగుబడి ఎంత?" | Calls the yield model (Random Forest, R² 0.78) and answers in Telugu |
| "महाराष्ट्र में नवंबर में मक्का का भाव?" | Calls the price model trained on 127k mandi records (2021-2026) |
| "Should I spray my cotton in Warangal this week?" | Gets the 7-day forecast and checks it for rain |
| "Cotton yield in Telangana, and is this a good week to spray?" | Calls several tools, then combines the results |

## Architecture

```mermaid
flowchart LR
    U[User question<br/>EN / TE / HI] --> A[Agent loop<br/>Groq gpt-oss-120b<br/>tool calling]
    A -->|search_knowledge_base| R[Hybrid retriever]
    R --> D[(ChromaDB<br/>multilingual-e5 vectors)]
    R --> B[(BM25<br/>keywords)]
    D & B --> F[Reciprocal Rank Fusion]
    A -->|predict_crop_yield| Y[AgriPredict<br/>yield RF model]
    A -->|predict_market_price| P[AgriPredict<br/>price RF models]
    A -->|get_weather_forecast| W[Open-Meteo API]
    A --> O[Answer + citations<br/>+ tool trace]
```

- **Agent:** a hand-written tool-calling loop (~120 lines, no framework) with a step
  limit, tool-error recovery, and checks that remove invented citations.
- **RAG:** page-aware chunking with overlap, then **hybrid retrieval**: dense vectors
  find paraphrases, BM25 finds exact terms like scheme names and variety codes, and
  Reciprocal Rank Fusion merges the two rankings.
- **Multilingual:** `multilingual-e5-small` puts Telugu, Hindi and English in one
  vector space. The model rewrites search queries into English. Answer language is
  detected from the Unicode script or chosen in the UI.
- **ML tools:** wrap the models from my earlier project
  [AgriPredict AI](https://github.com/shanathsis/AgriPredict_AI) and fix three serving
  bugs from it (see the learning guide).
- **Evaluation:** a 24-question bilingual test set scoring tool routing, retrieval
  hit rate, citations, answer language, and groundedness (scored by a separate LLM).

## Model performance (held-out 20% test split)

| Model | R² | MAE |
|---|---|---|
| Yield, all crops (54 crops, 19 states) | 0.78 | 0.87 t/ha |
| Price, all crops (7 crops, 127k records) | 0.87 | ₹491 / quintal |
| Price, rice only | 0.66 | ₹240 / quintal |
| Price, groundnut only | 0.65 | ₹606 / quintal |

Crop-specific price models with R² ≤ 0.5 (jowar, bajra, moong) fall back to the
all-crops model. These figures come from the compact build used for deployment
(`--compact`); the full build gives yield R² 0.80.

## Quick start

```bash
git clone https://github.com/<you>/krishi-copilot && cd krishi-copilot
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # paste your free key from https://console.groq.com/keys

python scripts/build_models.py --compact   # ~1 min, trains AgriPredict models
# download the PDFs listed in data/SOURCES.md into data/docs/, then:
python scripts/ingest.py                   # chunks + embeds + indexes the documents
streamlit run app.py
```

Run the tests (no API key needed): `pip install -r requirements-dev.txt && pytest`

Run the evaluation: `python eval/run_eval.py` (writes `eval/results/<date>.md`)

## Deploy (free) on Streamlit Community Cloud

1. Commit the PDFs in `data/docs/` (public government documents, ~30 MB).
2. Go to share.streamlit.io → New app → choose the repo → main file `app.py`.
3. Under **Advanced settings → Secrets**, add `GROQ_API_KEY = "gsk_..."`.
4. On first launch the app trains the compact models and builds the index (a few minutes).

## Project structure

```
krishi/
  agent.py          tool-calling loop, citation checks, trace
  llm.py            Groq client with retry and backoff
  language.py       script-based language detection
  prompts.py        system prompt
  rag/              loader -> chunker -> embedder -> hybrid store (Chroma + BM25 + RRF)
  tools/            knowledge search, yield, price, weather
scripts/            build_models.py, ingest.py
eval/               questions.jsonl, run_eval.py
tests/              37 offline tests (fake LLM, fake embedder, fake HTTP)
app.py              Streamlit UI
```

## Limitations

- Yield predictions are **state-level averages** from 1997-2019 data, not
  farm-specific forecasts. Price estimates are statistical, not live mandi prices.
- Answers are only as current as the documents. The PM-KISAN guidelines are from 2020.
- Romanised Telugu or Hindi ("vari digubadi") is detected as English unless the
  language is picked in the sidebar.
- This is not a substitute for advice from an agricultural extension officer.

## Credits

Yield and price datasets from AgriPredict AI (Indian crop production statistics,
NASA POWER climate data, Agmarknet mandi prices). Weather from [Open-Meteo](https://open-meteo.com).
Documents: Ministry of Agriculture & Farmers Welfare, TNAU, PJTSAU.
