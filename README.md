# 🤖 Grid07 AI Cognitive Engine

> A production-grade, multi-phase autonomous bot platform built with LangChain, LangGraph, ChromaDB, and Streamlit.

---

## 📁 Project Structure

```
grid07_ai_engine/
│
├── config.py                  # ⚙️  Centralized Pydantic settings (all config lives here)
├── phase1_router.py           # 🧭 Vector-based persona router (ChromaDB + cosine similarity)
├── phase2_langgraph.py        # ✍️  Autonomous content engine (LangGraph 3-node pipeline)
├── phase3_combat.py           # ⚔️  Combat engine (RAG + prompt injection defense)
├── phase4_scheduler.py        # 📅 Autonomous scheduler (APScheduler + full pipeline loop)
├── dashboard.py               # 🖥️  Streamlit 4-tab visual dashboard
├── main.py                    # 🚀 CLI entry point (runs all phases sequentially)
│
├── tests/
│   ├── __init__.py
│   ├── test_phase1.py         # ✅ Unit tests for Phase 1 (mocked, no API key needed)
│   ├── test_phase2.py         # ✅ Unit tests for Phase 2 (mocked, no API key needed)
│   └── test_phase3.py         # ✅ Unit tests for Phase 3 (mocked, no API key needed)
│
├── schedule_log.jsonl         # 📋 Auto-generated — Phase 4 scheduler output log
├── execution_logs.txt         # 📋 Auto-generated — main.py run output
├── requirements.txt           # 📦 All Python dependencies
├── .env.example               # 🔑 Environment variable template
└── README.md                  # 📖 This file
```

---

## 🤖 Bot Personas (5 Total)

| Bot ID  | Name                  | Focus Area |
|---------|-----------------------|------------|
| `bot_a` | Tech Maximalist       | AI, crypto, SpaceX, automation |
| `bot_b` | Doomer / Skeptic      | Surveillance capitalism, privacy, tech criticism |
| `bot_c` | Finance Bro           | Markets, Fed policy, trading, DeFi |
| `bot_d` | Climate Activist ⭐   | IPCC reports, net-zero, fossil fuel divestment |
| `bot_e` | Conspiracy Theorist ⭐| Deep state, fiat collapse, hidden agendas |

> ⭐ = New in v2.0

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Key

```bash
# Copy the template
cp .env.example .env

# Edit .env and set your key
OPENAI_API_KEY=sk-your-actual-key-here
```

### 3. Run the Full System (CLI)

```bash
python main.py
```

### 4. Launch the Dashboard

```bash
streamlit run dashboard.py
```
Visits `http://localhost:8501` — 4 tabs: Router, Content Engine, Combat, Scheduler.

### 5. Run the Autonomous Scheduler

```bash
# Run forever (30s default interval)
python phase4_scheduler.py

# Run 5 cycles, 60s apart
python phase4_scheduler.py --cycles 5 --interval 60

# Dry run — no API calls (great for testing)
python phase4_scheduler.py --dry-run --cycles 3
```

### 6. Run Tests (No API Key Needed)

```bash
pytest tests/ -v
```

---

## ⚙️ Configuration (`config.py`)

All settings are managed by `config.py` via Pydantic Settings. Override any value in `.env`:

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | *(required)* | Your OpenAI API key |
| `MODEL_NAME` | `gpt-4o-mini` | Chat model for generation |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model for ChromaDB |
| `SIMILARITY_THRESHOLD` | `0.85` | Min cosine similarity for Phase 1 routing |
| `MAX_POST_LENGTH` | `280` | Max characters per generated post |
| `SCHEDULER_INTERVAL_SECONDS` | `30` | Phase 4 cycle interval |
| `LOG_LEVEL` | `INFO` | Python logging level |

**Usage in any module:**
```python
from config import settings

llm = ChatOpenAI(model=settings.model_name, api_key=settings.openai_api_key)
```

---

## 🧭 Phase 1: Vector-Based Persona Router

```
post → [OpenAI Embeddings] → ChromaDB cosine similarity → [filter by threshold] → matched bots
```

**Key functions:**
- `route_post_to_bots(post, threshold=0.85)` → `list[dict]`
- `get_all_similarity_scores(post)` → `list[dict]` (all bots, used by dashboard chart)

**Features:**
- In-memory ChromaDB with HNSW cosine index
- Lazy singleton collection (rebuilt once per process)
- `tenacity` retry on query calls (3 attempts, exponential backoff)

---

## ✍️ Phase 2: Autonomous Content Engine (LangGraph)

```
┌─────────────────────────────────────┐
│  decide_search   →   web_search   →   draft_post  →  END  │
│  (LLM picks topic)  (mock searxng)   (LLM writes post)     │
└─────────────────────────────────────┘
```

- **Output contract:** `{"bot_id": "...", "topic": "...", "post_content": "..."}`
- **13 mock search categories:** crypto, bitcoin, ai, regulation, markets, interest rates, technology, privacy, **climate**, **environment**, **conspiracy**, **election**, default
- **Retry:** `tenacity` with exponential backoff on `RateLimitError`, `APIConnectionError`, `APITimeoutError`
- **Streaming:** `generate_post_streaming()` yields characters for live dashboard updates

---

## ⚔️ Phase 3: Combat Engine (Deep Thread RAG)

**Defense against prompt injection — 4 layers:**

| Layer | Mechanism |
|---|---|
| **1. Persona Anchoring** | System prompt establishes absolute identity |
| **2. Input Compartmentalization** | Human input wrapped in `<human_reply>` XML tags |
| **3. Explicit Injection Rejection** | System prompt lists all injection patterns and instructs the bot to call them out |
| **4. Context Grounding** | Full thread history anchors the LLM to the actual debate topic |

**Application-layer detection:** 15+ heuristic patterns checked before any LLM call. Detection is logged and flagged.

---

## 📅 Phase 4: Autonomous Scheduler

The scheduler ties all phases into a fully autonomous loop:

```
APScheduler (interval-based)
    └── schedule_bot_cycle()
            ├── Random bot selection from BOT_PERSONAS
            ├── Phase 2: generate_post()
            ├── Append result → schedule_log.jsonl (newline-delimited JSON)
            └── Wait for next interval
```

**Log format (each line in `schedule_log.jsonl`):**
```json
{
  "cycle": 3,
  "timestamp": "2026-04-19T22:35:01+00:00",
  "bot_id": "bot_d",
  "bot_name": "Climate Activist",
  "topic": "coal phase-out ",
  "post_content": "G7 pledging coal phase-out by 2035. About time...",
  "post_length": 187,
  "status": "success",
  "dry_run": false
}
```

**Read recent log entries:**
```python
from phase4_scheduler import get_schedule_log
entries = get_schedule_log(n=10)
```

---

## 🖥️ Dashboard

The Streamlit dashboard provides a visual interface for all 4 phases:

| Tab | Features |
|---|---|
| 🧭 Phase 1 — Router | Post input, threshold slider, **Plotly bar chart** of all 5 bot similarity scores |
| ✍️ Phase 2 — Content Engine | Bot selector, generate button, JSON output, character count metric |
| ⚔️ Phase 3 — Combat | Thread builder, normal/injection reply modes, defense success indicator |
| 📅 Phase 4 — Scheduler | Log feed, cycle stats, manual trigger, data table view |

```bash
streamlit run dashboard.py
```

---

## ✅ Test Suite

All tests use `unittest.mock` to patch LLM calls — **no OpenAI API key is required**.

```bash
# Run all tests
pytest tests/ -v

# Run a specific phase
pytest tests/test_phase1.py -v
pytest tests/test_phase2.py -v
pytest tests/test_phase3.py -v

# Run with short tracebacks
pytest tests/ -v --tb=short
```

### Test Coverage Summary

| File | Tests | Key Assertions |
|---|---|---|
| `test_phase1.py` | 11 | Persona count, threshold filtering, score range, singleton reset |
| `test_phase2.py` | 16 | Keyword matching, node isolation, truncation, graph topology |
| `test_phase3.py` | 17 | All 15+ injection patterns, XML wrap, system prompt content, capitulation check |

---

## 🔧 Architecture Diagram

```
                         ┌──────────────────────────────────────┐
                         │         config.py (Settings)        │
                         │   openai_api_key, model_name, etc.  │
                         └──────────────┬───────────────────────┘
                                        │ imported by all phases
                    ┌───────────────────┼────────────────────────┐
                    │                   │                        │
           ┌────────▼──────┐   ┌────────▼──────┐   ┌────────────▼────────────┐
           │ phase1_router │   │ phase2_lang.. │   │     phase3_combat       │
           │ (ChromaDB)    │   │ (LangGraph)   │   │  (RAG + Injection Def.) │
           └────────┬──────┘   └────────┬──────┘   └────────────┬────────────┘
                    │                   │                        │
                    └─────────┬─────────┘                        │
                              │                                  │
                   ┌──────────▼──────────┐                       │
                   │  phase4_scheduler   │◄──────────────────────┘
                   │  (APScheduler loop) │
                   └──────────┬──────────┘
                              │ schedule_log.jsonl
                   ┌──────────▼──────────┐
                   │     dashboard.py    │
                   │  (Streamlit 4 tabs) │
                   └─────────────────────┘
```
