# AI Analyst Crew

> A multi-agent company research system built with LangGraph that plans, searches the web in parallel, writes cited executive briefs, self-critiques with deterministic + LLM-as-judge guardrails, and benchmarks accuracy across 10 companies.

![AI Analyst Crew Demo](docs/demo-screenshot.png)
*Live Streamlit dashboard showing an end-to-end research run (`Infosys`), critic rubric scoring (`8.5 / 10` after 1 revision), and per-agent token/latency observability.*

---

## Architecture

```mermaid
flowchart LR
    START([START]) --> guard_input[guard_input<br/>Regex + Injection Check]
    guard_input --> planner[planner<br/>JSON Questions]
    planner --> researcher[researcher<br/>ThreadPoolExecutor + Wiki + DDG<br/>URL Dedup & Global ID Remap]
    researcher --> writer[writer<br/>6-Section Markdown Brief]
    writer --> critic[critic<br/>Deterministic Checks + LLM Judge]
    critic -->|score &lt; threshold OR<br/>missing section / bad citation<br/>AND rev &lt; max_revisions| writer
    critic -->|pass OR max_revisions<br/>OR budget_exceeded| finalize[finalize<br/>Append ## Sources + Save Trace]
    finalize --> END([END])
```

### Key Modules

- `analyst/config.py` — Provider presets (`groq`, `gemini`, `ollama`, `mock`) and `.env` configuration.
- `analyst/llm.py` — Unified `openai.OpenAI` wrapper with exponential backoff + jitter, JSON fence stripping + single-shot JSON repair, thread-safe `TOKEN_BUDGET` enforcement, and a deterministic `MockLLMBackend`.
- `analyst/guardrails.py` — Input validation (`2–80` chars, prompt-injection rejection), web snippet sanitization (`< 1200` chars, HTML stripping, injection sentence removal), untrusted-source delimiters, and deterministic section/citation verification.
- `analyst/tools.py` — Free search via DuckDuckGo (`ddgs`) and the Wikipedia REST summary API, plus URL deduplication and local-to-global citation ID remapping.
- `analyst/tracing.py` — Thread-safe `RunTracer` recording per-call tokens, latency, retries, cost, node spans, and security/reliability events to `runs/<run_id>.json` (with optional Langfuse export).
- `analyst/graph.py` & `analyst/agents.py` — LangGraph `StateGraph` orchestration with parallel researcher workers and critic revision loop.
- `analyst/api.py` & `analyst/__main__.py` — FastAPI service (`/research`, `/runs/{run_id}`, `/health`) and CLI interface.
- `evals/` — 10-company benchmark (`dataset.jsonl`), accuracy/citation metrics (`metrics.py`), and ablation runner (`run_evals.py`).
- `app.py` — Optional Streamlit UI.

---

## Setup

### 1. Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and set GROQ_API_KEY (or GEMINI_API_KEY)
```

### 2. macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set GROQ_API_KEY (or GEMINI_API_KEY)
```

---

## Usage

### Run the Offline Test Suite

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### Run the CLI

```powershell
# Using Groq (requires GROQ_API_KEY in .env)
.\.venv\Scripts\python.exe -m analyst "Infosys" --provider groq --out report.md

# Offline dry run with deterministic Mock LLM
.\.venv\Scripts\python.exe -m analyst "Infosys" --provider mock --out report.md
```

### Run the FastAPI Server

```powershell
.\.venv\Scripts\python.exe -m uvicorn analyst.api:app --reload --port 8000
```

Endpoints:
- `GET /health`
- `POST /research` with `{"company": "Infosys"}` (invalid input returns HTTP `422`)
- `GET /runs/{run_id}`

### Run the 10-Company Evaluation & Critic Ablation

```powershell
# Single run (max_revisions=2)
.\.venv\Scripts\python.exe -m evals.run_evals --limit 10 --max-revisions 2

# Ablation study comparing max_revisions=0 vs max_revisions=2
.\.venv\Scripts\python.exe -m evals.run_evals --limit 10 --ablation
```

### Optional: Streamlit UI & Docker

```powershell
# Optional Streamlit dashboard (install streamlit first: python -m pip install streamlit)
.\.venv\Scripts\python.exe -m streamlit run app.py

# Docker
docker build -t ai-analyst-crew .
docker run --env-file .env -p 8000:8000 ai-analyst-crew
```

---

## Evaluation & Ablation Results

Run `python -m evals.run_evals --provider groq --limit 10 --ablation` with your `GROQ_API_KEY` configured in `.env`, then paste the generated Markdown summary from `evals/results/` below:

| Configuration | Pass Rate | Mean Fact Recall | Mean Citation Validity | Mean Citation Coverage | Mean Section Coverage | Mean Latency (s) | Mean Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| `max_revisions=0` (no critic loop) | _Run locally_ | _Run locally_ | _Run locally_ | _Run locally_ | _Run locally_ | _Run locally_ | _Run locally_ |
| `max_revisions=2` (with critic loop) | _Run locally_ | _Run locally_ | _Run locally_ | _Run locally_ | _Run locally_ | _Run locally_ | _Run locally_ |

---

## Design Decisions

1. **Why Multi-Agent instead of a single prompt?**
   Separating *planning*, *parallel fact extraction*, *drafting*, and *critique* prevents context overload on small/free-tier models, allows concurrent search workers (`ThreadPoolExecutor`), and creates clean observability boundaries per role.
2. **Why a Critic Loop?**
   Free-tier models occasionally omit sections or drop citations on the first pass. Routing low-scoring drafts back to the writer with structured `issues` turns single-shot misses into self-corrected outputs without human intervention.
3. **Why Deterministic Checks alongside LLM-as-Judge?**
   LLMs are poor at counting and set membership. Checking `REQUIRED_SECTIONS` and verifying that every `[n]` citation exists in `1..N` in pure Python guarantees zero hallucinated source indices and eliminates judge blind spots.
4. **Why Citations (`## Sources`) Are Appended in Code**
   LLMs frequently paraphrase, truncate, or hallucinate URLs when asked to copy a bibliography. Keeping URLs out of the writer's final `## Sources` generation and appending verified `[n] Title - URL` entries in `finalize` ensures 100% URL integrity.
5. **Defense-in-Depth Against Prompt Injection**
   Web snippets are untrusted input. We combine regex input validation (`guard_input`), HTML stripping + sentence-level injection filtering (`clean_snippet`), explicit `<<<UNTRUSTED_WEB_SOURCES>>>` delimiters, and system prompt instructions telling every agent to ignore embedded directives.

---

## Limitations & Future Work

- **Langfuse Cloud Tracing**: Optional hook is built into `analyst/tracing.py`; install `langfuse` and set `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` to stream traces to Langfuse UI.
- **Response & Search Caching**: Add a SQLite/Redis cache keyed by normalized query and date to cut latency and avoid DDG rate limits during repeated evals.
- **Async Execution**: Migrate `LLMClient` and `WebSearchTool` to `asyncio` (`AsyncOpenAI` + `httpx.AsyncClient`) for higher API server concurrency.
- **Richer Financial Tools**: Integrate SEC EDGAR filings, Yahoo Finance fundamentals, and news APIs for fresher revenue and risk data.
- **Human-in-the-Loop Approval**: Add LangGraph `interrupt_before=["finalize"]` checkpoints for analyst sign-off on high-stakes briefs.
