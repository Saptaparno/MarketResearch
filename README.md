# Fintech Agentic Microservice — Multi-Agent Market Intelligence (Agno)

A standalone fintech agentic microservice for market research, portfolio analysis, risk assessment, financial planning, and paper-trade workflows. Built on [Agno](https://docs.agno.com), it combines specialized agents, coordinated teams, deterministic workflows, PgVector-backed knowledge, human-in-the-loop trade safety, and an AgentOS runtime with scheduling and tracing.

The service exposes finance capabilities through an AgentOS/FastAPI runtime and can be deployed independently as a backend component. It is designed for research and simulation workflows, not production trading or live order execution.

## Service capabilities

- **Agents** — Market research, portfolio health, risk, financial planning, product recommendations, general enquiry, trade (HITL), multimodal (PDF/audio/charts), and backtest. All return Markdown.
- **Models** — Any OpenAI-compatible endpoint via `OpenAILike` (default: `openai/gpt-5.6-luna` on [OpenRouter](https://openrouter.ai)).
- **Teams** — `coordinate`, `route`, and `broadcast` modes over a shared advisory member set.
- **Workflows** — Morning briefing (parallel fetch → circuit breaker → per-ticker loop → risk → reporter → Discord), advisory pipeline, trade, multimodal, and background backtest polling.
- **Knowledge** — PgVector store with PDF ingestion from `knowledge_base/`.
- **Persistence** — Postgres sessions, memory, traces, and scheduler tables via `AsyncPostgresDb`.
- **Safety** — PII masking, prompt-injection blocking, ticker permission guardrail, tiered trade approvals. See [SECURITY.md](SECURITY.md).
- **Evals** — Accuracy, reliability, performance, and agent-as-judge suites under `tests/evals/`.

## Prerequisites

- Python 3.12+
- Docker Desktop (for Postgres + pgvector)
- An API key for an OpenAI-compatible endpoint (e.g. OpenRouter)
- An OpenAI API key, only if you use audio transcription (Whisper) in the multimodal agent

## Quick start

### 1. Start databases

```bash
docker compose up -d
```

| Service | Host port | Purpose |
| -------- | ---------- | -------- |
| `postgres` | `5433` | AgentOS sessions, memory, traces, schedules |
| `postgres_knowledgebase` | `5434` | PgVector knowledge base |

### 2. Configure environment

Copy `.env.example` to `.env` and fill it in:

```env
OPENAI_API_KEY=sk-or-...
OPENAI_BASE_URL=https://openrouter.ai/api/v1

DATABASE_URL=postgresql://market:market@localhost:5433/marketresearch
KNOWLEDGEBASE_DATABASE_URL=postgresql://kb:kb@localhost:5434/knowledgebase

# Scheduler auth (set a fixed value so restarts do not rotate the token)
INTERNAL_SERVICE_TOKEN=change-me-to-a-long-random-string

# Optional
KNOWLEDGE_BASE_DIR=./knowledge_base
DISCORD_BOT_TOKEN=
DISCORD_CHANNEL_ID=
```

`OPENAI_API_KEY` and `OPENAI_BASE_URL` are passed to every `OpenAILike` model. To use OpenAI directly, set `OPENAI_BASE_URL=https://api.openai.com/v1` and change the model `id` in the agent files (e.g. `gpt-4o-mini`).

> **Note:** the OpenAI SDK also reads `OPENAI_BASE_URL`, so the knowledge-base embedder and the Whisper call in `multimodal_agent` are routed to the same endpoint. Make sure your provider supports embeddings, or configure a separate embedder.

`DATABASE_URL` uses the async driver internally (`postgresql+asyncpg://…`). `KNOWLEDGEBASE_DATABASE_URL` is normalized for sync PgVector (`postgresql+psycopg://…`).

If `INTERNAL_SERVICE_TOKEN` is unset, AgentOS generates one at startup. That breaks scheduled HTTP calls after a restart until you re-seed schedules or set a stable token in `.env`.

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run AgentOS

```bash
python AgentOS.py
```

If startup fails with `connection to server at "127.0.0.1", port 5434 failed: Connection refused`, the databases are not running — run `docker compose up -d` first. The knowledge base connects at import time.

The API listens on **http://0.0.0.0:8000**. AgentOS registers all agents, teams, workflows, the knowledge base, OpenTelemetry tracing, and an in-process **scheduler** (polls every 15s).

Connect the [Agno Control Plane](https://os.agno.com) to inspect traces, sessions, schedules, and HITL approvals.

### 5. Prompt an agent, team, or workflow

**Web UI** — open [os.agno.com](https://os.agno.com), connect to `http://localhost:8000`, pick an agent and chat.

**HTTP** — requests are form-encoded. Full API docs at [localhost:8000/docs](http://localhost:8000/docs).

```bash
# Agent
curl -X POST localhost:8000/agents/market-research-agent/runs \
  -F "message=Give me a quick outlook on NVDA" -F "stream=false" -F "user_id=me"

# Team
curl -X POST localhost:8000/teams/coordinate-team/runs \
  -F "message=Review risk on NVDA and suggest broad categories" -F "stream=false"

# Workflow
curl -X POST localhost:8000/workflows/morning_briefing/runs \
  -F "message=Morning briefing" -F "stream=false"
```

Pass `-F "session_id=<id>"` to continue a conversation.

| Type | IDs |
| ---- | --- |
| Agents | `market-research-agent`, `portfolio-health-agent`, `risk-analyst-agent`, `financial-planning-agent`, `product-recommendation-agent`, `general-enquiry-agent`, `trade-agent`, `multimodal-agent`, `backtest-agent` |
| Teams | `coordinate-team`, `route-team`, `broadcast-team` |
| Workflows | `morning_briefing`, `advisory_workflow`, `trade_workflow`, `multimodal`, `backtest_workflow` |

**Python** — agents use an async DB, so call `arun`:

```python
import asyncio
from agents.market_research_agent import market_research_agent

print(asyncio.run(market_research_agent.arun("Quick outlook on NVDA")).content)
```

### 6. Smoke test (local script)

Seed PDFs into the knowledge base and run the morning briefing workflow once:

```bash
python main.py
```

## Project layout

```
agents/           # Specialist agents (tools, hooks)
core/
  workflow.py     # Teams, workflows, step executors
  scheduler.py    # Register cron schedule for morning briefing
  background_jobs.py  # Schedule verification, backtest cancellation helpers
guardrails/       # Custom guardrails (e.g. ticker permissions)
models/           # Pydantic schemas (tool return types; agent output_schema currently disabled)
knowledge_base/   # PDFs for ingestion
tests/
  evals/          # Accuracy, reliability, performance, agent-as-judge suites
  test_hitl_guardrails.py
docs/             # learnings.md, eval_report.md
AgentOS.py        # AgentOS entrypoint (FastAPI app)
main.py           # Local workflow + KB smoke test
requirements.txt
docker-compose.yml
SECURITY.md
sample_inputs.txt # Example prompts per workflow
```

## Agents

| Agent | Role |
| ----- | ---- |
| `market_research_agent` | Yahoo Finance data, analyst recs, knowledge search |
| `portfolio_health_agent` | Quotes, returns, comparisons |
| `risk_analyst_agent` | Volatility, drawdown, SPY correlation |
| `financial_planning_agent` | FV, monthly savings, loan payment calculators |
| `product_recommendation_agent` | Exploratory fund/ETF framing |
| `general_enquiry_agent` | General finance Q&A via knowledge base |
| `trade_agent` | Paper trade proposals with HITL and guardrails |
| `multimodal_agent` | PDF ingest, audio transcription, charts, screenshots |
| `backtest_agent` | Long-running strategy backtest (background runs) |

### Agent configuration

- **Model** — every agent uses `OpenAILike(id="openai/gpt-5.6-luna", ...)` with key/URL from `.env`.
- **`reasoning=False`** — Agno treats `OpenAILike` as a non-native reasoning model and falls back to a manual chain-of-thought pass, after which the model tends to answer *without calling tools*. Reasoning is disabled so agents always fetch live data.
- **`markdown=True`** — all agents and teams reply in Markdown.
- **Output** — `output_schema` and the `merge_*_output_from_session_state` post-hooks are commented out, so responses are the model's Markdown text. Raw tool results are still written to `session_state` (e.g. `last_vol`, `last_return`), and workflows read numbers from there rather than parsing text. `trade_agent` keeps `audit_log_hook`.
- **Periods** — `normalize_period()` in `market_research_agent.py` converts model phrasing like `"1 year"` / `"6 months"` to yfinance codes (`1y`, `6mo`) for all period-based tools.

## Teams

| Team | Mode | Use |
| ---- | ---- | --- |
| `coordinate_team` | coordinate | Open-ended multi-specialist tasks |
| `route_team` | route | Single best-fit specialist per message |
| `broadcast_team` | broadcast | Same task to all members, merged reply |

## Workflows

| Workflow | Description |
| -------- | ----------- |
| `morning_briefing` | Parallel portfolio/watchlist/macro → circuit breaker → ticker loop → conditional risk → reporter → optional Discord post |
| `advisory_workflow` | Coordinate → route → broadcast advisory pipeline |
| `trade_workflow` | Trade agent with session guardrails |
| `multimodal` | PDF, audio, chart, screenshot steps |
| `backtest_workflow` | Launch background backtest → poll until terminal → finalize |

Example inputs and `session_state` overrides are in [sample_inputs.txt](sample_inputs.txt).

## Scheduler

With `scheduler=True` on AgentOS, cron jobs are stored in `agno_schedules` and executed by the built-in poller.

**AgentOS must be running** on port 8000 before cron jobs fire — the poller calls `http://127.0.0.1:8000` with `Authorization: Bearer $INTERNAL_SERVICE_TOKEN`.

1. Start the server: `python AgentOS.py`
2. Register the daily morning briefing (6:00 Asia/Kolkata, skips if already exists):

```bash
python core/scheduler.py
```

Verify schedules and recent runs:

```bash
python core/background_jobs.py
```

Morning briefing output can be posted to Discord when `DISCORD_BOT_TOKEN` and `DISCORD_CHANNEL_ID` are set (see `discord_notify` in `core/workflow.py`).

## Evals

Run all four suites (accuracy, reliability, performance, agent-as-judge):

```bash
python tests/evals/run_all.py
```

Evals make live model calls (the agent-as-judge suite takes ~3 minutes). The judge uses the same `OpenAILike` model — without an explicit model Agno defaults to `gpt-5-mini`, which isn't available on OpenRouter. Each judge eval asserts `avg_score >= 7`; the market research eval also asserts that `get_stock_info` was actually called.

Results and methodology are documented in [docs/eval_report.md](docs/eval_report.md). Design notes live in [docs/learnings.md](docs/learnings.md).

## Security

Trade proposals use three tiers of human-in-the-loop control plus input guardrails and a background audit log. Full details: [SECURITY.md](SECURITY.md).

Run guardrail / HITL tests (requires `pytest` from `requirements.txt`):

```bash
pytest tests/test_hitl_guardrails.py -v
```

## Known limitations

- **Market data** comes from `yfinance`, an unofficial Yahoo Finance scraper; it can rate-limit or return empty data.
- **Portfolio** tickers default to `NVDA`, `AAPL`, `BND` in the morning briefing — override via `session_state` (see `sample_inputs.txt`); there is no broker integration.
- **Figures in replies** are written by the model and not checked against tool results. The exact values are in `session_state`.
- **Tracing** (`tracing=True`) can log asyncpg "attached to a different loop" errors; they don't affect runs. Set `tracing=False` in `AgentOS.py` to silence them.

## Disclaimer

This is a fintech research and simulation service. It uses paper data and simulated trades. Do not use it to manage real money or execute live orders.
