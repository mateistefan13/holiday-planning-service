# Holiday Planning Service

A **single-agent AI vacation planner** exposed through a multi-turn conversational
API, with a lightweight web chat UI, packaged with Docker.

One conversation replaces the usual browser-tab juggling (flights, hotels, weather,
travel guides, calendar). The assistant only quotes numbers that come from real
tool results, asks for approval before high-impact actions, cites its guide
sources, and remembers your preferences across conversations.

---

## What you can do with it

- **Plan a full trip from real data.** Ask for a trip and it searches **flights
  (both the outbound and return legs), hotels and the weather**, then computes the
  **budget** out loud. Prices are only ever quoted from tool results — never
  invented — and it tells you honestly when a budget doesn't fit.
- **Get destination advice from a real guide corpus.** Neighbourhoods to stay in,
  local transport, entry/visa pointers, safety — answered from a bundled
  **Wikivoyage (CC BY-SA)** corpus and **cited**. If the guides don't cover the
  question, it says so instead of guessing.
- **Check and update your calendar safely.** It checks your availability, and will
  only add a trip to the calendar **after you explicitly approve** it
  (human-in-the-loop).
- **Choose between variants.** It can propose 2–3 trip variants and let you pick
  one through an approval step.
- **Keep long-term preferences.** It remembers things like "prefer direct flights"
  or "breakfast included" across conversations, only **after you confirm**, lets
  you view and **delete** them, and follows your current request when it conflicts
  with a stored preference.
- **Stay honest.** There is no booking/payment capability — it will say it cannot
  buy tickets or reserve rooms and give you a concrete plan to book yourself.

---

## Tech stack & specs

| Area | Technology | Role |
|---|---|---|
| API | **FastAPI + Uvicorn** (Python 3.12) | HTTP conversational API + serving the UI |
| Agent orchestration | **LangGraph** (`StateGraph`, `SqliteSaver`, `interrupt()`/`Command(resume)`) | state machine: agent ↔ tools loop, durable HITL pause/resume |
| LLM | **Gemini `gemini-3.5-flash-lite`** via `langchain-google-genai` | language model / tool calling |
| Tool calling | Gemini native **function calling** (`bind_tools`) | structured tool selection (code executes) |
| RAG | **ChromaDB** + local **ONNX MiniLM** embeddings (offline, quota-free) | destination-filtered semantic search over Wikivoyage |
| Live data | `httpx` clients → mock **Amadeus** (flights/hotels), **Open-Meteo** (weather), **Google Calendar** APIs | grounding |
| Persistence | **SQLite** (stdlib) | graph checkpoints, user preferences, conversation index |
| Config | `pydantic-settings` | env-based config, no hardcoded secrets |
| Tests | `pytest` | 41 unit/integration tests |
| Packaging | **Docker** + Docker Compose | portable image; runtime data in a volume |

Core dependencies are pinned in `requirements.txt`.

---

## How it works (short version)

A single LangGraph agent runs a loop: **ask the model what to do → execute the
tool(s) it requested → feed results back**, until it produces a final answer.

```mermaid
flowchart TD
    START([START]) --> AGENT[agent: LLM + bound tools]
    AGENT -->|tool_calls| TOOLS[tools: execute]
    AGENT -->|too many rounds| FINALIZE[finalize: force answer]
    AGENT -->|no tool_calls| END([END])
    TOOLS -->|request_approval| INTERRUPT{{interrupt<br/>status=awaiting_approval}}
    INTERRUPT -->|Command(resume)| TOOLS
    TOOLS --> AGENT
    FINALIZE --> END
```

- **Grounded by construction:** live data (prices, availability, weather, calendar)
  flows only through tools; static knowledge flows only through the RAG tool.
- **Human-in-the-loop:** high-impact actions call a `request_approval` tool →
  the graph suspends, the API returns `status="awaiting_approval"`, and the next
  message resumes **exactly where it paused** (durable via the SQLite checkpointer).
- **Memory:** short-term state is the checkpointed conversation (keyed by
  `conversation_id`); long-term preferences are in SQLite (keyed by `user_id`).
- **Resilient:** a bounded tool loop, a request-per-minute limiter (for free-tier
  limits) with 429 retry, and tool-argument sanitization.

---

## API

`conversation_id` is the session key (auto-generated if omitted); `user_id` is the
user key for long-term memory.

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/chat` | Body `{user_id, conversation_id?, message}` → `{conversation_id, user_id, reply, status, pending_approval?}` |
| GET | `/conversations/{id}` | Message history incl. `tool_calls` |
| GET | `/users/{id}/preferences` | Stored long-term preferences |
| DELETE | `/users/{id}/preferences` | Forget all stored preferences |
| GET | `/users/{id}/conversations` | A user's past conversations |

`status` is `"completed"` or `"awaiting_approval"` (with `pending_approval.question`
and `.options`). The web UI is served at `/`.

---

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then set GEMINI_API_KEY
uvicorn backend.app.api.main:app --port 8000
```

Open <http://localhost:8000>. Run tests with `pytest`.

---

## Configuration (`.env`)

| Variable | Default | Notes |
|---|---|---|
| `GEMINI_API_KEY` | — | required (LLM) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | switchable without code changes |
| `MOCK_API_BASE_URL` / `MOCK_API_FALLBACK_URL` | provided mirrors | live-data APIs (with failover) |
| `CALENDAR_BEARER_TOKEN` | `mock-token` | mock calendar auth |
| `DATA_DIR` / `RAG_INDEX_DIR` | `data` / `data/rag` | runtime state + vector index |
| `MAX_RETRIES` / `REQUEST_TIMEOUT_SECONDS` / `LLM_TEMPERATURE` | `3` / `30` / `0.0` | HTTP retry, timeouts, sampling |

---

## Docker

```bash
# Build
docker build -t holiday-planning-service .

# Run (secrets at runtime; runtime data on a volume)
docker run --rm -p 8000:8000 --env-file .env -v agency-data:/app/data holiday-planning-service

# Share / load
docker save -o holiday-planning-service.tar holiday-planning-service
docker load -i holiday-planning-service.tar

# Or compose
docker compose up --build
```

Secrets (`GEMINI_API_KEY`, `GEMINI_MODEL`) are passed at runtime and never baked
into the image; the bundled corpus ships in the image, while the vector index and
runtime state live under the `/app/data` volume.

---

## Evaluation

Scoring can be done externally by a checker that drives this service's API and
submits the resulting transcripts to an LLM-as-a-judge grader (the runner and
judge are kept outside this repository). Run one scenario set at a time to stay
within the model's free-tier rate limits.
