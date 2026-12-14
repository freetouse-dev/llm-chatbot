# LLM Memory Learning Chatbot

A full-stack learning application demonstrating LLM memory mechanisms with **FastAPI**, **LangChain**, **LangGraph**, **Google Gemini**, **PostgreSQL + pgvector**, and **Vue 3**.

> **Concept Guide & Visual Diagrams:** See [LLM Memory Concepts & Architecture Guide](docs/LLM_MEMORY_GUIDE.md) for simple explanations, turn-by-turn examples, Mermaid diagrams, and a side-by-side comparison of every memory strategy.

## Project Structure

```text
chatbot/
├── backend/
│   ├── app/
│   │   ├── api/         # FastAPI route handlers
│   │   ├── core/        # Settings and logging configuration
│   │   ├── database/    # SQLAlchemy engine, sessions, pgvector helpers
│   │   ├── memory/      # Memory strategy implementations (Phase 5-7)
│   │   ├── models/      # SQLAlchemy ORM models
│   │   ├── schemas/     # Pydantic request/response schemas (Phase 4+)
│   │   ├── services/    # LLM & chat orchestration services (Phase 4+)
│   │   └── main.py      # FastAPI application entrypoint
│   ├── migrations/      # Alembic database migrations
│   ├── tests/           # Pytest suite (PostgreSQL integration + unit tests)
│   ├── .env.example     # Environment variable template
│   └── pyproject.toml   # Backend dependencies managed by uv
└── frontend/
    ├── src/
    │   ├── components/  # Reusable Vue 3 UI components
    │   ├── views/       # Page views
    │   ├── services/    # Axios API clients
    │   ├── stores/      # Pinia state stores
    │   └── router/      # Vue Router configuration
    └── package.json
```

## Phase 2 & 3: Setup, PostgreSQL, and pgvector

### 1. PostgreSQL & pgvector Preparation

Create the application database and test database in PostgreSQL (SQLite is never used):

```sql
CREATE DATABASE chatbot_db;
CREATE DATABASE chatbot_test_db;
\c chatbot_db
CREATE EXTENSION IF NOT EXISTS vector;
\c chatbot_test_db
CREATE EXTENSION IF NOT EXISTS vector;
```

### 2. Backend Setup (`uv`) & Alembic Migrations

```bash
cd chatbot/backend
cp .env.example .env
# Edit .env with your PostgreSQL DATABASE_URL / TEST_DATABASE_URL and GEMINI_API_KEY
uv sync
uv run alembic upgrade head
uv run uvicorn app.main:app --reload --port 8000
```

Verify health endpoints:

```bash
curl http://127.0.0.1:8000/api/health
curl http://127.0.0.1:8000/api/health/db
```

### 3. Database Schema Overview

- `conversations`: Thread metadata, `user_id`, active `memory_strategy`, `window_size`, `long_term_enabled`.
- `messages`: Canonical ordered chat history (`sequence_number`, `role`, `content`, `token_count`, `metadata`).
- `memory_summaries`: Incremental running summaries (`summary_text`, `summarized_up_to_seq`).
- `entity_memories`: Extracted entity profiles and fact lists (`entity_name`, `entity_type`, `facts`, `scope`).
- `semantic_memories`: Distilled facts + `Vector(768)` embeddings with an HNSW cosine index (`vector_cosine_ops`) and conflict-resolution flags (`is_active`, `superseded_by_id`).
- `episodic_memories`: Timestamped interaction events with outcomes and optional `Vector(768)` embeddings.

### 4. Running Tests

Integration tests run directly against PostgreSQL (`TEST_DATABASE_URL`, never SQLite):

```bash
cd chatbot/backend
uv run pytest -v
```

### 5. Frontend Setup (`Vue 3 + Vite`)

```bash
cd chatbot/frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

## Phase 4: Basic Stateless Chatbot

- Endpoint: `POST /api/chat` accepts `{ "message": "...", "system_prompt": "..." }` and calls Google Gemini via `ChatGoogleGenerativeAI` (`langchain-google-genai`).
- When `conversation_id` is omitted and `memory_strategy` is `"none"` (or omitted), each request sends only `[SystemMessage, HumanMessage]` to demonstrate LLM statelessness.

## Phase 5: Conversation History & Short-Term Memory

- **Conversation CRUD:**
  - `POST /api/conversations` — create a new thread
  - `GET /api/conversations` — list user conversations ordered by activity
  - `GET /api/conversations/{conversation_id}` — fetch full ordered message transcript
  - `DELETE /api/conversations/{conversation_id}` — delete conversation, messages, and LangGraph checkpoints
- **Short-Term Persistence (`PostgresSaver` + `messages` table):**
  - `POST /api/chat` with `conversation_id` runs a LangGraph `StateGraph(MessagesState)` compiled with `PostgresSaver` keyed by `thread_id = str(conversation_id)`.
  - LangGraph checkpoint tables (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`) store graph execution state across restarts, while `conversations` and `messages` store human-readable transcripts in deterministic `sequence_number` order.

## Phase 6 (Step 1): Buffer & Window Memory

- **Buffer (`memory_strategy="buffer"`):** Supplies the complete conversation history to Gemini on every turn.
- **Window (`memory_strategy="window"`, `window_size=N`):** Uses LangChain's `trim_messages(..., strategy="last", start_on="human")` to send only the latest `N` messages to Gemini while preserving the full transcript in PostgreSQL.
- `PATCH /api/conversations/{conversation_id}` updates a conversation's active `memory_strategy` and `window_size`.
- `ChatResponse.memory_debug` reports `total_history_messages`, `messages_sent_to_llm`, `dropped_messages`, and `prompt_messages` for the UI Context Inspector.

## Phase 6 (Step 2): Summary & Summary Buffer Memory

- **Summary (`memory_strategy="summary"`):** Incrementally compresses older turns into PostgreSQL (`memory_summaries`) and supplies `[System + Summary, current user message]` to Gemini.
- **Summary Buffer (`memory_strategy="summary_buffer"`, `window_size=N`):** Only summarizes messages that fall outside the active window `N`, combining the running summary of older turns with the latest `N` verbatim messages.
- `GET /api/memory/{conversation_id}/summary` returns the stored summary and `message_count_summarized`.

## Phase 6 (Step 3): Entity Memory

- **Entity (`memory_strategy="entity"`):** Extracts named entities (people, projects, organizations, tools) and facts into `entity_memories`, merges/updates existing entities case-insensitively without duplicates, and injects relevant entity profiles into the system prompt.
- Skips extraction calls on trivial greetings (`"hi"`, `"thanks"`, etc.) to avoid wasted Gemini calls.
- `GET /api/memory/{conversation_id}/entities` returns all extracted entity profiles for a conversation.

## Phase 6 (Step 4): Semantic Memory (`pgvector`)

- **Semantic (`memory_strategy="semantic"`):** Distills durable user facts/preferences, generates 768-dim embeddings via Gemini (`GoogleGenerativeAIEmbeddings`), and stores them in `semantic_memories` with an HNSW cosine index.
- Retrieves relevant facts by meaning via `pgvector` `cosine_distance()` even when the query uses different wording.
- Conflicting updates mark older facts `is_active = False` (`superseded_by_id`) so stale facts are excluded from future prompts.
- `GET /api/memory/{conversation_id}/semantic` lists stored semantic memories and their active/superseded status.

## Phase 6 (Step 5): Episodic Memory

- **Episodic (`memory_strategy="episodic"`):** Captures meaningful interaction events (`title`, `event_summary`, `outcome`, `occurred_at`, `metadata`) in `episodic_memories` while skipping routine/trivial turns.
- Embeds captured episodes into `Vector(768)` and retrieves related past experiences via `pgvector` cosine similarity when similar problems or topics recur.
- `GET /api/memory/{conversation_id}/episodes` returns stored timestamped episodes for a conversation.

## Phase 7: Long-Term Cross-Session Memory

- **User-Scoped Persistence (`scope="user"`):** When `long_term_enabled=True`, durable user profile facts and preferences are stored in `semantic_memories` with `scope="user"`, `user_id` isolation, and `conversation_id` set `ON DELETE SET NULL` so memories outlive deleted conversations.
- **Cross-Conversation Retrieval:** New conversations with `long_term_enabled=True` retrieve relevant user-scoped memories via `pgvector` cosine distance and inject them alongside whichever short-term `memory_strategy` is active.
- **Full CRUD & Clear Memory Endpoints:**
  - `GET /api/memory/long-term` — list cross-session memories for `user_id`
  - `POST /api/memory/long-term` — manually store and embed a user memory
  - `PATCH /api/memory/long-term/{memory_id}` — update fact text (re-embeds), active state, or metadata
  - `DELETE /api/memory/long-term/{memory_id}` / `DELETE /api/memory/long-term` — delete one or all long-term memories for `user_id`
  - `DELETE /api/memory/{conversation_id}` — clear thread-scoped derived memories while keeping user long-term memory intact

## Phase 8–10: Vue 3 Frontend, API Reference, & Testing

### Vue 3 Frontend (`Memory Studio`)

- **Chat Workspace (`frontend/src/views/ChatView.vue`):** Markdown rendering with syntax/code-block **Copy** buttons (`ChatMessage.vue`), auto-focus composer after replies, light/dark theme switcher, and real-time DB + `pgvector` health badge.
- **Controls Strip:** **User** scope selector (`default_user`, `alice`, `bob`) for testing user isolation, custom **Strategy** selector (`StrategySelect.vue`), **Window N** stepper, **Long-Term** toggle switch, and **Inspect Memory** toggle.
- **Memory Inspector:** Displays stored summaries, entity cards, semantic facts (active + superseded), episodic events with timestamps/outcomes, long-term user memories with inline CRUD (`Save Fact`, activate/deactivate, delete, `Clear Thread Memory`, `Clear Long-Term`), similarity scores for retrieved memories, and the exact prompt messages sent to Gemini.

### Complete API Summary (`/api`)

- **Health:** `GET /api/health`, `GET /api/health/db`
- **Chat:** `POST /api/chat`
- **Conversations:** `GET /api/conversations`, `POST /api/conversations`, `GET /api/conversations/{conversation_id}`, `PATCH /api/conversations/{conversation_id}`, `DELETE /api/conversations/{conversation_id}`
- **Thread Memory Inspection & Clear:** `GET /api/memory/{conversation_id}/summary`, `GET /api/memory/{conversation_id}/entities`, `GET /api/memory/{conversation_id}/semantic`, `GET /api/memory/{conversation_id}/episodes`, `DELETE /api/memory/{conversation_id}`
- **Long-Term User Memory CRUD:** `GET /api/memory/long-term`, `POST /api/memory/long-term`, `PATCH /api/memory/long-term/{memory_id}`, `DELETE /api/memory/long-term/{memory_id}`, `DELETE /api/memory/long-term`

### Testing Against PostgreSQL (`chatbot_test_db`)

1. Ensure `TEST_DATABASE_URL` in `chatbot/backend/.env` points to `postgresql+psycopg://.../chatbot_test_db` (SQLite is rejected by configuration validation and tests).
2. `tests/conftest.py` creates tables once per session and truncates tables cleanly between tests so test runs remain isolated and repeatable.
3. Run the entire test suite (36 tests across basic chat, conversations, buffer/window, summary/summary_buffer, entity, semantic + pgvector, episodic, and long-term cross-session memory):

```bash
cd chatbot/backend
uv run pytest -v
```








