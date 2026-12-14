# LLM Memory Concepts & Architecture Guide

A practical, jargon-free guide to every memory mechanism implemented in this chatbot, with concrete examples and direct pointers to the codebase.

---

## 1. Why LLMs Need Memory (Stateless vs. Stateful)

By itself, Google Gemini (like every LLM API) is **stateless**. Every API request is like talking to someone with zero recollection of what happened five seconds ago unless you hand them notes along with your question.

- **Stateless turn (`memory_strategy="none"`):**
  - Sends only `[SystemPrompt, CurrentUserMessage]`.
  - Turn 1: `"My name is Kishore."` -> *"Nice to meet you, Kishore!"*
  - Turn 2: `"What is my name?"` -> *"I don't have access to previous messages."*
- **Context Window vs. Persistent Memory:**
  - The **context window** is the maximum number of tokens Gemini can read in a *single* API call.
  - **Persistent memory** lives in **PostgreSQL** (`messages`, `checkpoints`, `memory_summaries`, `entity_memories`, `semantic_memories`, `episodic_memories`) across requests and server restarts.
  - Before calling Gemini, our backend reads the right slice from PostgreSQL and builds a tailored prompt.

---

## 2. Architecture at a Glance

### Request & Memory Pipeline (`POST /api/chat`)

```mermaid
flowchart LR
    U[Vue 3 Chat UI] --> API[FastAPI POST /api/chat]
    API --> Pre{Pre-Turn Retrieval}
    Pre -->|Summary / Buffer| Sum[(memory_summaries)]
    Pre -->|Entity| Ent[(entity_memories)]
    Pre -->|Semantic| Sem[(semantic_memories + pgvector)]
    Pre -->|Episodic| Epi[(episodic_memories + pgvector)]
    Pre -->|Long-Term ON| Ltm[(semantic_memories scope='user')]
    Pre --> Commit[db.commit to avoid lock wait]
    Commit --> LG[LangGraph StateGraph + PostgresSaver]
    LG --> Trim[select_context_messages / trim_messages]
    Trim --> Gemini[ChatGoogleGenerativeAI]
    Gemini --> Save[append_turn_messages -> messages table]
    Save --> Post[Post-Turn Extractor: Entity / Semantic / Episodic / Long-Term]
    Post --> Debug[ChatResponse + memory_debug inspector payload]
```

### Short-Term vs. Long-Term Storage Map

| Storage Layer | PostgreSQL Table | Scope | Purpose |
| :--- | :--- | :--- | :--- |
| Transcript | `conversations`, `messages` | `conversation` | Human-readable chat history in deterministic `sequence_number` order |
| Graph State | `checkpoints`, `checkpoint_blobs`, `checkpoint_writes` | `thread_id` | LangGraph `PostgresSaver` runtime message state across restarts |
| Summaries | `memory_summaries` | `conversation` | Compressed summary of evicted older messages |
| Entities | `entity_memories` | `conversation` | Structured profiles for people, projects, and tools |
| Semantic Facts | `semantic_memories` (`scope="conversation"`) | `conversation` | Thread facts indexed with `Vector(768)` (`HNSW`) + `is_active` |
| Episodes | `episodic_memories` | `conversation` | Timestamped experiences/outcomes indexed with `Vector(768)` |
| Long-Term Profile | `semantic_memories` (`scope="user"`) | `user` | Cross-conversation preferences/profile surviving thread deletion |

---

## 3. All Memory Strategies (Simple Explanation + Examples)

### A. Buffer Memory (`memory_strategy="buffer"`)

- **What it is:** Keeps **every single message** in the thread and sends the full history to Gemini on every turn.
- **Simple analogy:** Handing over the entire chat transcript before asking the next question.
- **Concrete Example:**
  - Turn 1: `"I am building a FastAPI app."` (Sent: `[System, Turn 1]`)
  - Turn 2: `"Remind me how to add CORS."` (Sent: `[System, Turn 1, Reply 1, Turn 2]`)
  - Turn 3: `"What framework am I using?"` -> Gemini reads Turn 1 and replies **"FastAPI"**.
- **Pros & Cons:** Zero information loss inside a thread, but token usage grows linearly every turn until you hit context limits.
- **Code:** `select_context_messages()` in `backend/app/memory/short_term.py`.

---

### B. Window Memory (`memory_strategy="window"`, `window_size=N`)

- **What it is:** Sends only the **latest `N` messages** (`trim_messages(..., strategy="last", start_on="human")`), dropping older turns from the LLM prompt while keeping the complete transcript safely saved in PostgreSQL.
- **Simple analogy:** Looking only at the last page of your notebook while keeping earlier pages filed away.
- **Concrete Example (`window_size = 2`):**
  - Turn 1: `"My favorite city is Kyoto."`
  - Turn 2: `"Tell me a 1-line SQL tip."`
  - Turn 3: `"What is my favorite city?"`
  - Because `window_size = 2`, older turns fell out of the window (`dropped_messages > 0`). Gemini does **not** see Turn 1 and says it doesn't know — yet switching the dropdown back to **Buffer** immediately restores full recall because PostgreSQL kept Turn 1!
- **When to use:** Predictable token cost for support bots or multi-step Q&A where only recent turns matter.
- **Code:** `select_context_messages()` in `backend/app/memory/short_term.py`.

---

### C. Summary Memory (`memory_strategy="summary"`)

- **What it is:** Incrementally compresses older turns into a running text summary in `memory_summaries` and sends `[System + Running Summary, Current User Message]`.
- **Simple analogy:** Reading executive bullet-point meeting minutes before today's meeting instead of rereading every transcript word-for-word.
- **Concrete Example:**
  - Turns 1-3 discuss your name (`Kishore`), stack (`FastAPI + PostgreSQL`), and deadline (`Friday`).
  - Before Turn 4, `prepare_summary_for_turn()` folds unsummarized messages into:
    > *"User Kishore is building a FastAPI + PostgreSQL app due Friday."*
  - Prompt sent on Turn 4: `[System + Summary, Turn 4 user message]`.
- **Optimization:** `summarized_up_to_seq` tracks the last compressed message so earlier turns are never re-summarized unnecessarily.
- **Code:** `backend/app/memory/summary.py`, `GET /api/memory/{conversation_id}/summary`.

---

### D. Summary Buffer Memory (`memory_strategy="summary_buffer"`, `window_size=N`)

- **What it is:** Combines **Summary Memory** (for older evicted messages) with **Window Memory** (for the latest `N` raw messages).
- **Simple analogy:** Executive summary of last month's work **plus** exact word-for-word chat from the last 5 minutes.
- **Concrete Example (`window_size = 2`):**
  - Turns 1-2 (`evicted`) -> compressed into PostgreSQL summary.
  - Turn 3 -> kept verbatim inside the `window_size = 2` raw tail.
  - Prompt sent on Turn 4: `[System + Summary of Turns 1-2, Raw Turn 3, Current Turn 4]`.
- **Why it shines:** Best general-purpose trade-off — preserves long-range context without losing exact code snippets or wording from the current exchange.
- **Code:** `prepare_summary_for_turn()` in `backend/app/memory/summary.py`.

---

### E. Entity Memory (`memory_strategy="entity"`)

- **What it is:** Extracts **structured profiles** about named people, projects, organizations, and tools into `entity_memories` and injects relevant entity cards into the prompt.
- **Simple analogy:** A CRM contact card for every person or project mentioned in chat.
- **Concrete Example:**
  - Turn 1: `"Alice is a backend developer working on Project Orion at Acme Corp."`
    - Stored entities:
      - `Alice` (`person`): `["backend developer", "works on Project Orion", "works at Acme Corp"]`
      - `Project Orion` (`project`): `["worked on by Alice"]`
  - Turn 2 (later, outside `window_size=2`): `"Alice switched from Acme Corp to Beta Labs."`
    - Existing `Alice` row is merged/updated in place (case-insensitive match on `"alice"`, deduplicated).
  - Turn 3: `"Who is Alice and where does she work now?"` -> retrieves `Alice` card and answers **Beta Labs**.
- **Optimization:** `should_extract_entities()` skips short greetings (`"hi"`, `"thanks"`) to avoid extra Gemini extraction calls.
- **Code:** `backend/app/memory/entity.py`, `GET /api/memory/{conversation_id}/entities`.

---

### F. Semantic Memory (`memory_strategy="semantic"` + `pgvector`)

- **What it is:** Distills durable **facts and preferences**, turns them into **768-dimensional vector embeddings** using Google Gemini (`gemini-embedding-001`), stores them in PostgreSQL (`pgvector` + HNSW index), and retrieves relevant facts by **meaning** rather than exact keyword overlap.
- **Simple analogy:** A searchable smart sticky-note board organized by *topic meaning* instead of alphabetical order.
- **Concrete Example (Different Wording & Conflict Resolution):**
  - Turn 1: `"I prefer dark mode and PostgreSQL for backend storage."`
    - Stored in `semantic_memories` with `category="preference"` and `embedding=Vector(768)`.
  - Turn 2 (push Turn 1 outside `window_size=2`): `"Give me a 1-sentence tip for making coffee."`
  - Turn 3 (completely different words!): `"Which database fits my backend stack?"`
    - Notice *"database"* and *"stack"* were never in Turn 1 (*"PostgreSQL"* and *"backend storage"*), yet `cosine_distance()` matches Turn 1 and Gemini answers **PostgreSQL**!
  - Turn 4 (conflict update): `"Actually, switch my backend storage preference from PostgreSQL to MongoDB."`
    - Inserts `"User prefers MongoDB for backend storage"` (`is_active=True`) and marks the old PostgreSQL row `is_active=False` with `superseded_by_id` so outdated facts stop polluting prompts.
- **Code:** `backend/app/memory/semantic.py`, `GET /api/memory/{conversation_id}/semantic`.

---

### G. Episodic Memory (`memory_strategy="episodic"`)

- **What it is:** Stores **timestamped interaction events** (`title`, `event_summary`, `outcome`, `occurred_at`, `metadata`) in `episodic_memories` whenever something notable happens (a bug fix, architecture decision, or milestone), and retrieves related past episodes via `pgvector`.
- **Semantic vs. Episodic at a Glance:**
  - **Semantic:** *"User prefers PostgreSQL."* (**What is true**)
  - **Episodic:** *"On Dec 14, FastAPI timed out due to an open SQLAlchemy lock -> fixed by committing before LLM invocation."* (**What happened, when, and how it turned out**)
- **Concrete Example:**
  - Turn 1: `"Our FastAPI endpoint timed out because SQLAlchemy held a lock during checkpoint setup. We fixed it by committing db before calling the LLM."`
    - Stored 1 episode with timestamp, `outcome`, and `metadata={"event_type": "bugfix", "tags": ["fastapi", "sqlalchemy"]}`.
  - Turn 2: `"What is the capital of Japan?"` -> Routine trivia returns `null` (not recorded!).
  - Turn 3 (different wording): `"How did we solve that backend stall earlier?"` -> Cosine similarity recalls the SQLAlchemy lock episode + outcome.
- **Code:** `backend/app/memory/episodic.py`, `GET /api/memory/{conversation_id}/episodes`.

---

### H. Long-Term Cross-Session Memory (`long_term_enabled=True`)

- **What it is:** Persistent **user-scoped** (`scope="user"`) memory shared **across separate conversations** for a single `user_id`, independent of whichever short-term strategy is selected.
- **Short-Term Thread Memory vs. Long-Term Memory:**
  - **Short-Term (`scope="conversation"`):** Lives inside Thread A. When you open Thread B, Thread A's history/summary/window is invisible.
  - **Long-Term (`scope="user"`):** Lives on the **user profile** (`user_id`). Thread B can recall preferences you shared in Thread A — and even if you delete Thread A (`ON DELETE SET NULL`), your user memories survive until you edit or delete them.
- **Concrete Example:**
  - **Conversation 1 (`user_id="alice"`, `Long-Term = ON`):**
    > User: *"My preferred programming language is Python."*  
    > Extracted with `scope="user"`, `user_id="alice"`, `conversation_id=<conv1>`.
  - **Conversation 2 (`user_id="alice"`, brand new thread, `Long-Term = ON`):**
    > User: *"Which programming language do I prefer?"*  
    > Retrieved from `scope="user"` via `pgvector` -> Gemini replies: **"Based on your preferences, your preferred programming language is Python."**
  - **User Isolation (`user_id="bob"`):**
    > Bob's conversations and `GET /api/memory/long-term?user_id=bob` never see Alice's memories.
- **Full CRUD:** Create (`POST /api/memory/long-term`), list (`GET`), edit/re-embed (`PATCH`), delete single/all (`DELETE`), or clear only a thread's derived memory (`DELETE /api/memory/{conversation_id}`).
- **Code:** `backend/app/memory/long_term.py`, `backend/app/api/memory.py`.

---

## 4. Quick Comparison Table

| Mechanism | What Goes in Prompt | Token Cost | Cross-Thread? | Best For |
| :--- | :--- | :--- | :--- | :--- |
| `none` | `[System, Current]` | Constant (tiny) | No | One-off stateless prompts |
| `buffer` | Full chat history | Grows linearly | No | Short chats needing verbatim context |
| `window` | Last `N` messages | Bounded | No | Predictable token budgets |
| `summary` | Running summary + current | Nearly flat | No | Very long sessions |
| `summary_buffer` | Summary + last `N` raw | Low & bounded | No | Long technical chats |
| `entity` | Matched entity cards + window | Low | No | Tracking people, companies, projects |
| `semantic` | Top cosine-similar facts + window | Low | No | Preference recall with different wording |
| `episodic` | Top cosine-similar events + window | Low | No | Recalling troubleshooting & past decisions |
| `Long-Term` toggle | Adds `scope="user"` facts | +Small fixed block | **Yes** | Persistent user profile across sessions |

---

## 5. Modern LangChain & LangGraph APIs vs. Deprecated Legacy Classes

Older tutorials used classes like `ConversationBufferMemory`, `ConversationBufferWindowMemory`, `ConversationSummaryMemory`, `ConversationEntityMemory`, and `VectorStoreRetrieverMemory` from `langchain.memory`. Those legacy abstractions were deprecated because they coupled prompt string formatting directly to memory state and did not cleanly handle multi-user concurrency or persistence.

This project uses the **supported modern architecture**:
- **Messages & Trimming (`langchain_core.messages`):** `SystemMessage`, `HumanMessage`, `AIMessage`, and `trim_messages(...)` for deterministic window slicing.
- **Google Gemini (`langchain_google_genai`):** `ChatGoogleGenerativeAI` and `GoogleGenerativeAIEmbeddings` (`output_dimensionality=768`).
- **Graph State & Checkpointing (`langgraph`):** `StateGraph(MessagesState)` compiled with `PostgresSaver` (`langgraph-checkpoint-postgres`), keyed by `configurable={"thread_id": str(conversation_id)}`.
- **Explicit PostgreSQL + `pgvector` Stores:** Derived memory tables (`memory_summaries`, `entity_memories`, `semantic_memories`, `episodic_memories`) managed through SQLAlchemy 2.0 + Alembic migrations so inspection, editing, deletion, conflict resolution, and user isolation remain completely transparent.
