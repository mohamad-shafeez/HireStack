# Cross-Run User Preferences (LangGraph Store)

HireStack uses LangGraph's built-in `InMemoryStore` (`langgraph.store.memory.InMemoryStore`) compiled directly into the `StateGraph` (`graph_builder.compile(checkpointer=..., store=...)`) to remember lightweight reporting preferences across separate research runs.

## What Is Stored (and What Is Blocked)

`app/services/memory/store.py` enforces a strict allowlist of safe preference keys:

- **Allowed**: `preferred_currency` (3-letter ISO currency code such as `INR`, `USD`, `EUR`), `preferred_work_mode`, `preferred_seniority`, `preferred_country`.
- **Blocked**: Credentials, API keys (`GEMINI_API_KEY`, `GROQ_API_KEY`, `ADZUNA_APP_KEY`), tokens, passwords, and raw private job descriptions (`existing_jd`) are explicitly rejected and never written to the Store.

## Preference Resolution Precedence

At the start of every run, the `resolve_preferences` LangGraph node runs right after `initialize_run`:

1. **Explicit current-run value wins**: If the user provides a `currency` in the current request (for example, `USD`), HireStack uses `USD` for this run and saves `preferred_currency = "USD"` to the LangGraph Store for future runs.
2. **Saved preference fallback**: If the user omits `currency` in a later run, HireStack reads `preferred_currency` from the LangGraph Store and applies it automatically, noting `"loaded from LangGraph Store preferences"` in `RunNotes`.
3. **No preference set**: If neither the current request nor the Store specifies a currency, HireStack leaves reporting currency unset and determines the dominant currency from collected postings.

## Data Separation

| Data Type | Storage Location | Scope |
| --- | --- | --- |
| Graph checkpoints & interrupts | LangGraph `MemorySaver` checkpointer | Per-run (`thread_id`), process lifetime |
| Collected postings, final reports & execution traces | Local SQLite (`data/talent_market_scout.db`) | Durable on local disk per `run_id` |
| User reporting preferences | LangGraph `InMemoryStore` | Cross-run (`("hirestack", "user_preferences", user_id)`), process lifetime |

## Batch 6 Store & Checkpointer Review (Honest Limitation)

During Batch 6, we inspected the installed `langgraph==1.3.3` package directly (`pkgutil.iter_modules`):
- `langgraph.checkpoint` bundles `['base', 'memory', 'serde']` (`MemorySaver` only; `SqliteSaver` is not installed).
- `langgraph.store` bundles `['base', 'memory']` (`InMemoryStore` only; `SqliteStore` is not installed).

Because both `MemorySaver` and `InMemoryStore` live in Python process memory, paused HITL threads and saved cross-run user preferences persist across runs within a single running server process, and reset when the server restarts. Completed reports, postings, and Glass-Box trace events are persisted durably in local SQLite (`data/talent_market_scout.db`). HireStack documents this honestly and never claims durable disk persistence for `MemorySaver` or `InMemoryStore`.
