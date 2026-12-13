# Deployment Guide — HireStack

**Deployment Readiness:** Containerized single-instance FastAPI deployment (`Dockerfile` + `render.yaml` configured with `plan: free`, `numInstances: 1`, and `healthCheckPath: /health`). Note that Render's free tier spins down (sleeps) after inactivity, resetting process-local `MemorySaver` checkpoints and `InMemoryStore` preferences.

## Architecture & Runtime Requirements

HireStack is a single FastAPI service that serves both the `/api/*` endpoints and the static vanilla HTML/CSS/JS frontend (`frontend/`).

### Critical Single-Instance Constraint
Run HireStack with **1 instance and `--workers 1`**:
- **Checkpointer (`MemorySaver`)** stores paused HITL threads (`interrupt()` / `Command(resume=...)`) in process memory. Multiple workers or replicas would break same-thread resumption unless replaced with a shared database checkpointer (such as `PostgresSaver`).
- **Long-Term Preferences (`InMemoryStore`)** is also process-local and resets on container restart.
- **SQLite (`data/talent_market_scout.db`)** stores completed reports, collected postings, and Glass-Box trace events locally; mount a persistent disk volume if you want completed reports to survive container redeploys.

## Required Environment Variables

Configure these in your hosting provider's secret/environment dashboard (never commit `.env`):

- `APP_ENV=production`
- `CORS_ORIGINS=https://your-deployed-domain.example`
- `LLM_PROVIDER=google`
- `LLM_MODEL=<your-gemini-model-id>`
- `GEMINI_API_KEY=<secret>`
- `LLM_FALLBACK_PROVIDER=groq` *(optional)*
- `LLM_FALLBACK_MODEL=<your-groq-model-id>` *(optional)*
- `GROQ_API_KEY=<secret>` *(optional; keys at https://console.groq.com/keys)*
- `ADZUNA_APP_ID=<secret>`
- `ADZUNA_APP_KEY=<secret>`
- `ADZUNA_COUNTRY=in` *(or `us`, `gb`, etc.)*

Note: Hosting tiers, Gemini quotas, Groq quotas, and Adzuna rate limits can change over time; do not assume permanently free or unlimited usage.

## Deploying with Docker

```bash
docker build -t hirestack:latest .
docker run -p 8000:8000 --env-file .env hirestack:latest
```

Verify health:
```bash
curl http://127.0.0.1:8000/health
```

## Deploying on Render (using `render.yaml`)

1. Push the repository to GitHub (confirming `.env` and `*.db` are excluded via `.gitignore`).
2. In Render, choose **New -> Blueprint** and select the repository (`render.yaml` is pre-configured with `plan: free`, `numInstances: 1`, `healthCheckPath: /health`, and free-tier-safe defaults `LLM_PRIMARY_MAX_RETRIES=0`, `ANALYSIS_BATCH_SIZE=15`, `ANALYSIS_MAX_CONCURRENCY=2`).
3. Fill in the `sync: false` environment variables (`GEMINI_API_KEY`, `LLM_MODEL`, `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, `CORS_ORIGINS`, and optional Groq fallback variables).
4. Deploy and verify `GET https://<your-service>/health` returns HTTP `200` and the HireStack UI loads at `/`. Because Render's free tier sleeps after inactivity, in-memory `MemorySaver` runs should be completed in one active session.
