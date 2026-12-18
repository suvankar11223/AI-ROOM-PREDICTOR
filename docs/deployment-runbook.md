# Staywise Operations, Deployment & Disaster Recovery Runbook

## 1. Local Development Setup

### Backend
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1 | Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
ruff check app tests
pytest -v
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### Frontend
```bash
cd frontend
npm ci
npm run typecheck
npm run lint
npm test
npm run build
npm run dev
```

### Full Containerized Stack (Production-Equivalent)
```bash
docker compose up --build -d
# Frontend: http://127.0.0.1:8080
# Backend health: http://127.0.0.1:8000/health/ready
```

## 2. Environment Configuration

See `.env.example` for the complete list of variables:
- `ENVIRONMENT`: `development | test | staging | production`
- `CORS_ORIGINS`: Comma-separated exact HTTPS origins allowed in staging/production (wildcard `*` is rejected at startup)
- `VERIFY_ARTIFACT_CHECKSUMS`: Keep `true` so `.joblib` files are SHA-256 verified prior to deserialization
- `VITE_API_BASE_URL`: Build-time frontend API origin (leave empty when proxying `/api/v1/*` on the same origin)

## 3. Vercel Multi-Service Deployment

The root `vercel.json` defines the `staywise-api` FastAPI service and the `frontend` Vite service. Requests under `/api/*` are routed to `staywise-api`; all other paths are routed to the frontend. The frontend uses same-origin `/api/v1/*` requests in production.

No service binding is configured: the browser calls the API through its public rewrite, and there are no server-side service-to-service calls. The root API service imports the application from `backend/` and needs the model artifacts under `ml/artifacts/`; do not deploy `backend/` as a separate duplicate API service. `ml/research/` contains research scripts, not a network service.

## 4. Health & Monitoring Endpoints

| Endpoint | Purpose | Healthy Response |
|---|---|---|
| `GET /health/live`, `/api/v1/health/live` | Liveness probe | `200 {"status": "alive", ...}` |
| `GET /health`, `/health/ready`, `/api/v1/health`, `/api/v1/health/ready` | Readiness probe (verifies both ML bundles loaded) | `200 {"status": "ok", "models_loaded": true}` (`503` if unloaded) |
| `GET /api/v1/models` | Loaded model versions & formats | `200` (`503` if unloaded) |
| `GET /api/v1/metrics` | Request counts, prediction counts by mode/class, average latency | `200` JSON |

## 5. Rollback Procedure

### Frontend (Vercel)
1. Identify the last known-good deployment URL or ID:
   ```bash
   vercel ls
   ```
2. Promote/rollback immediately to the known-good deployment:
   ```bash
   vercel rollback <deployment-url-or-id>
   ```

### Backend Container (GHCR / Render / Docker Host)
1. Identify the last known-good commit SHA tag (`sha-<40-char-sha>` or `prod-<sha>`) from GitHub Actions summary or GHCR packages.
2. Re-deploy that exact immutable image tag or digest:
   ```bash
   docker pull ghcr.io/suvankar11223/ai-room-predictor-backend:prod-<known-good-sha>
   ```
   Or re-run `.github/workflows/deploy-production.yml` via **workflow_dispatch** with `git_ref` set to the known-good commit SHA / release tag.
3. Verify `/health/ready` returns HTTP 200 and `POST /api/v1/predict` succeeds.

## 6. Disaster Recovery & Incident Response

1. **Corrupted or tampered model artifact**: Startup fails immediately with `Checksum verification failed`. Restore `ml/artifacts/*.joblib` from the signed release commit/tag and verify checksums against `ml/model_metadata.json`.
2. **Database recovery**: Not applicable — Staywise is stateless and stores no user database.
3. **API abuse / spike**: Adjust `RATE_LIMIT_REQUESTS` and `RATE_LIMIT_WINDOW_SECONDS` or enable edge WAF rules.
4. **Exposed secret**: Rotate the affected token (`VERCEL_TOKEN`, `RENDER_DEPLOY_HOOK_*`) immediately in the provider dashboard and GitHub Environment Secrets, and inspect TruffleHog logs in `.github/workflows/security.yml`.
