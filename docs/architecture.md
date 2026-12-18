# Staywise System Architecture

## Overview

Staywise is a full-stack machine-learning web application that classifies New York City Airbnb listings into one of three room types (`Entire home/apt`, `Private room`, `Shared room`) using two versioned `scikit-learn` v3 model bundles trained on `AB_NYC_2019.csv`.

## Runtime Components

1. **Frontend (`frontend/`)**
   - React 19 + TypeScript + Vite 6 single-page application.
   - Communicates with the backend via `frontend/src/services/api.ts` using `VITE_API_BASE_URL` (defaults to `http://127.0.0.1:8000` in development and same-origin `""` in production when behind a unified reverse proxy).
   - Never loads `.joblib` or `.pkl` files directly in the browser.

2. **Backend Inference API (`backend/`)**
   - FastAPI + Uvicorn ASGI service (`backend/app/main.py`).
   - Validates configuration at startup (`backend/app/core/config.py`).
   - Verifies SHA-256 checksums of both `.joblib` bundles against `EXPECTED_ARTIFACT_SHA256` before deserialization (`backend/app/services/model_registry.py`).
   - Enforces strict Pydantic v2 input schemas (`ListingFeatures`, `PredictionRequest`) rejecting unknown fields, invalid bounds, blank strings, and non-finite floats (`NaN`/`Infinity`).
   - Exposes operational probes (`/health`, `/health/live`, `/health/ready`, `/api/v1/health`, `/api/v1/health/live`, `/api/v1/health/ready`), model catalog (`/api/v1/models`), operational telemetry (`/api/v1/metrics`), and prediction (`/api/v1/predict`).
   - Applies security headers, `X-Request-ID` tracing, structured JSON request logging, payload size limits (`MAX_REQUEST_BODY_BYTES`), and per-IP sliding-window rate limiting on `/api/v1/predict`.

3. **ML Artifacts (`ml/`)**
   - `ml/artifacts/airbnb_room_type_without_reviews.joblib` (8-feature model bundle)
   - `ml/artifacts/airbnb_room_type_with_reviews.joblib` (10-feature model bundle)
   - `ml/model_metadata.json` (holdout metrics, SHA-256 checksums, and open validation gates)

## CI/CD & Container Architecture

- **CI (`.github/workflows/ci.yml`)**: Runs on PRs and pushes to `main` — executes backend lint (`ruff`), `pytest` contract & security suite, live uvicorn smoke tests, frontend `tsc` typecheck, `eslint`, `vitest`, `vite build`, multi-stage Docker builds, container smoke tests, and Trivy vulnerability scans.
- **Security (`.github/workflows/security.yml`)**: Runs `pip-audit`, `npm audit`, TruffleHog verified secret scanning, CodeQL (Python + JS/TS), and CycloneDX SBOM generation.
- **Staging & Production CD (`.github/workflows/deploy-staging.yml`, `deploy-production.yml`, `release.yml`)**: Publishes immutable commit-SHA container images to GitHub Container Registry (`ghcr.io`), supports environment-gated deployments, and runs post-deploy health/prediction verification.
