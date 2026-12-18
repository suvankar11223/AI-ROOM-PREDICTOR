"""ASGI entrypoint for root-level serverless platforms (e.g. Vercel FastAPI)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("MODEL_ARTIFACT_DIR", str(ROOT_DIR / "ml" / "artifacts"))

from app.main import app  # noqa: E402, F401
