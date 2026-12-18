from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "ml" / "artifacts"

# Trusted SHA-256 checksums recorded in ml/model_metadata.json.
# Checked before joblib.load() so tampered or corrupted artifacts are never deserialized.
EXPECTED_ARTIFACT_SHA256: dict[str, str] = {
    "without_reviews": "e6b586302ab1f99315628c829aac0c13a442495f2e9a7c4b0ce956a020e36f20",
    "with_reviews": "00c5c2960306640fc6deee510736cbc48107eb28cb5b3aade995e83856154145",
}

API_TITLE = "NYC Airbnb Room Type Predictor API"
API_VERSION = "1.0.0"

_VALID_ENVIRONMENTS = {"development", "test", "staging", "production"}
_VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None or not value.strip():
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean configuration value: {value!r}")


def _parse_int(value: str | None, default: int, minimum: int = 0) -> int:
    if value is None or not value.strip():
        return default
    parsed = int(value.strip())
    if parsed < minimum:
        raise ValueError(f"Configuration integer must be >= {minimum}, got {parsed}.")
    return parsed


def _parse_cors_origins(raw: str | None, environment: str) -> tuple[str, ...]:
    if raw is None or not raw.strip():
        if environment in {"development", "test"}:
            return ("http://localhost:5173", "http://127.0.0.1:5173")
        return ()

    origins: list[str] = []
    for item in raw.split(","):
        origin = item.strip().rstrip("/")
        if not origin:
            continue
        if origin == "*":
            raise ValueError("Wildcard '*' is not permitted in CORS_ORIGINS.")
        if not (origin.startswith("http://") or origin.startswith("https://")):
            raise ValueError(f"CORS origin must start with http:// or https://: {origin!r}")
        origins.append(origin)
    return tuple(dict.fromkeys(origins))


@dataclass(frozen=True)
class Settings:
    environment: str
    log_level: str
    cors_origins: tuple[str, ...]
    artifact_dir: Path
    verify_artifact_checksums: bool
    enable_api_docs: bool
    rate_limit_requests: int
    rate_limit_window_seconds: int
    max_request_body_bytes: int


def load_settings() -> Settings:
    environment = os.getenv("ENVIRONMENT", "development").strip().lower() or "development"
    if environment not in _VALID_ENVIRONMENTS:
        raise ValueError(
            f"Invalid ENVIRONMENT {environment!r}. Expected one of: {sorted(_VALID_ENVIRONMENTS)}"
        )

    log_level = os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO"
    if log_level not in _VALID_LOG_LEVELS:
        raise ValueError(
            f"Invalid LOG_LEVEL {log_level!r}. Expected one of: {sorted(_VALID_LOG_LEVELS)}"
        )

    artifact_dir_raw = os.getenv("MODEL_ARTIFACT_DIR", "").strip()
    artifact_dir = Path(artifact_dir_raw).resolve() if artifact_dir_raw else DEFAULT_ARTIFACT_DIR

    cors_origins = _parse_cors_origins(os.getenv("CORS_ORIGINS"), environment)
    verify_artifact_checksums = _parse_bool(os.getenv("VERIFY_ARTIFACT_CHECKSUMS"), True)
    enable_api_docs = _parse_bool(os.getenv("ENABLE_API_DOCS"), environment != "production")
    rate_limit_requests = _parse_int(os.getenv("RATE_LIMIT_REQUESTS"), 120, minimum=0)
    rate_limit_window_seconds = _parse_int(os.getenv("RATE_LIMIT_WINDOW_SECONDS"), 60, minimum=1)
    max_request_body_bytes = _parse_int(os.getenv("MAX_REQUEST_BODY_BYTES"), 65536, minimum=1024)

    return Settings(
        environment=environment,
        log_level=log_level,
        cors_origins=cors_origins,
        artifact_dir=artifact_dir,
        verify_artifact_checksums=verify_artifact_checksums,
        enable_api_docs=enable_api_docs,
        rate_limit_requests=rate_limit_requests,
        rate_limit_window_seconds=rate_limit_window_seconds,
        max_request_body_bytes=max_request_body_bytes,
    )


def get_model_files(artifact_dir: Path | None = None) -> dict[str, Path]:
    base = artifact_dir or DEFAULT_ARTIFACT_DIR
    return {
        "without_reviews": base / "airbnb_room_type_without_reviews.joblib",
        "with_reviews": base / "airbnb_room_type_with_reviews.joblib",
    }


MODEL_FILES = get_model_files(DEFAULT_ARTIFACT_DIR)
