from __future__ import annotations

import json
import logging
import sys
import threading
import time
from collections import defaultdict, deque


class JsonLogFormatter(logging.Formatter):
    """Formats log records as single-line JSON without leaking request payloads."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%SZ"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in ("request_id", "method", "path", "status_code", "duration_ms", "client_ip"):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        if record.exc_info and record.levelno >= logging.ERROR:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("staywise")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
    else:
        for handler in logger.handlers:
            handler.setFormatter(JsonLogFormatter())
    return logger


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-IP sliding-window rate limiter."""

    def __init__(self, max_requests: int, window_seconds: int) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, int]:
        if self.max_requests <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._hits[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
                return False, retry_after
            bucket.append(now)
            return True, 0


class RuntimeMetrics:
    """Lightweight, non-PII runtime counters for operational observability."""

    def __init__(self) -> None:
        self._started_at = time.monotonic()
        self._lock = threading.Lock()
        self._total_requests = 0
        self._error_requests = 0
        self._predictions_by_mode: dict[str, int] = defaultdict(int)
        self._predictions_by_class: dict[str, int] = defaultdict(int)
        self._prediction_latency_sum_ms = 0.0
        self._prediction_count = 0

    def record_request(self, status_code: int) -> None:
        with self._lock:
            self._total_requests += 1
            if status_code >= 500:
                self._error_requests += 1

    def record_prediction(self, mode: str, predicted_class: str, duration_ms: float) -> None:
        with self._lock:
            self._predictions_by_mode[mode] += 1
            self._predictions_by_class[predicted_class] += 1
            self._prediction_latency_sum_ms += duration_ms
            self._prediction_count += 1

    def snapshot(self, models_loaded: bool) -> dict[str, object]:
        with self._lock:
            avg_ms = (
                round(self._prediction_latency_sum_ms / self._prediction_count, 2)
                if self._prediction_count > 0
                else 0.0
            )
            return {
                "uptime_seconds": round(time.monotonic() - self._started_at, 2),
                "models_loaded": models_loaded,
                "total_requests": self._total_requests,
                "server_error_requests": self._error_requests,
                "total_predictions": self._prediction_count,
                "avg_prediction_latency_ms": avg_ms,
                "predictions_by_mode": dict(self._predictions_by_mode),
                "predictions_by_class": dict(self._predictions_by_class),
            }
