from __future__ import annotations

import math
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import health_router, router
from app.core.config import API_TITLE, API_VERSION, Settings, load_settings
from app.core.observability import RuntimeMetrics, SlidingWindowRateLimiter, configure_logging
from app.services.model_registry import ModelRegistry, model_registry

_HTTP_413 = getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413)


def _sanitize_json_value(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_json_value(v) for v in value]
    if isinstance(value, tuple):
        return [_sanitize_json_value(v) for v in value]
    return value


def _extract_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        first_hop = forwarded.split(",")[0].strip()
        if first_hop:
            return first_hop
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def create_app(
    settings: Settings | None = None,
    registry: ModelRegistry | None = None,
) -> FastAPI:
    resolved_settings = settings or load_settings()
    resolved_registry = registry or model_registry
    logger = configure_logging(resolved_settings.log_level)
    rate_limiter = SlidingWindowRateLimiter(
        max_requests=resolved_settings.rate_limit_requests,
        window_seconds=resolved_settings.rate_limit_window_seconds,
    )
    metrics_tracker = RuntimeMetrics()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.settings = resolved_settings
        application.state.model_registry = resolved_registry
        application.state.metrics = metrics_tracker
        if not resolved_registry.ready:
            resolved_registry.load_all(
                artifact_dir=resolved_settings.artifact_dir,
                verify_checksums=resolved_settings.verify_artifact_checksums,
            )
            logger.info(
                "Model artifacts loaded and verified (environment=%s)",
                resolved_settings.environment,
            )
        yield

    application = FastAPI(
        title=API_TITLE,
        version=API_VERSION,
        description="Prediction API for the NYC Airbnb room type research models.",
        docs_url="/docs" if resolved_settings.enable_api_docs else None,
        redoc_url="/redoc" if resolved_settings.enable_api_docs else None,
        openapi_url="/openapi.json" if resolved_settings.enable_api_docs else None,
        lifespan=lifespan,
    )
    application.state.settings = resolved_settings
    application.state.model_registry = resolved_registry
    application.state.metrics = metrics_tracker

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(_request: Request, exc: RequestValidationError):
        sanitized_errors = _sanitize_json_value(jsonable_encoder(exc.errors()))
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": sanitized_errors},
        )

    @application.middleware("http")
    async def security_and_observability_middleware(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
        client_ip = _extract_client_ip(request)
        started = time.perf_counter()

        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > resolved_settings.max_request_body_bytes:
                    return JSONResponse(
                        status_code=_HTTP_413,
                        content={
                            "detail": "Request payload exceeds allowed size limit.",
                            "request_id": request_id,
                        },
                        headers={"X-Request-ID": request_id},
                    )
            except ValueError:
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={"detail": "Invalid Content-Length header.", "request_id": request_id},
                    headers={"X-Request-ID": request_id},
                )

        if request.method == "POST" and request.url.path == "/api/v1/predict":
            allowed, retry_after = rate_limiter.allow(client_ip)
            if not allowed:
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={
                        "detail": "Rate limit exceeded. Please try again shortly.",
                        "request_id": request_id,
                    },
                    headers={"Retry-After": str(retry_after), "X-Request-ID": request_id},
                )

        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "Unhandled exception while processing request",
                extra={
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": 500,
                    "client_ip": client_ip,
                },
            )
            metrics_tracker.record_request(500)
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={"detail": "Internal server error.", "request_id": request_id},
                headers={"X-Request-ID": request_id},
            )

        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        metrics_tracker.record_request(response.status_code)

        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        is_https = (
            resolved_settings.environment == "production"
            or request.headers.get("x-forwarded-proto") == "https"
        )
        if is_https:
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"

        logger.info(
            "http_request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
                "client_ip": client_ip,
            },
        )
        return response

    if resolved_settings.cors_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=list(resolved_settings.cors_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "X-Request-ID"],
        )

    application.include_router(health_router)
    application.include_router(router)
    return application


app = create_app()
