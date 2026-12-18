import time

from fastapi import APIRouter, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse

from app.core.config import API_TITLE, API_VERSION
from app.schemas.prediction import PredictionRequest, PredictionResponse
from app.services.prediction_service import predict_listing

router = APIRouter(prefix="/api/v1", tags=["prediction"])
health_router = APIRouter(tags=["health"])


@health_router.get("/")
def service_root(request: Request):
    registry = request.app.state.model_registry
    settings = getattr(request.app.state, "settings", None)
    payload: dict[str, object] = {
        "service": API_TITLE,
        "version": API_VERSION,
        "status": "ok" if registry.ready else "not_ready",
        "models_loaded": bool(registry.ready),
        "endpoints": {
            "health": "/health/ready",
            "models": "/api/v1/models",
            "predict": "/api/v1/predict",
            "metrics": "/api/v1/metrics",
        },
    }
    if settings is not None and settings.enable_api_docs:
        payload["docs"] = "/docs"
    return payload


def _readiness_payload(request: Request) -> tuple[int, dict[str, object]]:
    registry = request.app.state.model_registry
    settings = getattr(request.app.state, "settings", None)
    ready = bool(registry.ready)
    status_code = status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE
    payload: dict[str, object] = {
        "status": "ok" if ready else "not_ready",
        "models_loaded": ready,
        "version": API_VERSION,
    }
    if settings is not None:
        payload["environment"] = settings.environment
    return status_code, payload


@health_router.get("/health")
def root_health(request: Request):
    code, payload = _readiness_payload(request)
    return JSONResponse(status_code=code, content=payload)


@health_router.get("/health/live")
@router.get("/health/live")
def liveness():
    return {"status": "alive", "version": API_VERSION}


@health_router.get("/health/ready")
@router.get("/health/ready")
@router.get("/health")
def readiness(request: Request):
    code, payload = _readiness_payload(request)
    return JSONResponse(status_code=code, content=payload)


@router.get("/models")
def models(request: Request):
    registry = request.app.state.model_registry
    if not registry.ready:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Models are not loaded.")
    return {"available_models": registry.status()}


@router.get("/metrics")
def metrics(request: Request):
    registry = request.app.state.model_registry
    tracker = request.app.state.metrics
    return tracker.snapshot(models_loaded=bool(registry.ready))


@router.post("/predict", response_model=PredictionResponse)
def predict(request_body: PredictionRequest, request: Request, response: Response):
    registry = request.app.state.model_registry
    if not registry.ready:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Models are not loaded.")
    started = time.perf_counter()
    try:
        result = predict_listing(request_body, registry)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    tracker = getattr(request.app.state, "metrics", None)
    if tracker is not None:
        tracker.record_prediction(
            mode=result["mode"],
            predicted_class=result["predicted_room_type"],
            duration_ms=elapsed_ms,
        )
    response.headers["Cache-Control"] = "no-store"
    return result
