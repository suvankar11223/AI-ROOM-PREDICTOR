import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import EXPECTED_ARTIFACT_SHA256, Settings, load_settings
from app.main import create_app
from app.ml.inference import predict, validate_input
from app.services.model_registry import ModelRegistry, compute_sha256

BASE_LISTING = {
    "neighbourhood_group": "Manhattan",
    "neighbourhood": "Midtown",
    "latitude": 40.7549,
    "longitude": -73.9840,
    "price": 180,
    "minimum_nights": 2,
    "availability_365": 120,
    "calculated_host_listings_count": 1,
}


def _make_settings(**overrides) -> Settings:
    defaults = load_settings()
    data = {
        "environment": defaults.environment,
        "log_level": defaults.log_level,
        "cors_origins": defaults.cors_origins,
        "artifact_dir": defaults.artifact_dir,
        "verify_artifact_checksums": defaults.verify_artifact_checksums,
        "enable_api_docs": defaults.enable_api_docs,
        "rate_limit_requests": defaults.rate_limit_requests,
        "rate_limit_window_seconds": defaults.rate_limit_window_seconds,
        "max_request_body_bytes": defaults.max_request_body_bytes,
    }
    data.update(overrides)
    return Settings(**data)


def test_liveness_and_readiness_endpoints():
    test_app = create_app(settings=_make_settings(), registry=ModelRegistry())
    with TestClient(test_app) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert root.json()["models_loaded"] is True
        paths = (
            "/health",
            "/health/live",
            "/health/ready",
            "/api/v1/health",
            "/api/v1/health/live",
            "/api/v1/health/ready",
        )
        for path in paths:
            res = client.get(path)
            assert res.status_code == 200, f"{path} failed: {res.text}"
            assert "X-Request-ID" in res.headers
            assert res.headers["X-Content-Type-Options"] == "nosniff"
            assert res.headers["X-Frame-Options"] == "DENY"


def test_readiness_returns_503_when_models_unloaded():
    registry = ModelRegistry()
    test_app = create_app(settings=_make_settings(), registry=registry)
    # Use TestClient without entering lifespan context so models stay unloaded
    client = TestClient(test_app)
    assert client.get("/health/live").status_code == 200
    assert client.get("/api/v1/health/live").status_code == 200
    for path in ("/health", "/health/ready", "/api/v1/health", "/api/v1/health/ready"):
        res = client.get(path)
        assert res.status_code == 503
        assert res.json()["models_loaded"] is False
    assert client.get("/api/v1/models").status_code == 503
    pred = client.post("/api/v1/predict", json={"mode": "without_reviews", "listing": BASE_LISTING})
    assert pred.status_code == 503


def test_artifact_checksum_verification_blocks_tampered_file(tmp_path: Path):
    defaults = load_settings()
    for name in ("airbnb_room_type_without_reviews.joblib", "airbnb_room_type_with_reviews.joblib"):
        shutil.copy2(defaults.artifact_dir / name, tmp_path / name)
    tampered = tmp_path / "airbnb_room_type_without_reviews.joblib"
    tampered.write_bytes(tampered.read_bytes() + b"\x00")

    registry = ModelRegistry()
    with pytest.raises(ValueError, match="Checksum verification failed"):
        registry.load_all(artifact_dir=tmp_path, verify_checksums=True)


def test_artifact_checksums_match_expected_constants():
    defaults = load_settings()
    for mode, expected in EXPECTED_ARTIFACT_SHA256.items():
        filename = f"airbnb_room_type_{mode}.joblib"
        assert compute_sha256(defaults.artifact_dir / filename) == expected


def test_cors_and_security_headers_and_metrics():
    settings = _make_settings(
        environment="production",
        cors_origins=("https://staywise.example.com",),
    )
    test_app = create_app(settings=settings, registry=ModelRegistry())
    with TestClient(test_app) as client:
        allowed = client.get("/api/v1/health", headers={"Origin": "https://staywise.example.com"})
        assert allowed.status_code == 200
        assert allowed.headers.get("access-control-allow-origin") == "https://staywise.example.com"
        assert "strict-transport-security" in allowed.headers
        assert allowed.headers.get("cache-control") == "no-store"

        disallowed = client.get("/api/v1/health", headers={"Origin": "https://evil.example.com"})
        assert disallowed.status_code == 200
        assert "access-control-allow-origin" not in disallowed.headers

        pred = client.post("/api/v1/predict", json={"mode": "without_reviews", "listing": BASE_LISTING})
        assert pred.status_code == 200
        metrics = client.get("/api/v1/metrics")
        assert metrics.status_code == 200
        body = metrics.json()
        assert body["models_loaded"] is True
        assert body["total_predictions"] >= 1


def test_input_validation_edge_cases():
    test_app = create_app(settings=_make_settings(), registry=ModelRegistry())
    with TestClient(test_app) as client:
        unknown_nb = {**BASE_LISTING, "neighbourhood": "Brand New Area"}
        res = client.post("/api/v1/predict", json={"mode": "without_reviews", "listing": unknown_nb})
        assert res.status_code == 200

        blank_nb = {**BASE_LISTING, "neighbourhood": "   "}
        res = client.post("/api/v1/predict", json={"mode": "without_reviews", "listing": blank_nb})
        assert res.status_code == 422

        extra = {**BASE_LISTING, "unexpected": "value"}
        res = client.post("/api/v1/predict", json={"mode": "without_reviews", "listing": extra})
        assert res.status_code == 422

        bad_json = client.post(
            "/api/v1/predict",
            content="{not-json",
            headers={"Content-Type": "application/json"},
        )
        assert bad_json.status_code == 422

        inf_payload = (
            '{"mode":"without_reviews","listing":{"neighbourhood_group":"Manhattan",'
            '"neighbourhood":"Midtown","latitude":40.75,"longitude":-73.98,"price":NaN,'
            '"minimum_nights":2,"availability_365":120,"calculated_host_listings_count":1}}'
        )
        nan_res = client.post(
            "/api/v1/predict",
            content=inf_payload,
            headers={"Content-Type": "application/json"},
        )
        assert nan_res.status_code == 422


def test_payload_size_limit_and_rate_limiting():
    settings = _make_settings(
        rate_limit_requests=2,
        rate_limit_window_seconds=60,
        max_request_body_bytes=2048,
    )
    test_app = create_app(settings=settings, registry=ModelRegistry())
    with TestClient(test_app) as client:
        payload = {"mode": "without_reviews", "listing": BASE_LISTING}
        assert client.post("/api/v1/predict", json=payload).status_code == 200
        assert client.post("/api/v1/predict", json=payload).status_code == 200
        limited = client.post("/api/v1/predict", json=payload)
        assert limited.status_code == 429
        assert "Retry-After" in limited.headers

        oversized = client.post(
            "/api/v1/predict",
            content="x" * 3000,
            headers={"Content-Type": "application/json"},
        )
        assert oversized.status_code == 413


def test_config_rejects_wildcard_cors_and_invalid_env(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", "*")
    with pytest.raises(ValueError, match="Wildcard"):
        load_settings()

    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    monkeypatch.setenv("ENVIRONMENT", "invalid_env")
    with pytest.raises(ValueError, match="Invalid ENVIRONMENT"):
        load_settings()


def test_inference_module_direct_contract():
    registry = ModelRegistry()
    registry.load_all()
    bundle = registry.get("with_reviews")
    valid = {**BASE_LISTING, "number_of_reviews": 0, "reviews_per_month": None}
    frame = validate_input(bundle, valid)
    assert list(frame.columns) == bundle["feature_columns"]
    out = predict(bundle, valid)
    assert len(out) == 1
    assert out["predicted_room_type"].iloc[0] in set(bundle["classes"])
