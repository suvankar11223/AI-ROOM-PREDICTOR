from __future__ import annotations

import hashlib
from pathlib import Path

from app.core.config import EXPECTED_ARTIFACT_SHA256, MODEL_FILES, get_model_files
from app.ml.inference import load_model


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ModelRegistry:
    """Loads trusted, version-pinned model bundles once per API process."""

    def __init__(self) -> None:
        self._models: dict[str, dict] = {}

    def load_all(
        self,
        artifact_dir: Path | None = None,
        verify_checksums: bool = True,
        expected_sha256: dict[str, str] | None = None,
    ) -> None:
        model_files = get_model_files(artifact_dir) if artifact_dir is not None else MODEL_FILES
        checksums = expected_sha256 if expected_sha256 is not None else EXPECTED_ARTIFACT_SHA256
        loaded: dict[str, dict] = {}
        for mode, path in model_files.items():
            if not path.is_file():
                raise FileNotFoundError(f"Required model artifact not found: {path}")
            if verify_checksums:
                expected = checksums.get(mode)
                if not expected:
                    raise ValueError(f"Missing expected SHA-256 checksum for model '{mode}'.")
                actual = compute_sha256(path)
                if actual != expected:
                    raise ValueError(
                        f"Checksum verification failed for model '{mode}' ({path.name}): "
                        f"expected {expected}, got {actual}."
                    )
            loaded[mode] = load_model(path)
        self._models = loaded

    def clear(self) -> None:
        self._models = {}

    def get(self, mode: str) -> dict:
        try:
            return self._models[mode]
        except KeyError as exc:
            raise RuntimeError(f"Model '{mode}' is not loaded.") from exc

    @property
    def ready(self) -> bool:
        return set(self._models) == set(MODEL_FILES)

    def status(self) -> dict[str, dict[str, str]]:
        return {
            mode: {
                "model_version": str(bundle.get("model_version", "unknown")),
                "bundle_format": str(bundle.get("bundle_format", "unknown")),
            }
            for mode, bundle in self._models.items()
        }


model_registry = ModelRegistry()
