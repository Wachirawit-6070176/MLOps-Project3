"""Best-effort MLflow helpers for local and serverless environments."""

from __future__ import annotations

import logging
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

import mlflow

from backend.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

_EXPERIMENT_NAME = "Financial_Data_Agent"
_configured = False
_enabled = False
_last_error: Optional[str] = None


def _default_tracking_uri() -> str:
    tracking_dir = Path(tempfile.gettempdir()) / "mlflow"
    tracking_dir.mkdir(parents=True, exist_ok=True)
    return tracking_dir.resolve().as_uri()


def _normalize_tracking_uri(uri: str) -> str:
    value = uri.strip()
    if value.startswith("sqlite:///tmp/"):
        return value.replace("sqlite:///tmp/", "sqlite:////tmp/", 1)
    return value


def configure_mlflow() -> bool:
    """Configure MLflow once and degrade to disabled mode on failure."""
    global _configured, _enabled, _last_error

    if _configured:
        return _enabled

    candidate_uris = []
    is_vercel = bool(os.getenv("VERCEL"))
    if settings.MLFLOW_TRACKING_URI.strip() and not is_vercel:
        candidate_uris.append(_normalize_tracking_uri(settings.MLFLOW_TRACKING_URI))
    candidate_uris.append(_default_tracking_uri())

    seen_uris = set()
    for uri in candidate_uris:
        if uri in seen_uris:
            continue
        seen_uris.add(uri)
        try:
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(_EXPERIMENT_NAME)
            _enabled = True
            _last_error = None
            break
        except Exception as exc:
            _last_error = str(exc)

    if not _enabled:
        logger.warning("MLflow disabled for this process: %s", _last_error)

    _configured = True
    return _enabled


@contextmanager
def start_run(**kwargs: Any) -> Iterator[Any]:
    """Start an MLflow run only when tracking is available."""
    if not configure_mlflow():
        yield None
        return

    try:
        with mlflow.start_run(**kwargs) as run:
            yield run
    except Exception as exc:
        logger.warning("MLflow run skipped after start failure: %s", exc)
        yield None


def log_param(key: str, value: Any) -> None:
    if not configure_mlflow():
        return
    try:
        mlflow.log_param(key, value)
    except Exception as exc:
        logger.warning("MLflow log_param skipped: %s", exc)


def log_metric(key: str, value: float) -> None:
    if not configure_mlflow():
        return
    try:
        mlflow.log_metric(key, value)
    except Exception as exc:
        logger.warning("MLflow log_metric skipped: %s", exc)


def log_text(text: str, artifact_file: str) -> None:
    if not configure_mlflow():
        return
    try:
        mlflow.log_text(text, artifact_file)
    except Exception as exc:
        logger.warning("MLflow log_text skipped: %s", exc)


def get_mlflow_status() -> dict[str, Optional[str] | bool]:
    return {
        "configured": _configured,
        "enabled": _enabled,
        "error": _last_error,
    }
