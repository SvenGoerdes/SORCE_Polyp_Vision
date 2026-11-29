"""Health & local model status routes."""

from __future__ import annotations

from fastapi import APIRouter, Request

from polyp_vision.api.config import Settings, get_settings
from polyp_vision.api.models import ModelRegistry, get_model_registry
from polyp_vision.api.schemas import HealthResponse, ModelsStatusResponse

router = APIRouter(prefix="/api", tags=["health"])


def _get_settings(request: Request) -> Settings:
    return getattr(request.app.state, "settings", None) or get_settings()


def _get_registry(request: Request) -> ModelRegistry:
    return getattr(request.app.state, "model_registry", None) or get_model_registry(_get_settings(request))


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    """Return offline readiness, optional cloud/SLM/chDB status, and runtime data dir."""
    settings = _get_settings(request)
    registry = _get_registry(request)
    slm_online = registry.check_slm_online()

    return HealthResponse(
        status="ok",
        offline_ready=True,
        gemini_configured=bool(settings.effective_gemini_key),
        gradium_configured=bool(settings.gradium_api_key),
        chdb_available=registry.check_chdb_available(),
        slm_engine=f"ollama:{settings.slm_model}",
        slm_online=slm_online,
        data_dir=str(settings.resolved_data_dir),
        version=settings.version,
    )


@router.get("/models/status", response_model=ModelsStatusResponse)
def models_status(request: Request) -> ModelsStatusResponse:
    """Return local model weight readiness for all 8 engines."""
    registry = _get_registry(request)
    status = registry.get_status(check_slm=True)
    return ModelsStatusResponse(**status)
