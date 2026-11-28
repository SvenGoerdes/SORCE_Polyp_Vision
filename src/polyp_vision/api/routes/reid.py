"""Offline Coral Re-ID auto-matching, review, confirmation, and adapter retraining routes."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from polyp_vision.api import reid_service
from polyp_vision.api.config import Settings, get_settings

router = APIRouter(prefix="/api", tags=["reid"])


def _get_settings(request: Request) -> Settings:
    return getattr(request.app.state, "settings", None) or get_settings()


ReidEngineParam = Literal[
    "winner_lite_89mb",
    "winner_lite_multiscale_90mb",
    "dual_202mb",
    "test_fast",
]


class AutoMatchRequest(BaseModel):
    reid_engine: ReidEngineParam = "winner_lite_89mb"


class MatchCandidateItem(BaseModel):
    slot_id: int
    slot_code: str
    score: float
    reference_measurement_id: int | None = None
    reference_crop_url: str | None = None
    reference_area_cm2: float | None = None


class MatchProposalItem(BaseModel):
    measurement_id: int
    filename: str
    new_area_cm2: float | None = None
    new_image_url: str
    new_crop_url: str
    suggested_slot_id: int | None = None
    suggested_slot_code: str | None = None
    confidence: float
    confidence_tier: str
    is_possible_new: bool
    reference_measurement_id: int | None = None
    reference_date: str | None = None
    reference_area_cm2: float | None = None
    growth_pct: float | None = None
    reference_image_url: str | None = None
    reference_crop_url: str | None = None
    candidates: list[MatchCandidateItem] = Field(default_factory=list)
    confirmed_slot_id: int | None = None
    resolution_action: str | None = None


class MatchSummaryCounts(BaseModel):
    total: int
    high_confidence: int
    needs_check: int
    possible_new: int
    confirmed: int


class SessionMatchesResponse(BaseModel):
    session_id: int
    nursery_id: int
    dive_date: str
    reid_engine: str
    summary: MatchSummaryCounts
    proposals: list[MatchProposalItem]


class ConfirmAssignmentItem(BaseModel):
    measurement_id: int
    action: Literal["match", "new_coral", "replant"]
    slot_id: int | None = None
    new_slot_code: str | None = None
    species: str | None = None


class ConfirmMatchesRequest(BaseModel):
    assignments: list[ConfirmAssignmentItem] = Field(default_factory=list)
    retrain_adapter: bool = True


class ConfirmMatchesResponse(BaseModel):
    confirmed_count: int
    new_slots_created: int
    replants_created: int
    retrained: bool
    retrain_ms: float


class RetrainRequest(BaseModel):
    reid_engine: ReidEngineParam | None = None


class RetrainResponse(BaseModel):
    nursery_id: int
    n_samples: int
    n_classes: int
    retrain_ms: float
    status: str = "ok"


@router.post("/sessions/{session_id}/auto-match", response_model=SessionMatchesResponse)
def run_session_auto_match(
    session_id: int,
    request: Request,
    req: AutoMatchRequest | None = None,
) -> SessionMatchesResponse:
    """Run offline CoralMatcher against nursery gallery and persist Top-3 + Hungarian proposals."""
    settings = _get_settings(request)
    engine = req.reid_engine if req is not None else "winner_lite_89mb"
    try:
        data = reid_service.auto_match_session(session_id, engine=engine, settings=settings)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return SessionMatchesResponse(**data)


@router.get("/sessions/{session_id}/matches", response_model=SessionMatchesResponse)
def get_session_matches(session_id: int, request: Request) -> SessionMatchesResponse:
    """Return persisted match proposals, reference thumbnails, Top-3 candidates, and summary counts."""
    settings = _get_settings(request)
    try:
        data = reid_service.get_session_matches(session_id, settings=settings)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return SessionMatchesResponse(**data)


@router.post("/sessions/{session_id}/matches/confirm", response_model=ConfirmMatchesResponse)
def confirm_session_matches(
    session_id: int,
    req: ConfirmMatchesRequest,
    request: Request,
) -> ConfirmMatchesResponse:
    """Bulk confirm match assignments (including 1:1 swaps, new corals, replants) and refresh adapter."""
    settings = _get_settings(request)
    try:
        data = reid_service.confirm_session_matches(
            session_id=session_id,
            assignments=[a.model_dump() for a in req.assignments],
            retrain_adapter=req.retrain_adapter,
            settings=settings,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ConfirmMatchesResponse(**data)


@router.post("/nurseries/{nursery_id}/reid/retrain", response_model=RetrainResponse)
def retrain_nursery_reid(
    nursery_id: int,
    request: Request,
    req: RetrainRequest | None = None,
) -> RetrainResponse:
    """Explicitly retrain a nursery's `<1 MB` offline CosineMetricHead."""
    settings = _get_settings(request)
    engine = req.reid_engine if req is not None else None
    try:
        data = reid_service.retrain_nursery_adapter(nursery_id, engine=engine, settings=settings)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return RetrainResponse(
        nursery_id=int(data["nursery_id"]),
        n_samples=int(data["n_samples"]),
        n_classes=int(data["n_classes"]),
        retrain_ms=float(data["retrain_ms"]),
        status=str(data.get("status", "ok")),
    )
