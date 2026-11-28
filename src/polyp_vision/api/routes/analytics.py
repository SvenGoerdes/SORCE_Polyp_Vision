"""Longitudinal analytics (chDB / SQLite fallback) and offline SLM dive-brief routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, Query, Request
from pydantic import BaseModel

from polyp_vision.api.analytics import get_analytics_overview
from polyp_vision.api.config import Settings, get_settings
from polyp_vision.api.db import get_db
from polyp_vision.api.slm import get_slm_adapter

router = APIRouter(prefix="/api/analytics", tags=["analytics"])


def _get_settings(request: Request) -> Settings:
    return getattr(request.app.state, "settings", None) or get_settings()


class DiveBriefRequest(BaseModel):
    nursery_id: int | None = None
    structure_id: int | None = None
    species: str | None = None
    include_duplicates: bool = False


@router.get("/overview")
def analytics_overview(
    request: Request,
    nursery_id: int | None = Query(default=None),
    structure_id: int | None = Query(default=None),
    species: str | None = Query(default=None),
    include_duplicates: bool = Query(default=False),
) -> dict[str, Any]:
    """Refresh local Parquet snapshot and return chDB longitudinal analytics overview."""
    settings = _get_settings(request)
    with get_db(settings.db_path) as conn:
        return get_analytics_overview(
            conn,
            nursery_id=nursery_id,
            structure_id=structure_id,
            species=species,
            include_duplicates=include_duplicates,
            settings=settings,
        )


@router.post("/brief")
def analytics_dive_brief(
    request: Request,
    payload: DiveBriefRequest | None = Body(default=None),
) -> dict[str, Any]:
    """Generate a 100% offline dive-team brief from the current chDB analytics overview."""
    settings = _get_settings(request)
    req = payload or DiveBriefRequest()

    nursery_name = "All Nurseries"
    with get_db(settings.db_path) as conn:
        if req.nursery_id is not None:
            row = conn.execute("SELECT name FROM nurseries WHERE id = ?", (req.nursery_id,)).fetchone()
            if row is not None:
                nursery_name = str(row["name"])
        else:
            rows = conn.execute("SELECT name FROM nurseries ORDER BY id ASC LIMIT 2").fetchall()
            if len(rows) == 1:
                nursery_name = str(rows[0]["name"])

        overview = get_analytics_overview(
            conn,
            nursery_id=req.nursery_id,
            structure_id=req.structure_id,
            species=req.species,
            include_duplicates=req.include_duplicates,
            settings=settings,
        )

    overview_with_name = dict(overview)
    overview_with_name["nursery_name"] = nursery_name
    adapter = get_slm_adapter(settings)
    return adapter.generate_dive_brief(overview_with_name)
