"""CPCe Excel (.xlsx), tidy longitudinal CSV, and export preview routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request
from fastapi.responses import Response

from polyp_vision.api.config import Settings, get_settings
from polyp_vision.api.db import get_db
from polyp_vision.api.exporter import (
    build_export_preview,
    export_cpce_xlsx,
    export_longitudinal_csv,
)

router = APIRouter(prefix="/api/exports", tags=["exports"])


def _get_settings(request: Request) -> Settings:
    return getattr(request.app.state, "settings", None) or get_settings()


@router.get("/preview")
def exports_preview(
    request: Request,
    nursery_id: int | None = Query(default=None),
    accepted_only: bool = Query(default=False),
    exclude_duplicates: bool = Query(default=True),
) -> dict[str, Any]:
    """Return JSON preview of all 3 CPCe workbook sheets for the Export UI."""
    settings = _get_settings(request)
    with get_db(settings.db_path) as conn:
        return build_export_preview(
            conn,
            nursery_id=nursery_id,
            accepted_only=accepted_only,
            exclude_duplicates=exclude_duplicates,
        )


@router.get("/cpce.xlsx")
def exports_cpce_xlsx(
    request: Request,
    nursery_id: int | None = Query(default=None),
    accepted_only: bool = Query(default=False),
    exclude_duplicates: bool = Query(default=True),
) -> Response:
    """Stream downloadable 3-sheet CPCe-compatible `.xlsx` workbook."""
    settings = _get_settings(request)
    with get_db(settings.db_path) as conn:
        xlsx_bytes = export_cpce_xlsx(
            conn,
            nursery_id=nursery_id,
            accepted_only=accepted_only,
            exclude_duplicates=exclude_duplicates,
        )
    return Response(
        content=xlsx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={
            "Content-Disposition": 'attachment; filename="sorce_cpce_growth_matrix.xlsx"',
            "Cache-Control": "no-store",
        },
    )


@router.get("/longitudinal.csv")
def exports_longitudinal_csv(
    request: Request,
    nursery_id: int | None = Query(default=None),
    accepted_only: bool = Query(default=False),
    exclude_duplicates: bool = Query(default=True),
) -> Response:
    """Stream downloadable tidy long-format longitudinal dataset CSV."""
    settings = _get_settings(request)
    with get_db(settings.db_path) as conn:
        csv_text = export_longitudinal_csv(
            conn,
            nursery_id=nursery_id,
            accepted_only=accepted_only,
            exclude_duplicates=exclude_duplicates,
        )
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="sorce_longitudinal_dataset.csv"',
            "Cache-Control": "no-store",
        },
    )
