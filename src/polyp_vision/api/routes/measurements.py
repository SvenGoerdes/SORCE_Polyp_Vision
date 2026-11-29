"""Interactive review, SAM 2.1 point refinement, 2-pt ruler calibration, SLM triage, and opt-in Gemini routes."""

from __future__ import annotations

import importlib
import inspect
import json
import logging
import math
import sqlite3
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from polyp_vision.api.config import Settings, get_settings
from polyp_vision.api.db import get_db, utc_now_iso
from polyp_vision.api.mask_io import (
    UI_NAVY_RGB,
    encode_preview_jpeg,
    load_binary_mask,
    mask_to_polygons,
    save_binary_mask,
    save_masked_crop,
    save_ui_masked_crop,
    save_ui_masked_crop_rgba,
)
from polyp_vision.api.models import ModelRegistry, get_model_registry
from polyp_vision.api.schemas import (
    HEALTH_CONDITIONS,
    HealthCondition,
    MeasurementDetail,
    MeasurementSummary,
    PolygonsData,
    PreviousMeasurementSummary,
    ReviewStatus,
)
from polyp_vision.dataset import _parse_coral_id, load_image_bgr

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["measurements"])

_ALLOWED_CONDITIONS: frozenset[str] = frozenset(HEALTH_CONDITIONS)


def _get_settings(request: Request) -> Settings:
    return getattr(request.app.state, "settings", None) or get_settings()


def _get_registry(request: Request) -> ModelRegistry:
    return getattr(request.app.state, "model_registry", None) or get_model_registry(
        _get_settings(request)
    )


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------


class RefinePoint(BaseModel):
    x: float
    y: float
    label: Literal[0, 1]


class RefineMaskRequest(BaseModel):
    points: list[RefinePoint] = Field(default_factory=list)
    reset_to_auto: bool = False


class CalibrateRulerRequest(BaseModel):
    mode: Literal["manual_two_point", "auto"]
    p1: tuple[float, float] | None = None
    p2: tuple[float, float] | None = None
    known_cm: float | None = None
    ruler_hint: str | None = None


class ReviewUpdateRequest(BaseModel):
    review_status: ReviewStatus | None = None
    conditions: list[HealthCondition] | None = None
    notes: str | None = None
    slot_id: int | None = None


class TriageRequest(BaseModel):
    field_note: str | None = None


class TriageResponse(BaseModel):
    engine: str
    decision: str
    priority: str
    conditions: list[str] = Field(default_factory=list)
    reason: str
    latency_ms: float


class GeminiAssistResponse(BaseModel):
    model_name: str
    payload_kb: float
    latency_ms: float
    ruler_type: str
    ruler_px_per_cm: float | None = None
    conditions: list[str] = Field(default_factory=list)
    needs_manual_review: bool
    confidence: float
    notes: str


# ---------------------------------------------------------------------------
# Row Hydration Helpers
# ---------------------------------------------------------------------------


def _parse_json_safe(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


def _fetch_measurement_row(conn: sqlite3.Connection, measurement_id: int) -> sqlite3.Row | None:
    return conn.execute(
        """
        SELECT
            m.*,
            s.dive_date,
            cs.slot_code,
            cs.replant_cycle,
            st.name AS structure_name
        FROM measurements m
        JOIN monitoring_sessions s ON s.id = m.session_id
        LEFT JOIN coral_slots cs ON cs.id = m.slot_id
        LEFT JOIN structures st ON st.id = cs.structure_id
        WHERE m.id = ?
        """,
        (measurement_id,),
    ).fetchone()


def _find_previous_measurement(
    conn: sqlite3.Connection,
    row: sqlite3.Row,
) -> PreviousMeasurementSummary | None:
    """Return latest prior-dive measurement for the same coral slot (for split comparison)."""
    if row["slot_id"] is None:
        return None
    prev = conn.execute(
        """
        SELECT m.id, s.dive_date, m.area_cm2, m.conditions_json
        FROM measurements m
        JOIN monitoring_sessions s ON s.id = m.session_id
        WHERE m.slot_id = ?
          AND m.id != ?
          AND s.dive_date < ?
        ORDER BY m.is_duplicate ASC, s.dive_date DESC, m.id DESC
        LIMIT 1
        """,
        (int(row["slot_id"]), int(row["id"]), str(row["dive_date"])),
    ).fetchone()
    if prev is None:
        return None

    prev_id = int(prev["id"])
    prev_area = float(prev["area_cm2"]) if prev["area_cm2"] is not None else None
    curr_area = float(row["area_cm2"]) if row["area_cm2"] is not None else None
    growth_pct: float | None = None
    if curr_area is not None and prev_area is not None and prev_area > 0:
        growth_pct = round(((curr_area - prev_area) / prev_area) * 100.0, 2)

    return PreviousMeasurementSummary(
        id=prev_id,
        dive_date=str(prev["dive_date"]),
        area_cm2=round(prev_area, 4) if prev_area is not None else None,
        growth_pct=growth_pct,
        conditions=list(_parse_json_safe(prev["conditions_json"], [])),
        image_url=f"/api/measurements/{prev_id}/image?max_side=1440",
        crop_url=f"/api/measurements/{prev_id}/crop.jpg",
    )


def _row_to_summary(row: sqlite3.Row) -> MeasurementSummary:
    mid = int(row["id"])
    return MeasurementSummary(
        id=mid,
        session_id=int(row["session_id"]),
        dive_date=str(row["dive_date"]),
        slot_id=int(row["slot_id"]) if row["slot_id"] is not None else None,
        slot_code=str(row["slot_code"]) if row["slot_code"] is not None else None,
        replant_cycle=int(row["replant_cycle"]) if row["replant_cycle"] is not None else None,
        filename=str(row["filename"]),
        area_cm2=round(float(row["area_cm2"]), 4) if row["area_cm2"] is not None else None,
        area_px=int(row["area_px"]),
        px_per_cm=round(float(row["px_per_cm"]), 4) if row["px_per_cm"] is not None else None,
        ruler_type=str(row["ruler_type"]),
        ruler_confidence=round(float(row["ruler_confidence"]), 4),
        is_ruler_manual=bool(row["is_ruler_manual"]),
        is_mask_edited=bool(row["is_mask_edited"]),
        is_duplicate=bool(row["is_duplicate"]),
        review_status=row["review_status"],
        conditions=list(_parse_json_safe(row["conditions_json"], [])),
        thumbnail_url=f"/api/measurements/{mid}/image?max_side=640",
        crop_url=f"/api/measurements/{mid}/crop.jpg",
    )


def _row_to_detail(conn: sqlite3.Connection, row: sqlite3.Row) -> MeasurementDetail:
    summary = _row_to_summary(row)
    raw_polys = _parse_json_safe(row["polygons_json"], {"outer": [], "holes": []})
    polys = PolygonsData(
        outer=list(raw_polys.get("outer", [])),
        holes=list(raw_polys.get("holes", [])),
    )
    gemini_result = _parse_json_safe(row["gemini_json"], None)
    triage_result = _parse_json_safe(row["triage_json"], None)
    prev_meas = _find_previous_measurement(conn, row)

    return MeasurementDetail(
        **summary.model_dump(),
        img_width=int(row["img_width"]),
        img_height=int(row["img_height"]),
        seg_model=str(row["seg_model"]),
        polygons=polys,
        notes=str(row["notes"] or ""),
        gemini_result=gemini_result,
        triage_result=triage_result,
        previous_measurement=prev_meas,
    )


# ---------------------------------------------------------------------------
# Offline SLM Triage Adapter Hook (+ clean inline fallback if slm.py absent)
# ---------------------------------------------------------------------------


def _inline_deterministic_triage(ctx: dict[str, Any]) -> dict[str, Any]:
    """Deterministic scientific fallback when `polyp_vision.api.slm` is not yet present."""
    t0 = time.perf_counter()
    growth_pct = ctx.get("growth_pct")
    med_growth = ctx.get("nursery_median_growth_pct")
    ruler_conf = float(ctx.get("ruler_confidence") or 0.0)
    ruler_type = str(ctx.get("ruler_type") or "failed")
    reid_conf = float(ctx.get("reid_confidence") if ctx.get("reid_confidence") is not None else 1.0)
    is_possible_new = bool(ctx.get("is_possible_new", False))
    is_duplicate = bool(ctx.get("is_duplicate", False))
    note = str(ctx.get("field_note") or "").lower()

    conditions: list[str] = []
    if "bleach" in note:
        conditions.append("partially_bleached" if "partial" in note or "tip" in note else "bleached")
    if "disease" in note or "band" in note or "lesion" in note:
        conditions.append("diseased")
    if "dead" in note or "skeleton" in note:
        conditions.append("dead")
    if "missing" in note or "gone" in note or "dislodg" in note:
        conditions.append("missing_or_dislodged")
    if "break" in note or "broken" in note or "damage" in note or "snapped" in note:
        conditions.append("damaged")

    decision = "accept"
    priority = "low"
    reason = "Measurement, scale calibration, and growth trajectory are within normal nursery bounds."

    if is_duplicate:
        decision = "flag_recheck"
        priority = "medium"
        conditions = conditions or ["uncertain"]
        reason = "MD5-identical duplicate photo detected; exclude from growth analytics."
    elif ruler_type == "failed" or ruler_conf < 0.5:
        decision = "recalibrate_ruler"
        priority = "high"
        conditions = conditions or ["uncertain"]
        reason = f"Ruler calibration confidence is low ({ruler_conf:.2f}); verify scale bar with 2-point tool."
    elif (
        growth_pct is not None
        and med_growth is not None
        and growth_pct <= -20.0
        and med_growth <= -15.0
        and abs(growth_pct - med_growth) <= 20.0
    ):
        decision = "recalibrate_ruler"
        priority = "high"
        conditions = conditions or ["uncertain"]
        reason = (
            f"Area dropped {growth_pct:.1f}% alongside session median {med_growth:.1f}% "
            "— systematic calibration offset likely rather than isolated mortality."
        )
    elif growth_pct is not None and growth_pct <= -25.0 and (med_growth is None or med_growth > -5.0):
        decision = "urgent_dive_inspect"
        priority = "critical"
        if not conditions:
            conditions = ["partial_mortality", "damaged"]
        reason = (
            f"Isolated {growth_pct:.1f}% area loss while nursery median is "
            f"{f'{med_growth:+.1f}%' if med_growth is not None else 'stable'} — inspect fragment on next dive."
        )
    elif "dead" in conditions or "missing_or_dislodged" in conditions:
        decision = "replant_candidate"
        priority = "high"
        reason = "Fragment recorded as dead or missing — schedule slot for replanting."
    elif is_possible_new or reid_conf < 0.65:
        decision = "flag_recheck"
        priority = "medium"
        conditions = conditions or ["uncertain"]
        reason = f"Low Re-ID match confidence ({reid_conf:.2f}) or possible new fragment — confirm coral ID."
    elif conditions:
        decision = "urgent_dive_inspect" if ("diseased" in conditions or "bleached" in conditions) else "flag_recheck"
        priority = "high" if ("diseased" in conditions or "bleached" in conditions) else "medium"
        reason = f"Field note indicates stress condition ({', '.join(conditions)}); monitor closely."
    else:
        conditions = ["alive_healthy"]

    return {
        "engine": "deterministic_offline_fallback",
        "decision": decision,
        "priority": priority,
        "conditions": [c for c in conditions if c in _ALLOWED_CONDITIONS],
        "reason": reason,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _call_slm_triage(ctx: dict[str, Any], settings: Settings) -> dict[str, Any]:
    try:
        slm_mod = importlib.import_module("polyp_vision.api.slm")
        get_adapter = getattr(slm_mod, "get_slm_adapter", None)
        if get_adapter is not None:
            sig = inspect.signature(get_adapter)
            adapter = get_adapter(settings) if len(sig.parameters) >= 1 else get_adapter()
            return dict(adapter.triage_measurement(ctx))
    except ModuleNotFoundError as exc:
        if exc.name not in ("polyp_vision.api.slm", "slm"):
            raise
    except Exception as exc:
        logger.warning("SLM adapter triage failed; falling back cleanly: %s", exc)
    return _inline_deterministic_triage(ctx)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("/measurements", response_model=list[MeasurementSummary])
def list_measurements(
    request: Request,
    nursery_id: int | None = Query(default=None),
    session_id: int | None = Query(default=None),
    slot_id: int | None = Query(default=None),
    structure: str | None = Query(default=None),
    review_status: str | None = Query(default=None),
    condition: str | None = Query(default=None),
    include_duplicates: bool = Query(default=True),
) -> list[MeasurementSummary]:
    """List measurements with optional nursery/session/slot/status/condition/duplicate filters."""
    settings = _get_settings(request)
    clauses: list[str] = []
    params: list[Any] = []

    if nursery_id is not None:
        clauses.append("m.nursery_id = ?")
        params.append(nursery_id)
    if session_id is not None:
        clauses.append("m.session_id = ?")
        params.append(session_id)
    if slot_id is not None:
        clauses.append("m.slot_id = ?")
        params.append(slot_id)
    if structure is not None and structure.strip():
        clauses.append("LOWER(COALESCE(st.name, '')) = LOWER(?)")
        params.append(structure.strip())
    if review_status is not None and review_status.strip():
        clauses.append("m.review_status = ?")
        params.append(review_status.strip())
    if not include_duplicates:
        clauses.append("m.is_duplicate = 0")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT
            m.*,
            s.dive_date,
            cs.slot_code,
            cs.replant_cycle,
            st.name AS structure_name
        FROM measurements m
        JOIN monitoring_sessions s ON s.id = m.session_id
        LEFT JOIN coral_slots cs ON cs.id = m.slot_id
        LEFT JOIN structures st ON st.id = cs.structure_id
        {where_sql}
        ORDER BY s.dive_date DESC, COALESCE(cs.slot_code, m.filename) ASC, m.id ASC
    """

    with get_db(settings.db_path) as conn:
        rows = conn.execute(sql, params).fetchall()

    results = [_row_to_summary(r) for r in rows]
    if condition is not None and condition.strip():
        cond_target = condition.strip()
        results = [item for item in results if cond_target in item.conditions]
    return results


@router.get("/measurements/{measurement_id}", response_model=MeasurementDetail)
def get_measurement_detail(measurement_id: int, request: Request) -> MeasurementDetail:
    """Return full measurement detail including outer+hole polygons, triage, Gemini, and previous dive."""
    settings = _get_settings(request)
    with get_db(settings.db_path) as conn:
        row = _fetch_measurement_row(conn, measurement_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"Measurement {measurement_id} not found.")
        return _row_to_detail(conn, row)


@router.get("/measurements/{measurement_id}/previous", response_model=PreviousMeasurementSummary | None)
def get_previous_measurement(
    measurement_id: int,
    request: Request,
) -> PreviousMeasurementSummary | None:
    """Return explicit previous-dive measurement for the same coral slot (or null if baseline)."""
    settings = _get_settings(request)
    with get_db(settings.db_path) as conn:
        row = _fetch_measurement_row(conn, measurement_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"Measurement {measurement_id} not found.")
        return _find_previous_measurement(conn, row)


@router.get("/measurements/{measurement_id}/image")
def get_measurement_image(
    measurement_id: int,
    request: Request,
    max_side: int = Query(default=1440, ge=64, le=4096),
) -> Response:
    """Return EXIF-stripped JPEG matching native mask coordinates 1:1."""
    settings = _get_settings(request)
    with get_db(settings.db_path) as conn:
        row = conn.execute(
            "SELECT source_path FROM measurements WHERE id = ?",
            (measurement_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Measurement {measurement_id} not found.")
    source_path = Path(row["source_path"])
    if not source_path.is_file():
        raise HTTPException(status_code=404, detail="Source photo file not found on disk.")

    jpeg_bytes, _, _ = encode_preview_jpeg(source_path, max_side=max_side)
    return Response(
        content=jpeg_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=300"},
    )


@router.get("/measurements/{measurement_id}/mask.png")
def get_measurement_mask(measurement_id: int, request: Request) -> FileResponse:
    """Serve persisted binary mask PNG in native image coordinates."""
    settings = _get_settings(request)
    with get_db(settings.db_path) as conn:
        row = conn.execute(
            "SELECT mask_path FROM measurements WHERE id = ?",
            (measurement_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Measurement {measurement_id} not found.")
    mask_path = Path(row["mask_path"]) if row["mask_path"] else None
    if mask_path is None or not mask_path.is_file():
        raise HTTPException(status_code=404, detail="Mask PNG not found for measurement.")
    return FileResponse(
        mask_path,
        media_type="image/png",
        headers={"Cache-Control": "no-cache"},
    )


def _serve_measurement_crop(
    measurement_id: int,
    request: Request,
    bg: Literal["transparent", "navy", "gray"],
) -> FileResponse:
    """Shared implementation for `/crop.png` (transparent RGBA default) and `/crop.jpg` (navy default)."""
    settings = _get_settings(request)
    with get_db(settings.db_path) as conn:
        row = conn.execute(
            "SELECT crop_path, source_path, mask_path FROM measurements WHERE id = ?",
            (measurement_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Measurement {measurement_id} not found.")

    source_path = Path(row["source_path"]) if row["source_path"] else None
    mask_path = Path(row["mask_path"]) if row["mask_path"] else None
    crop_path = Path(row["crop_path"]) if row["crop_path"] else None

    if bg == "transparent" and source_path and source_path.is_file() and mask_path and mask_path.is_file():
        settings.ensure_dirs()
        rgba_crop_path = settings.crops_dir / f"{measurement_id}_crop_rgba.png"
        need_build = not rgba_crop_path.is_file()
        if not need_build:
            try:
                need_build = mask_path.stat().st_mtime_ns >= rgba_crop_path.stat().st_mtime_ns
            except OSError:
                need_build = True
        if need_build:
            bgr = load_image_bgr(source_path)
            mask = load_binary_mask(mask_path)
            save_ui_masked_crop_rgba(bgr, mask, rgba_crop_path, size=384, pad_frac=0.08)
        return FileResponse(
            rgba_crop_path,
            media_type="image/png",
            headers={"Cache-Control": "no-cache"},
        )

    if bg == "navy" and source_path and source_path.is_file() and mask_path and mask_path.is_file():
        settings.ensure_dirs()
        navy_crop_path = settings.crops_dir / f"{measurement_id}_crop_navy.jpg"
        need_build = not navy_crop_path.is_file()
        if not need_build:
            try:
                need_build = mask_path.stat().st_mtime_ns >= navy_crop_path.stat().st_mtime_ns
            except OSError:
                need_build = True
        if need_build:
            bgr = load_image_bgr(source_path)
            mask = load_binary_mask(mask_path)
            save_ui_masked_crop(
                bgr,
                mask,
                navy_crop_path,
                size=384,
                bg_rgb=UI_NAVY_RGB,
            )
        return FileResponse(
            navy_crop_path,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-cache"},
        )

    if crop_path is not None and crop_path.is_file():
        return FileResponse(
            crop_path,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-cache"},
        )

    # Regenerate neutral-gray crop on the fly if missing on disk
    if source_path and source_path.is_file() and mask_path and mask_path.is_file():
        settings.ensure_dirs()
        bgr = load_image_bgr(source_path)
        mask = load_binary_mask(mask_path)
        out_crop = save_masked_crop(bgr, mask, settings.crops_dir / f"{measurement_id}_crop.jpg", size=384)
        with get_db(settings.db_path) as conn:
            conn.execute(
                "UPDATE measurements SET crop_path = ?, updated_at = ? WHERE id = ?",
                (str(out_crop), utc_now_iso(), measurement_id),
            )
        return FileResponse(
            out_crop,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-cache"},
        )

    raise HTTPException(status_code=404, detail="Crop image not found for measurement.")


@router.get("/measurements/{measurement_id}/crop.png")
def get_measurement_crop_png(
    measurement_id: int,
    request: Request,
    bg: Literal["transparent", "navy", "gray"] = Query(default="transparent"),
) -> FileResponse:
    """Serve transparent RGBA PNG coral cutout by default (zero box seams over radial UI wells)."""
    return _serve_measurement_crop(measurement_id, request, bg=bg)


@router.get("/measurements/{measurement_id}/crop.jpg")
def get_measurement_crop(
    measurement_id: int,
    request: Request,
    bg: Literal["navy", "gray", "transparent"] = Query(default="navy"),
) -> FileResponse:
    """Serve masked coral crop thumbnail composited on Deep Ocean Navy (#050C16) by default.

    Internal Re-ID crops remain untouched on neutral gray (128, 128, 128); pass ``?bg=gray`` to
    retrieve the neutral-gray Re-ID crop, or ``?bg=transparent`` for the transparent RGBA PNG.
    """
    return _serve_measurement_crop(measurement_id, request, bg=bg)


@router.post("/measurements/{measurement_id}/refine-mask", response_model=MeasurementDetail)
def refine_measurement_mask(
    measurement_id: int,
    req: RefineMaskRequest,
    request: Request,
) -> MeasurementDetail:
    """Refine coral mask with local SAM 2.1 Tiny positive/negative clicks or reset to auto mask."""
    settings = _get_settings(request)
    registry = _get_registry(request)
    settings.ensure_dirs()

    with get_db(settings.db_path) as conn:
        row = _fetch_measurement_row(conn, measurement_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"Measurement {measurement_id} not found.")

    source_path = Path(row["source_path"])
    if not source_path.is_file():
        raise HTTPException(status_code=404, detail="Source photo file not found on disk.")
    bgr = load_image_bgr(source_path)

    if req.reset_to_auto:
        auto_path = Path(row["auto_mask_path"]) if row["auto_mask_path"] else None
        if auto_path is None or not auto_path.is_file():
            raise HTTPException(status_code=404, detail="Original automatic mask not found.")
        new_mask = load_binary_mask(auto_path)
        is_edited = 0
    else:
        if not req.points:
            raise HTTPException(
                status_code=400,
                detail="Provide at least one prompt point or set reset_to_auto=true.",
            )
        ruler_mask: np.ndarray | None = None
        if row["ruler_mask_path"] and Path(row["ruler_mask_path"]).is_file():
            ruler_mask = load_binary_mask(row["ruler_mask_path"])

        try:
            sam2 = registry.get_sam2()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        res = sam2.segment_from_points(
            bgr=bgr,
            points=[(p.x, p.y) for p in req.points],
            labels=[p.label for p in req.points],
            exclude_mask=ruler_mask,
        )
        new_mask = res.mask
        is_edited = 1

    mask_out = Path(row["mask_path"]) if row["mask_path"] else (settings.masks_dir / f"{measurement_id}_mask.png")
    crop_out = Path(row["crop_path"]) if row["crop_path"] else (settings.crops_dir / f"{measurement_id}_crop.jpg")
    save_binary_mask(new_mask, mask_out)
    save_masked_crop(bgr, new_mask, crop_out, size=384)
    polygons = mask_to_polygons(new_mask)

    area_px = int(new_mask.sum())
    px_per_cm = float(row["px_per_cm"]) if (row["px_per_cm"] is not None and float(row["px_per_cm"]) > 0) else None
    area_cm2 = round(area_px / (px_per_cm**2), 4) if px_per_cm is not None else None

    with get_db(settings.db_path) as conn:
        conn.execute(
            """
            UPDATE measurements
            SET mask_path = ?, crop_path = ?, polygons_json = ?,
                area_px = ?, area_cm2 = ?, is_mask_edited = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                str(mask_out),
                str(crop_out),
                json.dumps(polygons),
                area_px,
                area_cm2,
                is_edited,
                utc_now_iso(),
                measurement_id,
            ),
        )
        updated = _fetch_measurement_row(conn, measurement_id)
        assert updated is not None
        return _row_to_detail(conn, updated)


@router.post("/measurements/{measurement_id}/calibrate-ruler", response_model=MeasurementDetail)
def calibrate_measurement_ruler(
    measurement_id: int,
    req: CalibrateRulerRequest,
    request: Request,
) -> MeasurementDetail:
    """Recalibrate ruler via manual 2-point scale or auto detector and instantly recompute area_cm2."""
    settings = _get_settings(request)
    registry = _get_registry(request)

    with get_db(settings.db_path) as conn:
        row = _fetch_measurement_row(conn, measurement_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"Measurement {measurement_id} not found.")

    area_px = int(row["area_px"])
    ruler_mask_path_str: str | None = row["ruler_mask_path"]

    if req.mode == "manual_two_point":
        if req.p1 is None or req.p2 is None or req.known_cm is None or req.known_cm <= 0:
            raise HTTPException(
                status_code=400,
                detail="manual_two_point mode requires p1, p2, and known_cm > 0.",
            )
        dist_px = float(math.hypot(req.p2[0] - req.p1[0], req.p2[1] - req.p1[1]))
        if dist_px <= 1.0:
            raise HTTPException(
                status_code=400,
                detail="Calibration points p1 and p2 must be distinct (>1 px apart).",
            )
        px_per_cm: float | None = dist_px / float(req.known_cm)
        ruler_type = "manual_two_point"
        ruler_conf = 1.0
        is_manual = 1
    else:
        source_path = Path(row["source_path"])
        if not source_path.is_file():
            raise HTTPException(status_code=404, detail="Source photo file not found on disk.")
        bgr = load_image_bgr(source_path)
        cal = registry.calibrate_ruler(bgr, hint_ruler_type=req.ruler_hint)
        if cal.px_per_cm is not None and cal.px_per_cm > 0:
            px_per_cm = float(cal.px_per_cm)
            ruler_type = str(cal.ruler_type)
            ruler_conf = float(cal.confidence)
            if cal.ruler_mask is not None and np.any(cal.ruler_mask):
                settings.ensure_dirs()
                rm_path = save_binary_mask(
                    cal.ruler_mask, settings.masks_dir / f"{measurement_id}_ruler_mask.png"
                )
                ruler_mask_path_str = str(rm_path)
        else:
            px_per_cm = None
            ruler_type = "failed"
            ruler_conf = 0.0
        is_manual = 0

    area_cm2 = round(area_px / (px_per_cm**2), 4) if (px_per_cm is not None and px_per_cm > 0) else None

    with get_db(settings.db_path) as conn:
        conn.execute(
            """
            UPDATE measurements
            SET ruler_type = ?, px_per_cm = ?, ruler_confidence = ?,
                is_ruler_manual = ?, area_cm2 = ?, ruler_mask_path = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                ruler_type,
                px_per_cm,
                ruler_conf,
                is_manual,
                area_cm2,
                ruler_mask_path_str,
                utc_now_iso(),
                measurement_id,
            ),
        )
        updated = _fetch_measurement_row(conn, measurement_id)
        assert updated is not None
        return _row_to_detail(conn, updated)


@router.patch("/measurements/{measurement_id}/review", response_model=MeasurementDetail)
def update_measurement_review(
    measurement_id: int,
    req: ReviewUpdateRequest,
    request: Request,
) -> MeasurementDetail:
    """Persist review status, Kara's 9 multi-label health conditions, notes, and optional slot reassignment."""
    settings = _get_settings(request)
    with get_db(settings.db_path) as conn:
        existing = _fetch_measurement_row(conn, measurement_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Measurement {measurement_id} not found.")

        updates: list[str] = ["updated_at = ?"]
        params: list[Any] = [utc_now_iso()]

        if req.review_status is not None:
            updates.append("review_status = ?")
            params.append(req.review_status)
        if req.conditions is not None:
            # Deduplicate preserving order
            deduped = list(dict.fromkeys(req.conditions))
            updates.append("conditions_json = ?")
            params.append(json.dumps(deduped))
        if req.notes is not None:
            updates.append("notes = ?")
            params.append(req.notes)
        if req.slot_id is not None:
            slot_row = conn.execute(
                "SELECT id FROM coral_slots WHERE id = ? AND nursery_id = ?",
                (req.slot_id, int(existing["nursery_id"])),
            ).fetchone()
            if slot_row is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Slot {req.slot_id} not found in nursery {existing['nursery_id']}.",
                )
            updates.append("slot_id = ?")
            params.append(req.slot_id)

        params.append(measurement_id)
        conn.execute(f"UPDATE measurements SET {', '.join(updates)} WHERE id = ?", params)
        updated = _fetch_measurement_row(conn, measurement_id)
        assert updated is not None
        return _row_to_detail(conn, updated)


@router.post("/measurements/{measurement_id}/triage", response_model=TriageResponse)
def triage_measurement(
    measurement_id: int,
    request: Request,
    req: TriageRequest | None = None,
) -> TriageResponse:
    """Run offline Distil Labs Qwen3-4B decision SLM (or deterministic fallback) on numeric measurements."""
    settings = _get_settings(request)
    with get_db(settings.db_path) as conn:
        row = _fetch_measurement_row(conn, measurement_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"Measurement {measurement_id} not found.")

        prev = _find_previous_measurement(conn, row)
        curr_area = float(row["area_cm2"]) if row["area_cm2"] is not None else None
        prev_area = prev.area_cm2 if prev is not None else None
        growth_pct = prev.growth_pct if prev is not None else None

        # Compute session-wide nursery median growth % so SLM distinguishes calibration dips from isolated loss
        peer_rows = conn.execute(
            """
            SELECT m.id, m.slot_id, m.area_cm2, s.dive_date
            FROM measurements m
            JOIN monitoring_sessions s ON s.id = m.session_id
            WHERE m.session_id = ? AND m.is_duplicate = 0 AND m.slot_id IS NOT NULL AND m.area_cm2 > 0
            """,
            (int(row["session_id"]),),
        ).fetchall()
        peer_growths: list[float] = []
        for pr in peer_rows:
            p_prev = conn.execute(
                """
                SELECT m.area_cm2
                FROM measurements m
                JOIN monitoring_sessions s ON s.id = m.session_id
                WHERE m.slot_id = ? AND m.id != ? AND s.dive_date < ? AND m.area_cm2 > 0
                ORDER BY m.is_duplicate ASC, s.dive_date DESC, m.id DESC
                LIMIT 1
                """,
                (int(pr["slot_id"]), int(pr["id"]), str(pr["dive_date"])),
            ).fetchone()
            if p_prev is not None and p_prev["area_cm2"]:
                pa = float(p_prev["area_cm2"])
                ca = float(pr["area_cm2"])
                if pa > 0:
                    peer_growths.append(((ca - pa) / pa) * 100.0)

        nursery_median_growth_pct: float | None = (
            round(float(np.median(peer_growths)), 2) if peer_growths else None
        )

        prop_row = conn.execute(
            "SELECT confidence, is_possible_new FROM measurement_match_proposals WHERE measurement_id = ?",
            (measurement_id,),
        ).fetchone()
        reid_confidence = float(prop_row["confidence"]) if prop_row is not None else 1.0
        is_possible_new = bool(prop_row["is_possible_new"]) if prop_row is not None else False

        field_note = (
            req.field_note
            if (req is not None and req.field_note is not None)
            else str(row["notes"] or "")
        )

        ctx: dict[str, Any] = {
            "coral_code": str(row["slot_code"] or _parse_coral_id(str(row["filename"]))),
            "dive_date": str(row["dive_date"]),
            "prev_area_cm2": prev_area,
            "curr_area_cm2": round(curr_area, 4) if curr_area is not None else None,
            "growth_pct": growth_pct,
            "nursery_median_growth_pct": nursery_median_growth_pct,
            "ruler_type": str(row["ruler_type"]),
            "ruler_confidence": round(float(row["ruler_confidence"]), 4),
            "reid_confidence": round(reid_confidence, 4),
            "is_possible_new": is_possible_new,
            "is_duplicate": bool(row["is_duplicate"]),
            "field_note": field_note,
        }

        result = _call_slm_triage(ctx, settings)
        normalized = {
            "engine": str(result.get("engine", "deterministic_offline_fallback")),
            "decision": str(result.get("decision", "flag_recheck")),
            "priority": str(result.get("priority", "medium")),
            "conditions": [
                c for c in list(result.get("conditions") or []) if c in _ALLOWED_CONDITIONS
            ],
            "reason": str(result.get("reason", "")),
            "latency_ms": round(float(result.get("latency_ms", 0.0)), 2),
        }

        conn.execute(
            "UPDATE measurements SET triage_json = ?, updated_at = ? WHERE id = ?",
            (json.dumps(normalized), utc_now_iso(), measurement_id),
        )

    return TriageResponse(**normalized)


@router.post("/measurements/{measurement_id}/gemini-assist", response_model=GeminiAssistResponse)
def gemini_assist_measurement(
    measurement_id: int,
    request: Request,
) -> GeminiAssistResponse:
    """Opt-in Google Gemini 4 Carbon cloud assist (~87 KB JPEG, retry on transient 504, clean offline 503)."""
    settings = _get_settings(request)
    registry = _get_registry(request)

    with get_db(settings.db_path) as conn:
        row = conn.execute(
            "SELECT id, source_path FROM measurements WHERE id = ?",
            (measurement_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Measurement {measurement_id} not found.")

    try:
        gemini = registry.get_gemini()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "Gemini Cloud Assist is unavailable in offline mode: GEMINI_API_KEY is not configured. "
                "Add GEMINI_API_KEY to .env to enable opt-in cloud assist, or continue using local offline tools."
            ),
        ) from exc

    source_path = Path(row["source_path"])
    if not source_path.is_file():
        raise HTTPException(status_code=404, detail="Source photo file not found on disk.")
    bgr = load_image_bgr(source_path)

    # Retry once on transient 504 / timeout / 503 errors
    last_exc: Exception | None = None
    g_res = None
    for attempt in range(2):
        try:
            g_res = gemini.analyze(bgr)
            break
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            is_transient = any(tok in msg for tok in ("504", "timeout", "deadline", "503", "temporar"))
            if attempt == 0 and is_transient:
                logger.warning(
                    "Transient Gemini error on measurement %d (attempt 1): %s — retrying",
                    measurement_id,
                    exc,
                )
                time.sleep(0.4)
                continue
            break

    if g_res is None:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Gemini Cloud Assist failed or unreachable ({last_exc}). "
                "Verify internet connectivity and GEMINI_API_KEY, or continue offline."
            ),
        ) from last_exc

    logger.info(
        "Gemini assist completed for measurement %d: model=%s payload_bytes=%d latency_ms=%.1f",
        measurement_id,
        g_res.model_name,
        g_res.payload_bytes,
        g_res.latency_ms,
    )

    payload = {
        "model_name": str(g_res.model_name),
        "payload_kb": round(float(g_res.payload_bytes) / 1024.0, 2),
        "latency_ms": round(float(g_res.latency_ms), 1),
        "ruler_type": str(g_res.ruler_type),
        "ruler_px_per_cm": round(float(g_res.ruler_px_per_cm), 4)
        if g_res.ruler_px_per_cm is not None
        else None,
        "conditions": [c for c in list(g_res.conditions or []) if c in _ALLOWED_CONDITIONS],
        "needs_manual_review": bool(g_res.needs_manual_review),
        "confidence": round(float(g_res.confidence), 4),
        "notes": str(g_res.notes or ""),
    }

    with get_db(settings.db_path) as conn:
        conn.execute(
            "UPDATE measurements SET gemini_json = ?, updated_at = ? WHERE id = ?",
            (json.dumps(payload), utc_now_iso(), measurement_id),
        )

    return GeminiAssistResponse(**payload)


def _sanitize_coral_bbox(
    bbox: Any,
    img_w: int,
    img_h: int,
) -> tuple[int, int, int, int] | None:
    """Validate and clamp a Gemini full-res (x1, y1, x2, y2) bounding box to image bounds."""
    if bbox is None or not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = (int(round(float(v))) for v in bbox)
    except (TypeError, ValueError):
        return None
    x1 = max(0, min(img_w - 1, x1))
    y1 = max(0, min(img_h - 1, y1))
    x2 = max(0, min(img_w, x2))
    y2 = max(0, min(img_h, y2))
    if (x2 - x1) < 4 or (y2 - y1) < 4:
        return None
    return (x1, y1, x2, y2)


@router.post("/measurements/{measurement_id}/gemini-rescan", response_model=MeasurementDetail)
def gemini_rescan_measurement(
    measurement_id: int,
    request: Request,
) -> MeasurementDetail:
    """Re-scan coral mask (Gemini bbox -> SAM 2.1 Tiny), scale calibration, and health conditions."""
    settings = _get_settings(request)
    registry = _get_registry(request)
    settings.ensure_dirs()

    with get_db(settings.db_path) as conn:
        row = _fetch_measurement_row(conn, measurement_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"Measurement {measurement_id} not found.")

    source_path = Path(row["source_path"])
    if not source_path.is_file():
        raise HTTPException(status_code=404, detail="Source photo file not found on disk.")

    try:
        gemini = registry.get_gemini()
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "Gemini Cloud Assist is unavailable in offline mode: GEMINI_API_KEY is not configured. "
                "Add GEMINI_API_KEY to .env to enable opt-in cloud assist, or continue using local offline tools."
            ),
        ) from exc

    bgr = load_image_bgr(source_path)
    img_h, img_w = bgr.shape[:2]

    # Retry once on transient 504 / timeout / 503 errors (matching /gemini-assist)
    last_exc: Exception | None = None
    g_res = None
    for attempt in range(2):
        try:
            g_res = gemini.analyze(bgr)
            break
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            is_transient = any(tok in msg for tok in ("504", "timeout", "deadline", "503", "temporar"))
            if attempt == 0 and is_transient:
                logger.warning(
                    "Transient Gemini error on measurement %d rescan (attempt 1): %s — retrying",
                    measurement_id,
                    exc,
                )
                time.sleep(0.4)
                continue
            break

    if g_res is None:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Gemini Cloud Assist failed or unreachable ({last_exc}). "
                "Verify internet connectivity and GEMINI_API_KEY, or continue offline."
            ),
        ) from last_exc

    ruler_mask: np.ndarray | None = None
    if row["ruler_mask_path"] and Path(row["ruler_mask_path"]).is_file():
        ruler_mask = load_binary_mask(row["ruler_mask_path"])

    # Re-segment coral using Gemini coral_bbox with SAM 2.1 Tiny, falling back cleanly to ISNet
    valid_bbox = _sanitize_coral_bbox(getattr(g_res, "coral_bbox", None), img_w=img_w, img_h=img_h)
    new_mask: np.ndarray | None = None
    seg_source = "sam2_bbox"

    if valid_bbox is not None:
        try:
            sam2 = registry.get_sam2()
            seg_res = sam2.segment(
                bgr=bgr,
                exclude_mask=ruler_mask,
                prompt_bbox=valid_bbox,
            )
            if seg_res is not None and seg_res.mask is not None:
                cand = np.asarray(seg_res.mask, dtype=bool)
                if cand.shape == (img_h, img_w) and int(cand.sum()) > 0:
                    new_mask = cand
        except Exception as exc:
            logger.warning(
                "SAM 2.1 box-prompted rescan failed for measurement %d (%s); falling back to ISNet",
                measurement_id,
                exc,
            )

    if new_mask is None:
        seg_source = "isnet_fallback"
        try:
            get_isnet_fn = getattr(registry, "get_isnet", None)
            isnet = get_isnet_fn() if callable(get_isnet_fn) else registry.get_segmenter("isnet")
            seg_res = isnet.segment(bgr, exclude_mask=ruler_mask)
            if seg_res is not None and seg_res.mask is not None:
                cand = np.asarray(seg_res.mask, dtype=bool)
                if cand.shape == (img_h, img_w) and int(cand.sum()) > 0:
                    new_mask = cand
        except Exception as exc:
            logger.warning(
                "ISNet fallback rescan failed for measurement %d (%s); falling back to OpenCV/existing mask",
                measurement_id,
                exc,
            )

    if new_mask is None:
        seg_source = "opencv_fallback"
        try:
            cv_seg = registry.get_segmenter("opencv")
            seg_res = cv_seg.segment(bgr, exclude_mask=ruler_mask)
            if seg_res is not None and seg_res.mask is not None:
                cand = np.asarray(seg_res.mask, dtype=bool)
                if cand.shape == (img_h, img_w) and int(cand.sum()) > 0:
                    new_mask = cand
        except Exception as exc:
            logger.warning("OpenCV fallback rescan failed for measurement %d: %s", measurement_id, exc)

    if new_mask is None:
        seg_source = "existing_mask"
        existing_mask_path = Path(row["mask_path"]) if row["mask_path"] else None
        if existing_mask_path is not None and existing_mask_path.is_file():
            new_mask = load_binary_mask(existing_mask_path)
        else:
            new_mask = np.zeros((img_h, img_w), dtype=bool)

    mask_out = (
        Path(row["mask_path"])
        if row["mask_path"]
        else (settings.masks_dir / f"{measurement_id}_mask.png")
    )
    crop_out = (
        Path(row["crop_path"])
        if row["crop_path"]
        else (settings.crops_dir / f"{measurement_id}_crop.jpg")
    )
    save_binary_mask(new_mask, mask_out)
    save_masked_crop(bgr, new_mask, crop_out, size=384)

    # Invalidate cached UI RGBA/navy crops so /crop.png & /crop.jpg refresh cleanly
    cached_candidates = {
        settings.crops_dir / f"{measurement_id}_crop_rgba.png",
        settings.crops_dir / f"{measurement_id}_crop_navy.jpg",
        *settings.crops_dir.glob(f"{measurement_id}_*_crop_rgba.png"),
    }
    for cached_crop in cached_candidates:
        try:
            if cached_crop.is_file():
                cached_crop.unlink()
        except OSError:
            pass

    polygons = mask_to_polygons(new_mask)
    area_px = int(new_mask.sum())

    if g_res.ruler_px_per_cm is not None and float(g_res.ruler_px_per_cm) > 10.0:
        px_per_cm: float | None = float(g_res.ruler_px_per_cm)
        g_ruler_type = str(g_res.ruler_type).strip() if g_res.ruler_type else ""
        if g_ruler_type in ("", "none", "unknown"):
            ruler_type = str(row["ruler_type"] or "gemini_fallback")
        else:
            ruler_type = g_ruler_type
        ruler_confidence = float(g_res.confidence) if g_res.confidence else 0.9
        is_ruler_manual = 0
    else:
        px_per_cm = (
            float(row["px_per_cm"])
            if (row["px_per_cm"] is not None and float(row["px_per_cm"]) > 0)
            else None
        )
        ruler_type = str(row["ruler_type"])
        ruler_confidence = float(row["ruler_confidence"])
        is_ruler_manual = int(row["is_ruler_manual"])

    area_cm2 = (
        round(area_px / (px_per_cm**2), 4)
        if (px_per_cm is not None and px_per_cm > 0)
        else None
    )

    valid_conditions = list(
        dict.fromkeys(c for c in list(g_res.conditions or []) if c in _ALLOWED_CONDITIONS)
    )
    conditions_json = (
        json.dumps(valid_conditions)
        if valid_conditions
        else str(row["conditions_json"] or "[]")
    )

    payload = {
        "model_name": str(g_res.model_name),
        "payload_kb": round(float(g_res.payload_bytes) / 1024.0, 2),
        "latency_ms": round(float(g_res.latency_ms), 1),
        "ruler_type": str(g_res.ruler_type),
        "ruler_px_per_cm": round(float(g_res.ruler_px_per_cm), 4)
        if g_res.ruler_px_per_cm is not None
        else None,
        "conditions": valid_conditions,
        "needs_manual_review": bool(g_res.needs_manual_review),
        "confidence": round(float(g_res.confidence), 4),
        "notes": str(g_res.notes or ""),
    }

    logger.info(
        "Gemini rescan completed for measurement %d: model=%s seg=%s payload_bytes=%d latency_ms=%.1f area_px=%d px_per_cm=%s",
        measurement_id,
        g_res.model_name,
        seg_source,
        g_res.payload_bytes,
        g_res.latency_ms,
        area_px,
        f"{px_per_cm:.2f}" if px_per_cm is not None else "None",
    )

    with get_db(settings.db_path) as conn:
        conn.execute(
            """
            UPDATE measurements
            SET mask_path = ?, crop_path = ?, polygons_json = ?,
                area_px = ?, area_cm2 = ?,
                px_per_cm = ?, ruler_type = ?, ruler_confidence = ?, is_ruler_manual = ?,
                conditions_json = ?, gemini_json = ?,
                seg_model = 'gemini_sam2', is_mask_edited = 1, updated_at = ?
            WHERE id = ?
            """,
            (
                str(mask_out),
                str(crop_out),
                json.dumps(polygons),
                area_px,
                area_cm2,
                px_per_cm,
                ruler_type,
                ruler_confidence,
                is_ruler_manual,
                conditions_json,
                json.dumps(payload),
                utc_now_iso(),
                measurement_id,
            ),
        )
        updated = _fetch_measurement_row(conn, measurement_id)
        assert updated is not None
        return _row_to_detail(conn, updated)
