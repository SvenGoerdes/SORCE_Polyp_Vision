"""Real SORCE demo seed & clean runtime reset routes (`POST /api/demo/seed`, `POST /api/demo/reset`)."""

from __future__ import annotations

import importlib
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from polyp_vision.api.analytics import (
    MEASUREMENTS_PARQUET_FILENAME,
    SLOTS_PARQUET_FILENAME,
    refresh_parquet_snapshot,
)
from polyp_vision.api.config import Settings, get_settings
from polyp_vision.api.db import (
    get_db,
    get_or_create_active_slot,
    get_or_create_default_structure,
    init_db,
    utc_now_iso,
)
from polyp_vision.api.mask_io import persist_measurement_artifacts
from polyp_vision.api.models import ModelRegistry, get_model_registry
from polyp_vision.dataset import _md5_file, _parse_coral_id, load_image_bgr

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/demo", tags=["demo"])

DEMO_NURSERY_NAME = "SORCE Nursery — Rope A"
DEMO_NURSERY_SITE = "Lombok — Sunken Dawa"
DEMO_STRUCTURE_NAME = "Rope A"
DEMO_SPECIES = "Acropora sp."
UNIMPORTED_DEMO_FOLDER = "Data/5. March 2026"

# Real SORCE longitudinal sessions seeded for demo (intentionally leaves 5. March 2026 unimported!)
DEMO_SESSIONS: tuple[tuple[str, str, str], ...] = (
    ("1. May 2025", "2025-05-01", "blue_slate"),
    ("2. July 2025", "2025-07-01", "tank_banger"),
    ("3. September 2025", "2025-09-01", "blue_slate"),
    ("4. November 2025", "2025-11-01", "blue_slate"),
)


def _get_settings(request: Request) -> Settings:
    return getattr(request.app.state, "settings", None) or get_settings()


def _get_registry(request: Request) -> ModelRegistry:
    return getattr(request.app.state, "model_registry", None) or get_model_registry(_get_settings(request))


def _try_import_reid_service() -> Any | None:
    """Dynamically import optional sibling `reid_service` module when present."""
    for mod_name in ("polyp_vision.api.reid_service", "polyp_vision.api.services.reid_service"):
        try:
            return importlib.import_module(mod_name)
        except ModuleNotFoundError as exc:
            if exc.name == mod_name or (exc.name and mod_name.startswith(exc.name)):
                continue
            raise
    return None


def _list_session_images(folder: Path) -> list[Path]:
    seen: set[Path] = set()
    files: list[Path] = []
    for p in sorted(folder.iterdir(), key=lambda x: x.name.upper()):
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                files.append(p)
    return files


def _build_nursery_seed_summary(settings: Settings, nursery_id: int) -> dict[str, Any]:
    with get_db(settings.db_path) as conn:
        nrow = conn.execute("SELECT id, name FROM nurseries WHERE id = ?", (nursery_id,)).fetchone()
        if nrow is None:
            raise LookupError(f"Nursery {nursery_id} not found")
        sessions_count = int(
            conn.execute(
                "SELECT COUNT(*) AS c FROM monitoring_sessions WHERE nursery_id = ?",
                (nursery_id,),
            ).fetchone()["c"]
        )
        measurements_count = int(
            conn.execute(
                "SELECT COUNT(*) AS c FROM measurements WHERE nursery_id = ?",
                (nursery_id,),
            ).fetchone()["c"]
        )
        enrolled_corals = int(
            conn.execute(
                "SELECT COUNT(*) AS c FROM coral_slots WHERE nursery_id = ? AND status = 'active'",
                (nursery_id,),
            ).fetchone()["c"]
        )
        adapter_row = conn.execute(
            "SELECT id FROM reid_adapters WHERE nursery_id = ? LIMIT 1",
            (nursery_id,),
        ).fetchone()
        reid_ready = adapter_row is not None

    return {
        "nursery_id": int(nrow["id"]),
        "nursery_name": str(nrow["name"]),
        "sessions_seeded": sessions_count,
        "measurements_seeded": measurements_count,
        "enrolled_corals": enrolled_corals,
        "reid_ready": reid_ready,
        "unimported_demo_folder": UNIMPORTED_DEMO_FOLDER,
    }


def reset_demo_runtime(settings: Settings) -> dict[str, str]:
    """Wipe local runtime SQLite DB and cached artifacts cleanly (NEVER touches `Data/` or `models/`)."""
    data_dir = settings.resolved_data_dir

    # Remove SQLite DB + WAL/SHM files
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{settings.db_path}{suffix}")
        if p.exists():
            p.unlink(missing_ok=True)

    # Remove Parquet analytics snapshots
    for pq_name in (MEASUREMENTS_PARQUET_FILENAME, SLOTS_PARQUET_FILENAME):
        pq_path = data_dir / pq_name
        if pq_path.exists():
            pq_path.unlink(missing_ok=True)

    # Clean runtime artifact subdirectories
    for sub in (
        settings.masks_dir,
        settings.crops_dir,
        settings.uploads_dir,
        settings.adapters_dir,
        settings.analytics_dir,
    ):
        if sub.exists():
            shutil.rmtree(sub, ignore_errors=True)

    settings.ensure_dirs()
    init_db(settings.db_path)
    return {"status": "reset"}


def seed_sorce_nursery(
    settings: Settings,
    registry: ModelRegistry | None = None,
    *,
    fast: bool = False,
    reset: bool = False,
    data_root: Path | None = None,
    train_reid: bool | None = None,
) -> dict[str, Any]:
    """Seed 100% real SORCE field photos (May/Jul/Sep/Nov 2025) into `SORCE Nursery — Rope A`.

    Intentionally leaves `Data/5. March 2026` unimported so scientists can demo live drop
    and offline Individual Coral Re-ID auto-matching.
    """
    settings.ensure_dirs()
    init_db(settings.db_path)

    if reset:
        reset_demo_runtime(settings)
    else:
        # Idempotent check: if demo nursery already exists with measurements, return its summary
        with get_db(settings.db_path) as conn:
            existing = conn.execute(
                "SELECT id FROM nurseries WHERE name = ? ORDER BY id ASC LIMIT 1",
                (DEMO_NURSERY_NAME,),
            ).fetchone()
            if existing is not None:
                nid = int(existing["id"])
                m_cnt = int(
                    conn.execute(
                        "SELECT COUNT(*) AS c FROM measurements WHERE nursery_id = ?",
                        (nid,),
                    ).fetchone()["c"]
                )
                if m_cnt > 0:
                    return _build_nursery_seed_summary(settings, nid)

    sorce_data_dir = (data_root or (settings.resolved_repo_root / "Data")).resolve()
    if not sorce_data_dir.is_dir():
        raise FileNotFoundError(
            f"Real SORCE Data directory not found at {sorce_data_dir}; cannot seed demo nursery."
        )

    missing_folders = [
        folder_name for folder_name, _, _ in DEMO_SESSIONS if not (sorce_data_dir / folder_name).is_dir()
    ]
    if missing_folders:
        raise FileNotFoundError(
            f"Missing real SORCE session folder(s) under {sorce_data_dir}: {', '.join(missing_folders)}"
        )

    reg = registry or get_model_registry(settings)
    seg_model = "opencv" if fast else "isnet"
    segmenter = reg.get_segmenter(seg_model)

    now = utc_now_iso()
    with get_db(settings.db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO nurseries (name, site, default_species, notes, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                DEMO_NURSERY_NAME,
                DEMO_NURSERY_SITE,
                DEMO_SPECIES,
                "Real SORCE Lombok nursery (May–Nov 2025 seeded; March 2026 held for live Re-ID drop demo).",
                now,
            ),
        )
        nursery_id = int(cur.lastrowid)
        structure_id, _ = get_or_create_default_structure(conn, nursery_id, default_name=DEMO_STRUCTURE_NAME)

    md5_to_id: dict[str, int] = {}
    seeded_session_ids: list[int] = []

    for idx, (folder_name, dive_date, ruler_hint) in enumerate(DEMO_SESSIONS):
        folder_path = sorce_data_dir / folder_name
        image_paths = _list_session_images(folder_path)
        sess_now = utc_now_iso()

        with get_db(settings.db_path) as conn:
            s_cur = conn.execute(
                """
                INSERT INTO monitoring_sessions (
                    nursery_id, dive_date, source_folder, is_new_nursery_baseline,
                    seg_model, ruler_hint, reid_engine, status, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'winner_lite_89mb', 'completed', ?, ?)
                """,
                (
                    nursery_id,
                    dive_date,
                    str(folder_path),
                    1 if idx == 0 else 0,
                    seg_model,
                    ruler_hint,
                    "Sep 2025 flagged for CPCe ruler-scale calibration audit."
                    if dive_date == "2025-09-01"
                    else "",
                    sess_now,
                ),
            )
            session_id = int(s_cur.lastrowid)
        seeded_session_ids.append(session_id)

        for img_path in image_paths:
            filename = img_path.name
            coral_code = _parse_coral_id(filename)
            md5_hash = _md5_file(img_path)
            dup_of_id = md5_to_id.get(md5_hash)
            is_dup = 1 if dup_of_id is not None else 0

            bgr = load_image_bgr(img_path)
            img_h, img_w = int(bgr.shape[0]), int(bgr.shape[1])

            t0 = time.perf_counter()
            cal = reg.calibrate_ruler(bgr, hint_ruler_type=ruler_hint)
            ruler_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            seg_res = segmenter.segment(bgr, exclude_mask=cal.ruler_mask)
            seg_ms = (time.perf_counter() - t0) * 1000.0

            px_per_cm = float(cal.px_per_cm) if cal.px_per_cm is not None and cal.px_per_cm > 0 else None
            ruler_type = cal.ruler_type if px_per_cm is not None else "failed"
            ruler_conf = float(cal.confidence)
            area_px = int(seg_res.area_px)
            area_cm2 = round(area_px / (px_per_cm**2), 4) if px_per_cm is not None else None

            if is_dup:
                review_status = "flagged"
                conditions = ["uncertain"]
                note = "Byte-identical MD5 duplicate of Sep 2025 photo — excluded from clean growth export."
            elif dive_date == "2025-09-01":
                review_status = "flagged"
                conditions = ["alive_healthy"]
                note = "Sep 2025 calibration audit: verify blue_slate scale vs CPCe manual benchmark."
            else:
                review_status = "accepted"
                conditions = ["alive_healthy"]
                note = ""

            m_now = utc_now_iso()
            with get_db(settings.db_path) as conn:
                slot_id = get_or_create_active_slot(
                    conn,
                    nursery_id,
                    coral_code,
                    species=DEMO_SPECIES,
                    structure_id=structure_id,
                )
                m_cur = conn.execute(
                    """
                    INSERT INTO measurements (
                        session_id, nursery_id, slot_id, filename, source_path,
                        md5_hash, is_duplicate, duplicate_of_id,
                        img_width, img_height,
                        ruler_type, px_per_cm, ruler_confidence, is_ruler_manual,
                        seg_model, area_px, area_cm2, is_mask_edited,
                        review_status, conditions_json, notes,
                        ruler_ms, seg_ms, reid_ms, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, 0, ?, ?, ?, ?, ?, 0.0, ?, ?)
                    """,
                    (
                        session_id,
                        nursery_id,
                        slot_id,
                        filename,
                        str(img_path),
                        md5_hash,
                        is_dup,
                        dup_of_id,
                        img_w,
                        img_h,
                        ruler_type,
                        px_per_cm,
                        ruler_conf,
                        seg_model,
                        area_px,
                        area_cm2,
                        review_status,
                        json.dumps(conditions),
                        note,
                        round(ruler_ms, 2),
                        round(seg_ms, 2),
                        m_now,
                        m_now,
                    ),
                )
                measurement_id = int(m_cur.lastrowid)

            artifacts = persist_measurement_artifacts(
                measurement_id=measurement_id,
                bgr=bgr,
                mask=seg_res.mask,
                masks_dir=settings.masks_dir,
                crops_dir=settings.crops_dir,
                ruler_mask=cal.ruler_mask,
                save_auto_copy=True,
            )

            with get_db(settings.db_path) as conn:
                conn.execute(
                    """
                    UPDATE measurements
                    SET mask_path = ?, auto_mask_path = ?, ruler_mask_path = ?,
                        crop_path = ?, polygons_json = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        artifacts["mask_path"],
                        artifacts["auto_mask_path"],
                        artifacts["ruler_mask_path"],
                        artifacts["crop_path"],
                        json.dumps(artifacts["polygons"]),
                        utc_now_iso(),
                        measurement_id,
                    ),
                )

            md5_to_id.setdefault(md5_hash, measurement_id)

    # Enroll embeddings and train per-nursery <1 MB CosineMetricHead when reid_service is available
    should_train_reid = (not fast) if train_reid is None else bool(train_reid)
    if should_train_reid:
        reid_service = _try_import_reid_service()
        if reid_service is not None and hasattr(reid_service, "enroll_session_and_train"):
            for sid in seeded_session_ids:
                try:
                    reid_service.enroll_session_and_train(sid)
                except Exception as exc:
                    logger.warning("reid_service.enroll_session_and_train(%s) failed: %s", sid, exc)

    # Warm the local Parquet snapshot for instant chDB analytics queries
    with get_db(settings.db_path) as conn:
        refresh_parquet_snapshot(conn, settings=settings)

    return _build_nursery_seed_summary(settings, nursery_id)


@router.post("/seed")
def demo_seed(
    request: Request,
    fast: bool = Query(default=False),
    reset: bool = Query(default=False),
) -> dict[str, Any]:
    """Seed 100% real SORCE data (May–Nov 2025) into `SORCE Nursery — Rope A` (idempotent)."""
    settings = _get_settings(request)
    registry = _get_registry(request)
    try:
        return seed_sorce_nursery(settings, registry, fast=fast, reset=reset)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/reset")
def demo_reset(request: Request) -> dict[str, str]:
    """Wipe local runtime DB and cached artifacts cleanly without touching `Data/` or `models/`."""
    settings = _get_settings(request)
    return reset_demo_runtime(settings)
