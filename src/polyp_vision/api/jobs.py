"""Single-worker background batch job queue with SSE progress & FastCoralPipeline integration."""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import queue
import shutil
import threading
import time
import uuid
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from polyp_vision.api.config import Settings
from polyp_vision.api.db import (
    get_db,
    get_or_create_active_slot,
    get_or_create_default_structure,
    utc_now_iso,
)
from polyp_vision.api.mask_io import mask_to_polygons, persist_measurement_artifacts
from polyp_vision.api.models import ModelRegistry
from polyp_vision.api.schemas import (
    BatchJobRequest,
    JobStatusResponse,
    JobTimingsMs,
)
from polyp_vision.dataset import _md5_file, _parse_coral_id, load_image_bgr

logger = logging.getLogger(__name__)


def _try_import_reid_service() -> Any | None:
    """Dynamically import optional sibling `reid_service` module when installed."""
    for mod_name in ("polyp_vision.api.reid_service", "polyp_vision.api.services.reid_service"):
        try:
            return importlib.import_module(mod_name)
        except ModuleNotFoundError as exc:
            if exc.name == mod_name or (exc.name and mod_name.startswith(exc.name)):
                continue
            raise
    return None


def _scale_polygons(
    polys: dict[str, list[list[list[float]]]],
    sx: float,
    sy: float,
) -> dict[str, list[list[list[float]]]]:
    """Scale work-resolution outer+hole polygons to native image pixel coordinates."""
    if abs(sx - 1.0) < 1e-6 and abs(sy - 1.0) < 1e-6:
        return polys
    return {
        "outer": [
            [[round(pt[0] * sx, 1), round(pt[1] * sy, 1)] for pt in ring]
            for ring in polys.get("outer", [])
        ],
        "holes": [
            [[round(pt[0] * sx, 1), round(pt[1] * sy, 1)] for pt in ring]
            for ring in polys.get("holes", [])
        ],
    }


def _persist_fast_item_artifacts(
    measurement_id: int,
    item: Any,
    masks_dir: Path,
    crops_dir: Path,
) -> dict[str, Any]:
    """Persist binary masks, 384x384 crop JPEG, and native-coord polygons from a FastMeasurementItem."""
    masks_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    mask_full = item.expand_mask_full()
    mask_u8 = (mask_full.astype(np.uint8) > 0).astype(np.uint8) * 255
    mask_path = masks_dir / f"{measurement_id}_mask.png"
    auto_mask_path = masks_dir / f"{measurement_id}_auto_mask.png"

    # Level-1 lossless PNG compression is ~4x faster than default on 12MP binary masks
    cv2.imwrite(str(mask_path), mask_u8, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
    shutil.copy2(mask_path, auto_mask_path)

    ruler_mask_path: Path | None = None
    ruler_mask = getattr(item.ruler, "ruler_mask", None)
    if ruler_mask is not None and np.any(ruler_mask):
        ruler_mask_path = masks_dir / f"{measurement_id}_ruler_mask.png"
        rm_u8 = (ruler_mask.astype(np.uint8) > 0).astype(np.uint8) * 255
        cv2.imwrite(str(ruler_mask_path), rm_u8, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])

    crop_path = crops_dir / f"{measurement_id}_crop.jpg"
    if item.masked_crop is not None:
        Image.fromarray(item.masked_crop).save(crop_path, format="JPEG", quality=88, optimize=True)
    else:
        bgr = load_image_bgr(item.image_path)
        return persist_measurement_artifacts(
            measurement_id=measurement_id,
            bgr=bgr,
            mask=mask_full,
            masks_dir=masks_dir,
            crops_dir=crops_dir,
            ruler_mask=ruler_mask,
            save_auto_copy=True,
        )

    # Extract outer+hole contours on work-res mask and scale cleanly to native pixel coords (<1ms)
    sh, sw = item.mask_small.shape[:2]
    sx = item.img_width / float(max(sw, 1))
    sy = item.img_height / float(max(sh, 1))
    min_area_work = max(1.0, 16.0 / max(sx * sy, 1.0))
    small_polys = mask_to_polygons(item.mask_small, min_area=min_area_work)
    polygons = _scale_polygons(small_polys, sx, sy)

    return {
        "mask_path": str(mask_path),
        "auto_mask_path": str(auto_mask_path),
        "ruler_mask_path": str(ruler_mask_path) if ruler_mask_path is not None else None,
        "crop_path": str(crop_path),
        "polygons": polygons,
    }


@dataclass
class _QueuedBatchJob:
    job_id: str
    session_id: int
    nursery_id: int
    is_new_nursery_baseline: bool
    dive_date: str
    seg_model: str
    ruler_hint: str
    reid_engine: str
    run_gemini: bool
    files: list[tuple[Path, str | None]]


class BatchJobManager:
    """Single-worker FIFO CPU/MPS batch execution engine with SQLite persistence and SSE updates."""

    def __init__(self, settings: Settings, registry: ModelRegistry) -> None:
        self.settings = settings
        self.registry = registry
        self._queue: queue.Queue[_QueuedBatchJob | None] = queue.Queue()
        self._state_lock = threading.Lock()
        self._condition = threading.Condition(self._state_lock)
        self._versions: dict[str, int] = {}
        self._stopped = False
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="polyp-vision-batch-worker",
            daemon=True,
        )
        self._worker.start()

    def shutdown(self, timeout: float = 5.0) -> None:
        """Stop background worker thread cleanly."""
        with self._condition:
            if self._stopped:
                return
            self._stopped = True
            self._condition.notify_all()
        self._queue.put(None)
        if self._worker.is_alive():
            self._worker.join(timeout=timeout)

    def submit_batch_job(
        self,
        req: BatchJobRequest,
        validated_files: list[tuple[Path, str | None]],
    ) -> tuple[str, int, int]:
        """Create session + job records and enqueue batch processing.

        Returns ``(job_id, session_id, total_files)``.
        """
        db_path = self.settings.db_path
        now = utc_now_iso()

        with get_db(db_path) as conn:
            nursery_row = conn.execute(
                "SELECT id FROM nurseries WHERE id = ?",
                (req.nursery_id,),
            ).fetchone()
            if nursery_row is None:
                raise LookupError(f"Nursery {req.nursery_id} not found")

            # Optional skip_duplicates filtering before queueing
            files_to_run: list[tuple[Path, str | None]] = []
            if req.skip_duplicates:
                existing_md5s = {
                    str(r["md5_hash"])
                    for r in conn.execute(
                        "SELECT md5_hash FROM measurements WHERE nursery_id = ?",
                        (req.nursery_id,),
                    ).fetchall()
                }
                seen_batch: set[str] = set()
                for fpath, coral_code in validated_files:
                    digest = _md5_file(fpath)
                    if digest in existing_md5s or digest in seen_batch:
                        continue
                    seen_batch.add(digest)
                    files_to_run.append((fpath, coral_code))
            else:
                files_to_run = list(validated_files)

            cur = conn.execute(
                """
                INSERT INTO monitoring_sessions (
                    nursery_id, dive_date, source_folder, is_new_nursery_baseline,
                    seg_model, ruler_hint, reid_engine, status, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'processing', '', ?)
                """,
                (
                    req.nursery_id,
                    req.dive_date,
                    req.source_folder,
                    1 if req.is_new_nursery_baseline else 0,
                    req.seg_model,
                    req.ruler_hint,
                    req.reid_engine,
                    now,
                ),
            )
            session_id = int(cur.lastrowid)
            job_id = uuid.uuid4().hex
            total = len(files_to_run)
            init_timings = JobTimingsMs().model_dump()

            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, job_type, session_id, status, total, processed,
                    current_file, stage, timings_json, error, created_at, updated_at
                ) VALUES (?, 'batch_measure_and_match', ?, 'queued', ?, 0, NULL, 'queued', ?, NULL, ?, ?)
                """,
                (job_id, session_id, total, json.dumps(init_timings), now, now),
            )

        self._bump_version(job_id)
        self._queue.put(
            _QueuedBatchJob(
                job_id=job_id,
                session_id=session_id,
                nursery_id=req.nursery_id,
                is_new_nursery_baseline=req.is_new_nursery_baseline,
                dive_date=req.dive_date,
                seg_model=req.seg_model,
                ruler_hint=req.ruler_hint,
                reid_engine=req.reid_engine,
                run_gemini=req.run_gemini,
                files=files_to_run,
            )
        )
        return job_id, session_id, total

    def get_job_status(self, job_id: str) -> JobStatusResponse | None:
        """Read current job state from SQLite."""
        with get_db(self.settings.db_path) as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            return None
        raw_timings: dict[str, Any] = {}
        try:
            raw_timings = json.loads(row["timings_json"] or "{}")
        except json.JSONDecodeError:
            raw_timings = {}
        return JobStatusResponse(
            job_id=str(row["job_id"]),
            job_type=str(row["job_type"]),
            session_id=int(row["session_id"]) if row["session_id"] is not None else None,
            status=row["status"],
            total=int(row["total"]),
            processed=int(row["processed"]),
            current_file=row["current_file"],
            stage=str(row["stage"]),
            timings_ms=JobTimingsMs(**raw_timings),
            error=row["error"],
        )

    async def stream_job_events(self, job_id: str) -> AsyncIterator[str]:
        """Yield SSE `event: progress` frames until job reaches `completed` or `failed`."""
        last_payload: str | None = None
        while True:
            status = self.get_job_status(job_id)
            if status is None:
                break
            payload = status.model_dump_json()
            if payload != last_payload:
                yield f"event: progress\ndata: {payload}\n\n"
                last_payload = payload
            if status.status in ("completed", "failed"):
                break
            await asyncio.sleep(0.08)

    def _bump_version(self, job_id: str) -> None:
        with self._condition:
            self._versions[job_id] = self._versions.get(job_id, 0) + 1
            self._condition.notify_all()

    def _update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        processed: int | None = None,
        current_file: str | None = ...,  # type: ignore[assignment]
        stage: str | None = None,
        timings: dict[str, float] | None = None,
        error: str | None = ...,  # type: ignore[assignment]
    ) -> None:
        fields: list[str] = ["updated_at = ?"]
        params: list[Any] = [utc_now_iso()]

        if status is not None:
            fields.append("status = ?")
            params.append(status)
        if processed is not None:
            fields.append("processed = ?")
            params.append(processed)
        if current_file is not ...:
            fields.append("current_file = ?")
            params.append(current_file)
        if stage is not None:
            fields.append("stage = ?")
            params.append(stage)
        if timings is not None:
            fields.append("timings_json = ?")
            params.append(json.dumps(timings))
        if error is not ...:
            fields.append("error = ?")
            params.append(error)

        params.append(job_id)
        with get_db(self.settings.db_path) as conn:
            conn.execute(f"UPDATE jobs SET {', '.join(fields)} WHERE job_id = ?", params)
        self._bump_version(job_id)

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            try:
                self._run_job(item)
            except Exception as exc:
                logger.exception("Batch job %s failed", item.job_id)
                try:
                    with get_db(self.settings.db_path) as conn:
                        conn.execute(
                            "UPDATE monitoring_sessions SET status = 'failed' WHERE id = ?",
                            (item.session_id,),
                        )
                except Exception:
                    pass
                self._update_job(
                    item.job_id,
                    status="failed",
                    stage="failed",
                    current_file=None,
                    error=str(exc),
                )
            finally:
                self._queue.task_done()

    def _run_job_fast_isnet(
        self,
        job: _QueuedBatchJob,
        fast_pipe: Any,
        default_struct_id: int,
        md5_to_id: dict[str, int],
        t_job_start: float,
    ) -> tuple[list[int], list[float], list[float], list[float]]:
        """Execute default offline ISNet batch via pipelined `FastCoralPipeline`."""
        db_path = self.settings.db_path
        paths = [fpath for fpath, _ in job.files]
        ruler_hint = None if job.ruler_hint in (None, "", "auto") else job.ruler_hint

        # Compute MD5 digests in parallel before pipeline finishes
        with ThreadPoolExecutor(max_workers=min(4, max(1, len(paths)))) as md5_pool:
            md5_hashes = list(md5_pool.map(_md5_file, paths))

        ruler_times: list[float] = []
        seg_times: list[float] = []
        reid_times: list[float] = []
        progress_lock = threading.Lock()

        def _timings_dict() -> dict[str, float]:
            return {
                "avg_ruler": round(sum(ruler_times) / len(ruler_times), 2) if ruler_times else 0.0,
                "avg_seg": round(sum(seg_times) / len(seg_times), 2) if seg_times else 0.0,
                "avg_reid": round(sum(reid_times) / len(reid_times), 2) if reid_times else 0.0,
                "total_elapsed": round((time.perf_counter() - t_job_start) * 1000.0, 2),
            }

        def _on_item_done(cur_count: int, total_count: int, item: Any) -> None:
            with progress_lock:
                ruler_times.append(float(item.ruler_ms))
                seg_times.append(float(item.seg_ms))
                if item.reid_ms and item.reid_ms > 0:
                    reid_times.append(float(item.reid_ms))
                timings = _timings_dict()
            self._update_job(
                job.job_id,
                processed=cur_count,
                current_file=item.filename,
                stage="measured",
                timings=timings,
            )

        # Extract Re-ID embeddings inside FastCoralPipeline when winner_lite_89mb is active
        # (overlaps DINOv2-S on MPS/CPU while ISNet runs; skips DINOv2 completely for manual mode)
        want_pre_reid = job.reid_engine == "winner_lite_89mb"
        self._update_job(
            job.job_id,
            stage="segmenting",
            current_file=paths[0].name if paths else None,
            timings=_timings_dict(),
        )
        batch_res = fast_pipe.process_batch(
            paths,
            ruler_hint=ruler_hint,
            extract_reid=want_pre_reid,
            on_item_done=_on_item_done,
        )

        # Insert all measurement rows in one fast transaction, then write PNG/JPEG artifacts in parallel
        measurement_ids: list[int] = []
        inserted_items: list[tuple[int, Any, int | None]] = []
        now = utc_now_iso()

        with get_db(db_path) as conn:
            for (fpath, explicit_code), md5_hash, item in zip(job.files, md5_hashes, batch_res.items):
                filename = fpath.name
                dup_of_id = md5_to_id.get(md5_hash)
                is_dup = 1 if dup_of_id is not None else 0

                px_per_cm = (
                    float(item.px_per_cm)
                    if item.px_per_cm is not None and item.px_per_cm > 0
                    else None
                )
                ruler_type = item.ruler_type if px_per_cm is not None else "failed"
                ruler_conf = float(item.ruler_confidence)
                area_px = int(item.area_px)
                area_cm2 = round(float(item.area_cm2), 4) if item.area_cm2 is not None else None

                slot_id: int | None = None
                if job.is_new_nursery_baseline:
                    code = (explicit_code or _parse_coral_id(filename)).strip().upper()
                    slot_id = get_or_create_active_slot(
                        conn,
                        job.nursery_id,
                        code,
                        structure_id=default_struct_id,
                    )
                elif explicit_code and explicit_code.strip():
                    slot_id = get_or_create_active_slot(
                        conn,
                        job.nursery_id,
                        explicit_code.strip().upper(),
                        structure_id=default_struct_id,
                    )

                cur = conn.execute(
                    """
                    INSERT INTO measurements (
                        session_id, nursery_id, slot_id, filename, source_path,
                        md5_hash, is_duplicate, duplicate_of_id,
                        img_width, img_height,
                        ruler_type, px_per_cm, ruler_confidence, is_ruler_manual,
                        seg_model, area_px, area_cm2, is_mask_edited,
                        review_status, conditions_json, notes, gemini_json,
                        ruler_ms, seg_ms, reid_ms, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, 0, 'pending', '[]', '', NULL, ?, ?, ?, ?, ?)
                    """,
                    (
                        job.session_id,
                        job.nursery_id,
                        slot_id,
                        filename,
                        str(fpath),
                        md5_hash,
                        is_dup,
                        dup_of_id,
                        int(item.img_width),
                        int(item.img_height),
                        ruler_type,
                        px_per_cm,
                        ruler_conf,
                        job.seg_model,
                        area_px,
                        area_cm2,
                        round(float(item.ruler_ms), 2),
                        round(float(item.seg_ms), 2),
                        round(float(item.reid_ms), 2),
                        now,
                        now,
                    ),
                )
                measurement_id = int(cur.lastrowid)
                md5_to_id.setdefault(md5_hash, measurement_id)
                measurement_ids.append(measurement_id)
                inserted_items.append((measurement_id, item, slot_id))

                # Persist precomputed FP16 Re-ID embeddings immediately for assigned slots
                if (
                    want_pre_reid
                    and slot_id is not None
                    and is_dup == 0
                    and item.reid_multiview_embs is not None
                ):
                    mv_fp16 = np.ascontiguousarray(item.reid_multiview_embs.astype(np.float16))
                    n_views, embed_dim = int(mv_fp16.shape[0]), int(mv_fp16.shape[1])
                    patch_blob = (
                        np.ascontiguousarray(item.reid_patch_tokens.astype(np.float16)).tobytes()
                        if item.reid_patch_tokens is not None
                        else None
                    )
                    conn.execute(
                        """
                        INSERT INTO coral_embeddings (
                            nursery_id, slot_id, measurement_id, engine, dive_date, area_cm2,
                            embed_dim, n_views, embedding_fp16, patch_tokens_fp16, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(measurement_id, engine) DO UPDATE SET
                            slot_id = excluded.slot_id,
                            dive_date = excluded.dive_date,
                            area_cm2 = excluded.area_cm2,
                            embed_dim = excluded.embed_dim,
                            n_views = excluded.n_views,
                            embedding_fp16 = excluded.embedding_fp16,
                            patch_tokens_fp16 = excluded.patch_tokens_fp16,
                            created_at = excluded.created_at
                        """,
                        (
                            job.nursery_id,
                            slot_id,
                            measurement_id,
                            "winner_lite_89mb",
                            job.dive_date,
                            area_cm2,
                            embed_dim,
                            n_views,
                            mv_fp16.tobytes(),
                            patch_blob,
                            now,
                        ),
                    )

        # Persist PNG masks, 384x384 crops, and polygons concurrently across CPU cores
        def _write_one(entry: tuple[int, Any, int | None]) -> tuple[int, dict[str, Any]]:
            mid, it, _ = entry
            arts = _persist_fast_item_artifacts(
                measurement_id=mid,
                item=it,
                masks_dir=self.settings.masks_dir,
                crops_dir=self.settings.crops_dir,
            )
            return mid, arts

        with ThreadPoolExecutor(max_workers=min(4, max(1, len(inserted_items)))) as art_pool:
            artifact_results = list(art_pool.map(_write_one, inserted_items))

        now_u = utc_now_iso()
        with get_db(db_path) as conn:
            for mid, arts in artifact_results:
                conn.execute(
                    """
                    UPDATE measurements
                    SET mask_path = ?, auto_mask_path = ?, ruler_mask_path = ?,
                        crop_path = ?, polygons_json = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        arts["mask_path"],
                        arts["auto_mask_path"],
                        arts["ruler_mask_path"],
                        arts["crop_path"],
                        json.dumps(arts["polygons"]),
                        now_u,
                        mid,
                    ),
                )

        return measurement_ids, ruler_times, seg_times, reid_times

    def _run_job(self, job: _QueuedBatchJob) -> None:
        t_job_start = time.perf_counter()
        self.settings.ensure_dirs()
        db_path = self.settings.db_path

        ruler_times: list[float] = []
        seg_times: list[float] = []
        reid_times: list[float] = []

        def _timings_dict() -> dict[str, float]:
            return {
                "avg_ruler": round(sum(ruler_times) / len(ruler_times), 2) if ruler_times else 0.0,
                "avg_seg": round(sum(seg_times) / len(seg_times), 2) if seg_times else 0.0,
                "avg_reid": round(sum(reid_times) / len(reid_times), 2) if reid_times else 0.0,
                "total_elapsed": round((time.perf_counter() - t_job_start) * 1000.0, 2),
            }

        self._update_job(job.job_id, status="running", stage="initializing", timings=_timings_dict())

        # Load existing MD5 index for duplicate flagging
        with get_db(db_path) as conn:
            default_struct_id, _ = get_or_create_default_structure(conn, job.nursery_id)
            md5_to_id: dict[str, int] = {}
            for r in conn.execute(
                "SELECT id, md5_hash FROM measurements WHERE nursery_id = ? ORDER BY id ASC",
                (job.nursery_id,),
            ).fetchall():
                md5_to_id.setdefault(str(r["md5_hash"]), int(r["id"]))

        measurement_ids: list[int] = []
        used_fast_pipeline = False

        # Fast offline path: default ISNet without Gemini uses pipelined FastCoralPipeline!
        if job.seg_model == "isnet" and not job.run_gemini and job.files:
            try:
                fast_pipe = self.registry.get_fast_pipeline()
                measurement_ids, ruler_times, seg_times, reid_times = self._run_job_fast_isnet(
                    job=job,
                    fast_pipe=fast_pipe,
                    default_struct_id=default_struct_id,
                    md5_to_id=md5_to_id,
                    t_job_start=t_job_start,
                )
                used_fast_pipeline = True
            except FileNotFoundError as exc:
                logger.warning("FastCoralPipeline weights unavailable (%s); falling back to standard segmenter.", exc)

        # Standard sequential path (birefnet, opencv, opt-in Gemini, or fallback)
        if not used_fast_pipeline:
            segmenter = self.registry.get_segmenter(job.seg_model)

            for idx, (fpath, explicit_code) in enumerate(job.files):
                filename = fpath.name
                self._update_job(
                    job.job_id,
                    current_file=filename,
                    stage="ruler_calibration",
                    timings=_timings_dict(),
                )

                md5_hash = _md5_file(fpath)
                dup_of_id = md5_to_id.get(md5_hash)
                is_dup = 1 if dup_of_id is not None else 0

                # Always load via EXIF-ignoring loader so masks align 1:1 with preview JPEGs
                bgr = load_image_bgr(fpath)
                img_h, img_w = int(bgr.shape[0]), int(bgr.shape[1])

                # 1. Scale calibration
                t0 = time.perf_counter()
                cal = self.registry.calibrate_ruler(bgr, hint_ruler_type=job.ruler_hint)
                ruler_ms = (time.perf_counter() - t0) * 1000.0
                ruler_times.append(ruler_ms)

                # 2. Coral segmentation
                self._update_job(
                    job.job_id,
                    current_file=filename,
                    stage="segmenting",
                    timings=_timings_dict(),
                )
                t0 = time.perf_counter()
                seg_res = segmenter.segment(bgr, exclude_mask=cal.ruler_mask)
                seg_ms = (time.perf_counter() - t0) * 1000.0
                seg_times.append(seg_ms)

                px_per_cm = float(cal.px_per_cm) if cal.px_per_cm is not None and cal.px_per_cm > 0 else None
                ruler_type = cal.ruler_type if px_per_cm is not None else "failed"
                ruler_conf = float(cal.confidence)
                area_px = int(seg_res.area_px)
                area_cm2 = round(area_px / (px_per_cm**2), 4) if px_per_cm is not None else None

                # 3. Optional opt-in Gemini cloud assist (never fails offline batch)
                gemini_json_str: str | None = None
                conditions_list: list[str] = []
                if job.run_gemini:
                    try:
                        gemini = self.registry.get_gemini()
                        g_res = gemini.analyze(bgr)
                        gemini_payload = {
                            "model_name": g_res.model_name,
                            "payload_kb": round(g_res.payload_bytes / 1024.0, 2),
                            "latency_ms": round(g_res.latency_ms, 1),
                            "ruler_type": g_res.ruler_type,
                            "ruler_px_per_cm": g_res.ruler_px_per_cm,
                            "conditions": g_res.conditions,
                            "needs_manual_review": g_res.needs_manual_review,
                            "confidence": g_res.confidence,
                            "notes": g_res.notes,
                        }
                        gemini_json_str = json.dumps(gemini_payload)
                        if g_res.conditions:
                            conditions_list = list(g_res.conditions)
                        if px_per_cm is None and g_res.ruler_px_per_cm and g_res.ruler_px_per_cm > 0:
                            px_per_cm = float(g_res.ruler_px_per_cm)
                            ruler_type = "gemini_fallback"
                            ruler_conf = float(g_res.confidence)
                            area_cm2 = round(area_px / (px_per_cm**2), 4)
                    except Exception as g_exc:
                        logger.warning("Opt-in Gemini assist skipped for %s: %s", filename, g_exc)

                # 4. Insert measurement + persist masks/polygons/crop
                now = utc_now_iso()
                with get_db(db_path) as conn:
                    slot_id: int | None = None
                    if job.is_new_nursery_baseline:
                        code = (explicit_code or _parse_coral_id(filename)).strip().upper()
                        slot_id = get_or_create_active_slot(
                            conn,
                            job.nursery_id,
                            code,
                            structure_id=default_struct_id,
                        )
                    elif explicit_code and explicit_code.strip():
                        slot_id = get_or_create_active_slot(
                            conn,
                            job.nursery_id,
                            explicit_code.strip().upper(),
                            structure_id=default_struct_id,
                        )

                    cur = conn.execute(
                        """
                        INSERT INTO measurements (
                            session_id, nursery_id, slot_id, filename, source_path,
                            md5_hash, is_duplicate, duplicate_of_id,
                            img_width, img_height,
                            ruler_type, px_per_cm, ruler_confidence, is_ruler_manual,
                            seg_model, area_px, area_cm2, is_mask_edited,
                            review_status, conditions_json, notes, gemini_json,
                            ruler_ms, seg_ms, reid_ms, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, 0, 'pending', ?, '', ?, ?, ?, 0.0, ?, ?)
                        """,
                        (
                            job.session_id,
                            job.nursery_id,
                            slot_id,
                            filename,
                            str(fpath),
                            md5_hash,
                            is_dup,
                            dup_of_id,
                            img_w,
                            img_h,
                            ruler_type,
                            px_per_cm,
                            ruler_conf,
                            job.seg_model,
                            area_px,
                            area_cm2,
                            json.dumps(conditions_list),
                            gemini_json_str,
                            round(ruler_ms, 2),
                            round(seg_ms, 2),
                            now,
                            now,
                        ),
                    )
                    measurement_id = int(cur.lastrowid)

                artifacts = persist_measurement_artifacts(
                    measurement_id=measurement_id,
                    bgr=bgr,
                    mask=seg_res.mask,
                    masks_dir=self.settings.masks_dir,
                    crops_dir=self.settings.crops_dir,
                    ruler_mask=cal.ruler_mask,
                    save_auto_copy=True,
                )

                with get_db(db_path) as conn:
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
                measurement_ids.append(measurement_id)

                self._update_job(
                    job.job_id,
                    processed=idx + 1,
                    current_file=filename,
                    stage="measured",
                    timings=_timings_dict(),
                )

        # 5. Optional Re-ID enrollment or auto-matching via pluggable reid_service
        session_next_status = "review"
        reid_service = _try_import_reid_service()
        if measurement_ids and reid_service is not None:
            if job.is_new_nursery_baseline and hasattr(reid_service, "enroll_session_and_train"):
                self._update_job(
                    job.job_id,
                    current_file=None,
                    stage="reid_enrolling",
                    timings=_timings_dict(),
                )
                t0 = time.perf_counter()
                try:
                    if (
                        used_fast_pipeline
                        and job.reid_engine == "winner_lite_89mb"
                        and hasattr(reid_service, "retrain_nursery_adapter")
                    ):
                        # Precomputed embeddings were already upserted during fast_pipe!
                        reid_service.retrain_nursery_adapter(
                            job.nursery_id,
                            engine=job.reid_engine,
                            settings=self.settings,
                        )
                    else:
                        reid_service.enroll_session_and_train(job.session_id)
                except Exception as exc:
                    logger.warning("reid_service enrollment failed: %s", exc)
                reid_total_ms = (time.perf_counter() - t0) * 1000.0
                per_img_reid = reid_total_ms / max(len(measurement_ids), 1)
                if not reid_times:
                    reid_times.extend([per_img_reid] * len(measurement_ids))
                    with get_db(db_path) as conn:
                        conn.execute(
                            "UPDATE measurements SET reid_ms = ? WHERE session_id = ?",
                            (round(per_img_reid, 2), job.session_id),
                        )
            elif (
                not job.is_new_nursery_baseline
                and job.reid_engine != "manual"
                and hasattr(reid_service, "auto_match_session")
            ):
                self._update_job(
                    job.job_id,
                    current_file=None,
                    stage="reid_matching",
                    timings=_timings_dict(),
                )
                t0 = time.perf_counter()
                try:
                    reid_service.auto_match_session(job.session_id, engine=job.reid_engine)
                    session_next_status = "matching"
                except Exception as exc:
                    logger.warning("reid_service.auto_match_session failed: %s", exc)
                reid_total_ms = (time.perf_counter() - t0) * 1000.0
                per_img_reid = reid_total_ms / max(len(measurement_ids), 1)
                if not reid_times:
                    reid_times.extend([per_img_reid] * len(measurement_ids))
                    with get_db(db_path) as conn:
                        conn.execute(
                            "UPDATE measurements SET reid_ms = ? WHERE session_id = ?",
                            (round(per_img_reid, 2), job.session_id),
                        )

        with get_db(db_path) as conn:
            conn.execute(
                "UPDATE monitoring_sessions SET status = ? WHERE id = ?",
                (session_next_status, job.session_id),
            )

        self._update_job(
            job.job_id,
            status="completed",
            processed=len(job.files),
            current_file=None,
            stage="completed",
            timings=_timings_dict(),
        )
