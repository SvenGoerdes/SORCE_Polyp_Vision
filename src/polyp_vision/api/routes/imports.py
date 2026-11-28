"""Folder scanning, multipart uploads, and batch processing job routes."""

from __future__ import annotations

import collections
import datetime as dt
import re
import uuid
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import Response, StreamingResponse
from PIL import Image

from polyp_vision.api.config import Settings, get_settings
from polyp_vision.api.db import get_db
from polyp_vision.api.jobs import BatchJobManager
from polyp_vision.api.mask_io import encode_preview_jpeg
from polyp_vision.api.schemas import (
    BatchJobCreateResponse,
    BatchJobRequest,
    JobStatusResponse,
    ScannedFileItem,
    ScanRequest,
    ScanResponse,
)
from polyp_vision.dataset import FOLDER_DATE_MAP, _md5_file, _parse_coral_id

router = APIRouter(prefix="/api", tags=["imports"])

SUPPORTED_IMAGE_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"})

_MONTH_MAP: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}


def _get_settings(request: Request) -> Settings:
    return getattr(request.app.state, "settings", None) or get_settings()


def _get_job_manager(request: Request) -> BatchJobManager:
    jm = getattr(request.app.state, "job_manager", None)
    if jm is None:
        raise HTTPException(status_code=500, detail="BatchJobManager not initialized on app")
    return jm


def validate_path_within_allowed_roots(
    raw_path: str,
    settings: Settings,
    *,
    must_be_dir: bool = False,
    must_be_file: bool = False,
    must_exist: bool = True,
) -> Path:
    """Strictly canonicalize a user-supplied path against configured allowed roots.

    Rejects ``..`` traversal components and any resolved path outside ``allowed_roots`` with HTTP 400.
    """
    if not raw_path or "\x00" in raw_path:
        raise HTTPException(status_code=400, detail="Invalid empty or null path.")

    p = Path(raw_path)
    if ".." in p.parts:
        raise HTTPException(status_code=400, detail="Path traversal ('..') is not allowed.")

    candidate = p.expanduser()
    if not candidate.is_absolute():
        candidate = settings.resolved_repo_root / candidate

    try:
        resolved = candidate.resolve()
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Could not resolve path: {exc}") from exc

    allowed_roots = settings.get_allowed_roots()
    if not any(resolved.is_relative_to(root) for root in allowed_roots):
        raise HTTPException(
            status_code=400,
            detail=f"Path '{raw_path}' is outside allowed roots.",
        )

    if must_exist and not resolved.exists():
        raise HTTPException(status_code=400, detail=f"Path does not exist: {raw_path}")
    if must_be_dir and not resolved.is_dir():
        raise HTTPException(status_code=400, detail=f"Path is not a directory: {raw_path}")
    if must_be_file and not resolved.is_file():
        raise HTTPException(status_code=400, detail=f"Path is not a file: {raw_path}")
    return resolved


def _infer_date_from_folder_name(folder: Path) -> str | None:
    name = folder.name.strip()
    if name in FOLDER_DATE_MAP:
        return FOLDER_DATE_MAP[name]

    # Match explicit ISO date YYYY-MM-DD or YYYY_MM_DD
    iso_m = re.search(r"(\d{4})[-_](\d{2})[-_](\d{2})", name)
    if iso_m:
        try:
            d = dt.date(int(iso_m.group(1)), int(iso_m.group(2)), int(iso_m.group(3)))
            return d.isoformat()
        except ValueError:
            pass

    # Match "Month YYYY" (e.g. "5. March 2026", "Nov 2025")
    mon_m = re.search(
        r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(\d{4})\b",
        name,
        re.IGNORECASE,
    )
    if mon_m:
        month = _MONTH_MAP.get(mon_m.group(1).lower())
        year = int(mon_m.group(2))
        if month:
            return dt.date(year, month, 1).isoformat()

    return None


def _extract_exif_date(img_path: Path) -> str | None:
    """Extract YYYY-MM-DD capture date from EXIF ExifIFD DateTimeOriginal or IFD0 DateTime."""
    try:
        with Image.open(img_path) as im:
            exif = im.getexif()
            if not exif:
                return None
            raw_dt: str | None = None
            try:
                ifd = exif.get_ifd(0x8769)
                if ifd:
                    raw_dt = ifd.get(36867) or ifd.get(36868)
            except Exception:
                pass
            if not raw_dt:
                raw_dt = exif.get(36867) or exif.get(36868) or exif.get(306)
            if not raw_dt:
                return None
            s = str(raw_dt).strip()
            m = re.match(r"(\d{4})[:\-](\d{2})[:\-](\d{2})", s)
            if m:
                d = dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
                return d.isoformat()
    except Exception:
        return None
    return None


def _build_scan_response(
    folder: Path,
    image_paths: list[Path],
    settings: Settings,
    nursery_id: int | None = None,
) -> ScanResponse:
    """Compute MD5 hashes, EXIF dates, coral IDs, and DB + intra-batch duplicate flags."""
    existing_by_md5: dict[str, str] = {}
    with get_db(settings.db_path) as conn:
        if nursery_id is not None:
            rows = conn.execute(
                """
                SELECT m.md5_hash, m.filename, s.dive_date
                FROM measurements m
                JOIN monitoring_sessions s ON s.id = m.session_id
                WHERE m.nursery_id = ?
                ORDER BY m.id ASC
                """,
                (nursery_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT m.md5_hash, m.filename, s.dive_date
                FROM measurements m
                JOIN monitoring_sessions s ON s.id = m.session_id
                ORDER BY m.id ASC
                """
            ).fetchall()
        for r in rows:
            existing_by_md5.setdefault(str(r["md5_hash"]), f"{r['dive_date']} ({r['filename']})")

    seen_in_batch: dict[str, str] = {}
    scanned_items: list[ScannedFileItem] = []
    exif_dates: list[str] = []

    for img_path in image_paths:
        digest = _md5_file(img_path)
        exif_date = _extract_exif_date(img_path)
        if exif_date:
            exif_dates.append(exif_date)

        is_dup = False
        dup_of: str | None = None
        if digest in existing_by_md5:
            is_dup = True
            dup_of = existing_by_md5[digest]
        elif digest in seen_in_batch:
            is_dup = True
            dup_of = f"batch ({seen_in_batch[digest]})"
        else:
            seen_in_batch[digest] = img_path.name

        scanned_items.append(
            ScannedFileItem(
                filename=img_path.name,
                source_path=str(img_path),
                inferred_coral_code=_parse_coral_id(img_path.name),
                exif_date=exif_date,
                md5_hash=digest,
                file_size_bytes=img_path.stat().st_size,
                is_duplicate=is_dup,
                duplicate_of=dup_of,
                thumbnail_url=f"/api/imports/thumbnail?path={quote(str(img_path), safe='')}&max_side=120",
            )
        )

    inferred_date = _infer_date_from_folder_name(folder)
    if inferred_date is None and exif_dates:
        inferred_date = collections.Counter(exif_dates).most_common(1)[0][0]

    return ScanResponse(
        folder_path=str(folder),
        inferred_date=inferred_date,
        today_date=dt.date.today().isoformat(),
        files=scanned_items,
    )


@router.get("/imports/thumbnail")
def get_import_thumbnail(
    request: Request,
    path: str = Query(..., description="Canonical or workspace-relative path to a staged coral photo"),
    max_side: int = Query(default=120, ge=16, le=1440),
) -> Response:
    """Return a fast EXIF-stripped JPEG thumbnail for a staged photo inside allowed roots."""
    settings = _get_settings(request)
    img_path = validate_path_within_allowed_roots(
        path,
        settings,
        must_be_file=True,
        must_exist=True,
    )
    if img_path.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported image file: {img_path.name}")

    try:
        jpeg_bytes, _, _ = encode_preview_jpeg(img_path, max_side=max_side, jpeg_quality=82)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return Response(
        content=jpeg_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@router.post("/imports/scan", response_model=ScanResponse)
def scan_folder(req: ScanRequest, request: Request) -> ScanResponse:
    """Scan a local folder inside allowed roots, infer date/coral IDs, and flag MD5 duplicates."""
    settings = _get_settings(request)
    folder = validate_path_within_allowed_roots(
        req.folder_path,
        settings,
        must_be_dir=True,
        must_exist=True,
    )

    image_paths = sorted(
        [
            p
            for p in folder.iterdir()
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
        ],
        key=lambda p: p.name.lower(),
    )
    return _build_scan_response(folder, image_paths, settings, nursery_id=req.nursery_id)


@router.post("/imports/upload", response_model=ScanResponse)
async def upload_photos(
    request: Request,
    files: list[UploadFile] = File(...),
    nursery_id: int | None = Form(default=None),
) -> ScanResponse:
    """Upload multipart coral photos into POLYP_DATA_DIR/uploads/<uuid>/ and return scan manifest."""
    if not files:
        raise HTTPException(status_code=400, detail="At least one photo file must be uploaded.")

    settings = _get_settings(request)
    settings.ensure_dirs()
    batch_dir = (settings.uploads_dir / uuid.uuid4().hex).resolve()
    batch_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    used_names: set[str] = set()

    for idx, upload in enumerate(files):
        raw_name = Path(upload.filename or f"photo_{idx + 1}.jpg").name
        safe_name = re.sub(r"[^A-Za-z0-9._ \-()]+", "_", raw_name).strip()
        if not safe_name or safe_name in (".", ".."):
            safe_name = f"photo_{idx + 1}.jpg"
        stem = Path(safe_name).stem
        orig_ext = Path(safe_name).suffix or ".jpg"
        if orig_ext.lower() not in SUPPORTED_IMAGE_EXTS:
            raise HTTPException(status_code=400, detail=f"Unsupported image extension: {raw_name}")

        candidate_name = f"{stem}{orig_ext}"
        counter = 1
        while candidate_name.lower() in used_names:
            candidate_name = f"{stem}_{counter}{orig_ext}"
            counter += 1
        used_names.add(candidate_name.lower())

        dest = batch_dir / candidate_name
        content = await upload.read()
        dest.write_bytes(content)
        saved_paths.append(dest)

    saved_paths.sort(key=lambda p: p.name.lower())
    return _build_scan_response(batch_dir, saved_paths, settings, nursery_id=nursery_id)


@router.post("/jobs/batch", response_model=BatchJobCreateResponse, status_code=202)
def create_batch_job(req: BatchJobRequest, request: Request) -> BatchJobCreateResponse:
    """Validate batch inputs and enqueue a single-worker offline measurement + Re-ID job."""
    settings = _get_settings(request)
    job_manager = _get_job_manager(request)

    if not req.files:
        raise HTTPException(status_code=400, detail="files list must not be empty.")

    validated_files: list[tuple[Path, str | None]] = []
    for item in req.files:
        fpath = validate_path_within_allowed_roots(
            item.source_path,
            settings,
            must_be_file=True,
            must_exist=True,
        )
        validated_files.append((fpath, item.coral_code))

    try:
        job_id, session_id, total = job_manager.submit_batch_job(req, validated_files)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return BatchJobCreateResponse(
        job_id=job_id,
        session_id=session_id,
        status="queued",
        total=total,
    )


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
def get_job_status(job_id: str, request: Request) -> JobStatusResponse:
    """Return current progress and step timings for a batch job."""
    job_manager = _get_job_manager(request)
    status = job_manager.get_job_status(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    return status


@router.get("/jobs/{job_id}/events")
async def stream_job_events(job_id: str, request: Request) -> StreamingResponse:
    """Stream Server-Sent Events (`event: progress`) for a batch job until terminal state."""
    job_manager = _get_job_manager(request)
    if job_manager.get_job_status(job_id) is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")

    return StreamingResponse(
        job_manager.stream_job_events(job_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
