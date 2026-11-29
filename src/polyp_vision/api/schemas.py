"""Shared Pydantic v2 schemas strictly matching `.docs/api_contract.md`."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

HEALTH_CONDITIONS: tuple[str, ...] = (
    "alive_healthy",
    "dead",
    "missing_or_dislodged",
    "bleached",
    "partially_bleached",
    "diseased",
    "damaged",
    "partial_mortality",
    "uncertain",
)

HealthCondition = Literal[
    "alive_healthy",
    "dead",
    "missing_or_dislodged",
    "bleached",
    "partially_bleached",
    "diseased",
    "damaged",
    "partial_mortality",
    "uncertain",
]

ReviewStatus = Literal["pending", "accepted", "flagged", "excluded"]
RulerType = Literal[
    "auto",
    "blue_slate",
    "tank_banger",
    "grid_slate",
    "manual_two_point",
    "gemini_fallback",
    "failed",
]
SegModel = Literal["isnet", "birefnet", "opencv"]
ReidEngine = Literal["winner_lite_89mb", "dual_202mb", "manual"]
TriageDecision = Literal[
    "accept",
    "flag_recheck",
    "urgent_dive_inspect",
    "replant_candidate",
    "recalibrate_ruler",
]
JobStatus = Literal["queued", "running", "completed", "failed"]


# ---------------------------------------------------------------------------
# System & Model Status
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    status: str = "ok"
    offline_ready: bool
    gemini_configured: bool
    gradium_configured: bool = False
    chdb_available: bool
    slm_engine: str
    slm_online: bool
    data_dir: str
    version: str


class ModelStatusItem(BaseModel):
    available: bool
    size_mb: float
    device: str
    note: str


class ModelsStatusResponse(BaseModel):
    ruler: ModelStatusItem
    isnet: ModelStatusItem
    birefnet: ModelStatusItem
    sam2: ModelStatusItem
    dinov2_reid: ModelStatusItem
    gemini: ModelStatusItem
    chdb: ModelStatusItem
    slm: ModelStatusItem


# ---------------------------------------------------------------------------
# Imports, Scanning & Batch Jobs
# ---------------------------------------------------------------------------


class ScanRequest(BaseModel):
    folder_path: str
    nursery_id: int | None = None


class ScannedFileItem(BaseModel):
    filename: str
    source_path: str
    inferred_coral_code: str
    exif_date: str | None = None
    md5_hash: str
    file_size_bytes: int
    is_duplicate: bool = False
    duplicate_of: str | None = None
    thumbnail_url: str | None = None


class ScanResponse(BaseModel):
    folder_path: str
    inferred_date: str | None = None
    today_date: str
    files: list[ScannedFileItem]


class BatchFileInput(BaseModel):
    source_path: str
    coral_code: str | None = None


class BatchJobRequest(BaseModel):
    nursery_id: int
    is_new_nursery_baseline: bool = False
    dive_date: str
    source_folder: str = ""
    seg_model: SegModel = "isnet"
    ruler_hint: RulerType = "auto"
    reid_engine: ReidEngine = "winner_lite_89mb"
    run_gemini: bool = False
    skip_duplicates: bool = False
    files: list[BatchFileInput] = Field(default_factory=list)


class BatchJobCreateResponse(BaseModel):
    job_id: str
    session_id: int
    status: JobStatus
    total: int


class JobTimingsMs(BaseModel):
    avg_ruler: float = 0.0
    avg_seg: float = 0.0
    avg_reid: float = 0.0
    total_elapsed: float = 0.0


class JobStatusResponse(BaseModel):
    job_id: str
    job_type: str = "batch_measure_and_match"
    session_id: int | None = None
    status: JobStatus
    total: int
    processed: int
    current_file: str | None = None
    stage: str = "queued"
    timings_ms: JobTimingsMs = Field(default_factory=JobTimingsMs)
    error: str | None = None


# ---------------------------------------------------------------------------
# Shared Domain Schemas (usable by sibling backend route modules)
# ---------------------------------------------------------------------------


class PolygonsData(BaseModel):
    outer: list[list[list[float]]] = Field(default_factory=list)
    holes: list[list[list[float]]] = Field(default_factory=list)


class PreviousMeasurementSummary(BaseModel):
    id: int
    dive_date: str
    area_cm2: float | None = None
    growth_pct: float | None = None
    conditions: list[str] = Field(default_factory=list)
    image_url: str
    crop_url: str


class MeasurementSummary(BaseModel):
    id: int
    session_id: int
    dive_date: str
    slot_id: int | None = None
    slot_code: str | None = None
    replant_cycle: int | None = None
    filename: str
    area_cm2: float | None = None
    area_px: int
    px_per_cm: float | None = None
    ruler_type: str
    ruler_confidence: float
    is_ruler_manual: bool
    is_mask_edited: bool
    is_duplicate: bool
    review_status: ReviewStatus
    conditions: list[str] = Field(default_factory=list)
    thumbnail_url: str
    crop_url: str


class MeasurementDetail(MeasurementSummary):
    img_width: int
    img_height: int
    seg_model: str
    polygons: PolygonsData = Field(default_factory=PolygonsData)
    notes: str = ""
    gemini_result: dict[str, Any] | None = None
    triage_result: dict[str, Any] | None = None
    previous_measurement: PreviousMeasurementSummary | None = None
