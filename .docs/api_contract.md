# SORCE Polyp Vision — Unified Local API Contract (v1)

> Single source of truth for all backend (`src/polyp_vision/api/`) and frontend (`frontend/src/`) workers.
> All endpoints bind to loopback `127.0.0.1:<ephemeral_port>`. When `POLYP_API_TOKEN` is set in env, mutating requests (`POST`/`PATCH`/`DELETE`) accept `X-Polyp-Token: <token>` (disabled by default in browser dev mode when unset).

---

## 1. Shared Domain Enums & Constants

- **Kara's 9 Multi-Label Health Conditions (`conditions: string[]`):**
  - `alive_healthy`
  - `dead`
  - `missing_or_dislodged`
  - `bleached`
  - `partially_bleached`
  - `diseased`
  - `damaged`
  - `partial_mortality`
  - `uncertain`
- **Review Status (`review_status`):** `pending` | `accepted` | `flagged` | `excluded`
- **Ruler Types (`ruler_type`):** `auto` | `blue_slate` | `tank_banger` | `grid_slate` | `manual_two_point` | `gemini_fallback` | `failed`
- **Segmentation Models (`seg_model`):** `isnet` *(default: `isnet-general-use` ONNX)* | `birefnet` *(`birefnet-general-lite` ONNX)* | `opencv` *(fast test/fallback)*
- **Re-ID Engines (`reid_engine`):** `winner_lite_89mb` *(default: `Single-89MB Winner-Lite`)* | `dual_202mb` | `manual`
- **SLM Triage Decisions (`decision`):** `accept` | `flag_recheck` | `urgent_dive_inspect` | `replant_candidate` | `recalibrate_ruler`

---

## 2. System, Health & Demo Seed

### `GET /api/health`
```json
{
  "status": "ok",
  "offline_ready": true,
  "gemini_configured": true,
  "chdb_available": true,
  "slm_engine": "ollama:sorce-coral-triage",
  "slm_online": false,
  "data_dir": "/abs/path/.polyp_vision_data",
  "version": "0.1.0"
}
```

### `GET /api/models/status`
Returns local weight readiness for `ruler`, `isnet`, `birefnet`, `sam2`, `dinov2_reid`, `gemini`, `chdb`, `slm` with `{available: bool, size_mb: float, device: string, note: string}`.

### `POST /api/demo/seed`
Seeds 100% real SORCE data from `Data/` (`1. May 2025`, `2. July 2025`, `3. September 2025`, `4. November 2025` — intentionally leaving `5. March 2026` unimported for live drop & auto-match!) into one real nursery `"SORCE Nursery — Rope A"`, computes real ISNet masks, ruler calibrations, FP16 DINOv2 embeddings, and trains the `<1 MB` per-nursery `CosineMetricHead`.
Query param optional: `?fast=true` (uses precomputed masks/fast mode for unit tests; default `false` uses real ISNet + DINOv2).
Response `200`:
```json
{
  "nursery_id": 1,
  "nursery_name": "SORCE Nursery — Rope A",
  "sessions_seeded": 4,
  "measurements_seeded": 51,
  "enrolled_corals": 13,
  "reid_ready": true,
  "unimported_demo_folder": "Data/5. March 2026"
}
```

### `POST /api/demo/reset`
Wipes local runtime DB + cached masks/crops/adapters cleanly (NEVER touches `Data/` or `models/`). Returns `{"status": "reset"}`.

---

## 3. Nurseries & Coral Slots (`routes/nursery.py`)

### `GET /api/nurseries`
Returns list of nurseries:
```json
[
  {
    "id": 1,
    "name": "SORCE Nursery — Rope A",
    "site": "Lombok — Sunken Dawa",
    "notes": "",
    "enrolled_corals": 13,
    "sessions_count": 4,
    "reid_ready": true,
    "reid_last_trained_at": "2026-11-28T20:00:00Z",
    "created_at": "2026-11-28T20:00:00Z"
  }
]
```

### `POST /api/nurseries`
Body: `{"name": "Sunken Dawa — Rope B", "site": "Lombok", "structure_name": "Rope B", "default_species": "Acropora millepora", "notes": ""}`
Returns `201` with created Nursery object.

### `GET /api/nurseries/{nursery_id}/slots`
Returns all `coral_slots` (active + historical replant cycles) with latest measurement summary:
```json
[
  {
    "id": 1,
    "nursery_id": 1,
    "structure_id": 1,
    "structure_name": "Rope A",
    "slot_code": "B1",
    "replant_cycle": 1,
    "fragment_uid": "N1-RopeA-B1-C1",
    "species": "Acropora sp.",
    "status": "active",
    "latest_measurement_id": 42,
    "latest_date": "2025-11-01",
    "latest_area_cm2": 44.8,
    "latest_conditions": ["alive_healthy"],
    "latest_review_status": "accepted"
  }
]
```

### `PATCH /api/slots/{slot_id}`
Body: `{"species": "Acropora tenuis", "status": "active", "slot_code": "B1"}` -> returns updated slot.

### `POST /api/slots/{slot_id}/replant`
Body: `{"species": "Acropora millepora", "notes": "Outplanted previous fragment; replanted fresh frag", "replant_date": "2026-03-01"}`
Marks prior active slot cycle as `replanted` (preserving ALL historical measurements!) and creates a new `coral_slots` row with `replant_cycle = old + 1`. Returns the new slot.

---

## 4. Import, Scan & Batch Processing (`routes/imports.py`)

### `POST /api/imports/scan`
Body: `{"folder_path": "Data/5. March 2026", "nursery_id": 1}`
Strictly canonicalizes `folder_path` against allowed roots (workspace root + `Data/` + app upload dir — rejects `..` path traversal with `400`).
Returns:
```json
{
  "folder_path": "/abs/path/Data/5. March 2026",
  "inferred_date": "2026-03-01",
  "today_date": "2026-11-28",
  "files": [
    {
      "filename": "B1 2026.JPG",
      "source_path": "/abs/path/Data/5. March 2026/B1 2026.JPG",
      "inferred_coral_code": "B1",
      "exif_date": "2026-03-01",
      "md5_hash": "abc123...",
      "file_size_bytes": 3120400,
      "is_duplicate": false,
      "duplicate_of": null
    }
  ]
}
```

### `POST /api/imports/upload`
Multipart form upload (`files: list[UploadFile]`, optional `nursery_id: int`). Saves into `.polyp_vision_data/uploads/<batch_uuid>/`, computes MD5 & EXIF date, checks duplicates against DB, returns same schema as `/api/imports/scan`.

### `POST /api/jobs/batch`
Launches a background single-worker CPU/MPS batch job (ruler -> segmentation -> area -> crop/polygons -> optional Re-ID auto-match if existing nursery & `reid_engine != "manual"`).
Body:
```json
{
  "nursery_id": 1,
  "is_new_nursery_baseline": false,
  "dive_date": "2026-11-28",
  "source_folder": "/abs/path/Data/5. March 2026",
  "seg_model": "isnet",
  "ruler_hint": "auto",
  "reid_engine": "winner_lite_89mb",
  "run_gemini": false,
  "skip_duplicates": false,
  "files": [
    {"source_path": "/abs/path/img1.JPG", "coral_code": null}
  ]
}
```
Response `202`: `{"job_id": "uuid", "session_id": 5, "status": "queued", "total": 13}`.

### `GET /api/jobs/{job_id}`
```json
{
  "job_id": "uuid",
  "job_type": "batch_measure_and_match",
  "session_id": 5,
  "status": "running",
  "total": 13,
  "processed": 7,
  "current_file": "C3 2026.JPG",
  "stage": "reid_matching",
  "timings_ms": {"avg_ruler": 32.1, "avg_seg": 410.0, "avg_reid": 145.0, "total_elapsed": 4820.0},
  "error": null
}
```

### `GET /api/jobs/{job_id}/events`
Server-Sent Events (`text/event-stream`), emitting `event: progress` with the exact same JSON payload as `GET /api/jobs/{job_id}` until `status` is `completed` or `failed`.

---

## 5. Offline Coral Re-ID & Match Review (`routes/reid.py`)

### `POST /api/sessions/{session_id}/auto-match`
Optional body: `{"reid_engine": "winner_lite_89mb"}`.
Runs (or re-runs) `CoralMatcher` (`Single-89MB Winner-Lite` default via `src/polyp_vision/reid.py`) against the nursery's enrolled embeddings + `<1 MB` `CosineMetricHead` + Hungarian 1:1 + Open-Set check. Persists `measurement_match_proposals`. Returns same payload as `GET /api/sessions/{session_id}/matches`.

### `GET /api/sessions/{session_id}/matches`
```json
{
  "session_id": 5,
  "nursery_id": 1,
  "dive_date": "2026-11-28",
  "reid_engine": "winner_lite_89mb",
  "summary": {"total": 13, "high_confidence": 8, "needs_check": 4, "possible_new": 1, "confirmed": 0},
  "proposals": [
    {
      "measurement_id": 52,
      "filename": "B1 2026.JPG",
      "new_area_cm2": 52.4,
      "new_image_url": "/api/measurements/52/image?max_side=640",
      "new_crop_url": "/api/measurements/52/crop.jpg",
      "suggested_slot_id": 1,
      "suggested_slot_code": "B1",
      "confidence": 0.91,
      "confidence_tier": "high",
      "is_possible_new": false,
      "reference_measurement_id": 40,
      "reference_date": "2025-11-01",
      "reference_area_cm2": 44.8,
      "growth_pct": 16.96,
      "reference_image_url": "/api/measurements/40/image?max_side=640",
      "reference_crop_url": "/api/measurements/40/crop.jpg",
      "candidates": [
        {
          "slot_id": 1,
          "slot_code": "B1",
          "score": 0.91,
          "reference_measurement_id": 40,
          "reference_crop_url": "/api/measurements/40/crop.jpg",
          "reference_area_cm2": 44.8
        }
      ],
      "confirmed_slot_id": null,
      "resolution_action": null
    }
  ]
}
```

### `POST /api/sessions/{session_id}/matches/confirm`
Bulk confirms match assignments, handles 1:1 swaps, creates new coral slots or replant cycles, saves FP16 embeddings, and refreshes `<1 MB` `CosineMetricHead` locally (<3s CPU).
Body:
```json
{
  "assignments": [
    {"measurement_id": 52, "action": "match", "slot_id": 1},
    {"measurement_id": 55, "action": "new_coral", "new_slot_code": "G1", "species": "Acropora sp."},
    {"measurement_id": 56, "action": "replant", "slot_id": 3, "species": "Acropora sp."}
  ],
  "retrain_adapter": true
}
```
Response `200`: `{"confirmed_count": 13, "new_slots_created": 1, "replants_created": 1, "retrained": true, "retrain_ms": 1420.0}`.

### `POST /api/nurseries/{nursery_id}/reid/retrain`
Explicitly retrains the nursery's `<1 MB` `CosineMetricHead` offline. Returns `{"nursery_id": 1, "n_samples": 51, "n_classes": 13, "retrain_ms": 1380.0, "status": "ok"}`.

---

## 6. Interactive Review, SAM 2.1, Ruler, SLM Triage & Gemini (`routes/measurements.py`)

### `GET /api/measurements`
Query params: `nursery_id`, `session_id`, `slot_id`, `review_status`, `condition`, `include_duplicates` (default `true`).
Returns array of `MeasurementSummary` (id, session_id, dive_date, slot_id, slot_code, replant_cycle, filename, area_cm2, area_px, px_per_cm, ruler_type, ruler_confidence, is_ruler_manual, is_mask_edited, is_duplicate, review_status, conditions, thumbnail_url, crop_url).

### `GET /api/measurements/{id}`
Full `MeasurementDetail`: all summary fields + `img_width`, `img_height`, `seg_model`, `polygons` (`{"outer": [[[x,y],...]], "holes": [[[x,y],...]]}` in native image pixel coordinates), `notes`, `gemini_result` (nullable dict), `triage_result` (nullable dict), `previous_measurement` (nullable `{id, dive_date, area_cm2, growth_pct, conditions, image_url, crop_url}` for instant Previous-Dive Split Comparison!).

### `GET /api/measurements/{id}/previous`
Explicit previous-dive measurement for the same coral slot (or `null` if baseline).

### `GET /api/measurements/{id}/image?max_side=1440`
EXIF-stripped JPEG rendered via `load_image_bgr()` so browser canvas coordinates align 1:1 with backend masks.

### `GET /api/measurements/{id}/mask.png`
Binary/alpha PNG mask in native coordinates.

### `GET /api/measurements/{id}/crop.jpg`
Neutral-gray masked coral crop thumbnail for clean side-by-side Match Review & Previous-Dive comparison.

### `POST /api/measurements/{id}/refine-mask`
Body: `{"points": [{"x": 512.0, "y": 380.0, "label": 1}, {"x": 450.0, "y": 410.0, "label": 0}], "reset_to_auto": false}`
Runs real local `SAM2PromptedSegmenter.segment_from_points` (or restores auto mask when `reset_to_auto=true`), updates mask PNG, polygons, `area_px`, `area_cm2`, `is_mask_edited`, crop JPG. Returns updated `MeasurementDetail`.

### `POST /api/measurements/{id}/calibrate-ruler`
Body: `{"mode": "manual_two_point", "p1": [120.0, 80.0], "p2": [1420.0, 82.0], "known_cm": 5.0}` OR `{"mode": "auto", "ruler_hint": "blue_slate"}`.
Instantly recomputes `px_per_cm` and `area_cm2` without re-running segmentation. Returns updated `MeasurementDetail`.

### `PATCH /api/measurements/{id}/review`
Body: `{"review_status": "accepted", "conditions": ["partially_bleached", "damaged"], "notes": "Pale upper tips", "slot_id": 3}` (all fields optional). Returns updated `MeasurementDetail`.

### `POST /api/measurements/{id}/triage`
Runs **Offline Distil Labs `Qwen3-4B` Decision SLM** (via Ollama or deterministic offline fallback) strictly on numeric measurements + optional `field_note` (never requires a note!).
Optional body: `{"field_note": "..."}`.
Returns:
```json
{
  "engine": "ollama:sorce-coral-triage",
  "decision": "recalibrate_ruler",
  "priority": "high",
  "conditions": ["uncertain"],
  "reason": "Area dropped -35% alongside nursery median -31% with moderate ruler confidence — likely calibration error.",
  "latency_ms": 420.0
}
```

### `POST /api/measurements/{id}/gemini-assist`
Strictly opt-in **Google Gemini 4 Carbon** call (`~87 KB` compressed JPEG, retry + timeout). Returns `503` with clear actionable offline message when `GEMINI_API_KEY` is missing or network unreachable.
Returns `200`:
```json
{
  "model_name": "gemini-4-carbon",
  "payload_kb": 86.8,
  "latency_ms": 3200.0,
  "ruler_type": "grid_slate",
  "ruler_px_per_cm": 412.6,
  "conditions": ["partially_bleached"],
  "needs_manual_review": false,
  "confidence": 0.94,
  "notes": "Mild paleness on upper branch tips; 15cm grid slate clearly legible."
}
```

---

## 7. Analytics (`chDB`), Dive Brief & Export (`routes/analytics.py`, `routes/exports.py`)

### `GET /api/analytics/overview`
Query params: `nursery_id`, `structure_id`, `species`, `include_duplicates` (default `false`).
Refreshes local Parquet snapshot and queries embedded **ClickHouse `chDB`** (with automatic identical-schema SQLite fallback).
Returns:
```json
{
  "engine": "chdb",
  "kpis": {
    "active_fragments": 13,
    "survival_pct": 92.3,
    "mean_growth_cm2_per_month": 4.8,
    "health_alerts": 2,
    "reviewed_count": 11,
    "total_measurements": 51
  },
  "dates": ["2025-05-01", "2025-07-01", "2025-09-01", "2025-11-01"],
  "series": [
    {
      "slot_id": 1,
      "series_label": "B1#1",
      "slot_code": "B1",
      "replant_cycle": 1,
      "structure_name": "Rope A",
      "species": "Acropora sp.",
      "points": [
        {"date": "2025-05-01", "area_cm2": 24.1, "measurement_id": 1, "conditions": ["alive_healthy"], "is_anomaly": false}
      ]
    }
  ],
  "survival_matrix": [
    {
      "slot_id": 1,
      "structure_name": "Rope A",
      "slot_code": "B1",
      "replant_cycle": 1,
      "status": "active",
      "latest_area_cm2": 44.8,
      "growth_pct": 85.9,
      "conditions": ["alive_healthy"],
      "health_severity": "healthy",
      "latest_measurement_id": 40
    }
  ],
  "anomalies": [
    {
      "type": "calibration_dip",
      "severity": "warning",
      "date": "2025-09-01",
      "slot_code": "B2",
      "measurement_id": 28,
      "delta_pct": -28.4,
      "message": "Systematic -28.4% drop in Sep 2025 across multiple corals — inspect ruler calibration."
    }
  ]
}
```

### `POST /api/analytics/brief`
Body: `{"nursery_id": 1}` (optional). Runs **Offline Distil Labs `Qwen3-4B` SLM** (via Ollama or deterministic offline fallback) on the `chDB` overview summary. Works 100% offline.
Returns:
```json
{
  "engine": "ollama:sorce-coral-triage",
  "headline": "Rope A shows strong +18.4% net growth; verify Sep 2025 ruler calibration",
  "alert_level": "elevated",
  "action_items": [
    {"priority": "high", "slot_codes": ["B2", "D4"], "action": "Verify Sep 2025 ruler calibration before export", "rationale": "Systematic dip across session suggests scale offset rather than mortality."}
  ],
  "summary": "...",
  "latency_ms": 680.0
}
```

### `GET /api/exports/preview`
Query params: `nursery_id`, `accepted_only` (default `false`), `exclude_duplicates` (default `true`).
Returns JSON preview of Sheet 1 (`CPCe Growth Matrix`), Sheet 2 (`Health & Audit Log`), and Sheet 3 (`Growth Summary`) for `ExportView.tsx`!

### `GET /api/exports/cpce.xlsx`
Same query params -> streams downloadable `.xlsx` workbook whose Sheet 1 round-trips cleanly through `polyp_vision.dataset.load_ground_truth_excel()`.

### `GET /api/exports/longitudinal.csv`
Same query params -> streams tidy long-format CSV.
