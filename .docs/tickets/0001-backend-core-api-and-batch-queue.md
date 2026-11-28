---
id: "0001"
title: "Backend Core: FastAPI Sidecar, SQLite Store, Model Registry & Batch Queue"
status: done
priority: high
branch: "feat/fullstack-polyp-vision"
depends_on: []
tags: [backend, pipeline, offline, api]
---

# 0001 — Backend Core: FastAPI Sidecar, SQLite Store, Model Registry & Batch Queue

## Goal

Build the local offline-first FastAPI backend (`src/polyp_vision/api/`) wrapping our validated `ruler.py` and `segmenters.py` pipeline with SQLite (WAL) persistence, EXIF-safe image/mask serving, folder scanning with MD5 duplicate detection, and a single-worker CPU batch queue with SSE progress streaming.

## Context & References

- Architecture & contracts: [`.docs/architecture.md`](../architecture.md), [`.docs/decisions.md`](../decisions.md) (`ADR-001`, `ADR-002`, `ADR-004`)
- Existing modules: `src/polyp_vision/dataset.py`, `src/polyp_vision/ruler.py`, `src/polyp_vision/segmenters.py`
- Offline constraint: Must run 100% offline on CPU with zero API keys and bind only to `127.0.0.1` on a configurable/ephemeral port.

## Scope

**In scope:**
- Add `fastapi`, `uvicorn[standard]`, `python-multipart`, `pydantic-settings`, `pytest`, `httpx` to `pyproject.toml`.
- Implement `src/polyp_vision/api/{__init__,main,config,schemas,db,models,jobs,mask_io}.py` and `routes/{health,imports}.py`.
- SQLite WAL schema covering `nurseries`, `structures`, `coral_slots` (with `replant_cycle` & `fragment_uid`), `monitoring_sessions`, `measurements`, and `jobs`.
- Thread-safe lazy singleton `ModelRegistry` (`ruler`, `isnet` default, `birefnet`, `opencv`, `sam2`, optional `gemini`).
- `mask_io.py`: persist full-res mask PNGs, serialize `cv2.findContours(RETR_CCOMP)` outer+hole polygons, and serve EXIF-stripped JPEG previews via `load_image_bgr()`.
- Endpoints: `GET /api/health`, `GET /api/models/status`, `POST /api/imports/scan`, `POST /api/imports/upload`, `POST /api/jobs/batch`, `GET /api/jobs/{job_id}`, `GET /api/jobs/{job_id}/events` (SSE).
- Add `.polyp_vision_data/` to `.gitignore`.

**Out of scope:**
- Interactive SAM2 refinement, 2-point ruler override, and Gemini assist routes (Ticket `0002`).
- Longitudinal analytics, `chDB`, Distil Labs SLM, and Excel/CSV export (Ticket `0003`).
- Frontend UI (Tickets `0004`, `0005`).

## Acceptance Criteria

- [x] `GET /api/health` returns `200 OK` offline with `offline_ready: true` and no `GEMINI_API_KEY` set.
- [x] `POST /api/imports/scan` infers dates/coral IDs, flags MD5 duplicates across folders, and rejects path traversal outside allowed roots.
- [x] `POST /api/jobs/batch` runs `ruler.py` + `ISNet` ONNX (via fused `FastCoralPipeline`, or `opencv` in fast unit tests) sequentially on a single worker, persists each measurement + mask PNG + polygons, and streams progress via SSE + polling.
- [x] All served preview JPEGs strip Olympus TG-7 `EXIF Orientation = 8` via `load_image_bgr()` so image dimensions match mask pixel coordinates 1:1.
- [x] Automated tests in `tests/api/test_core_and_batch.py` pass cleanly.
- [x] Docs updated (`.docs/architecture.md` / `.docs/decisions.md` / `.docs/api_contract.md`).

## Verification Plan

**Automated tests / CLI checks:**
- [x] `.venv/bin/python -m pytest tests/api/test_core_and_batch.py -v`
- [x] Smoke-start `uvicorn` on a random free port (`127.0.0.1`), curl `/api/health`, scan a sample folder, run a real 13-image batch job (`2.26s` with Re-ID via `FastCoralPipeline`), and stop cleanly.

**Browser / UI self-test (Playwright MCP or `@playwright/cli`):**
- [x] Verified live across 7 full-stack headless Playwright E2E passes (`0` console errors, `0` failed requests).

## Implementation & Verification Notes

- Implemented `src/polyp_vision/api/{__init__,main,config,schemas,db,models,jobs,mask_io}.py`, `routes/{health,imports}.py`, and fused `src/polyp_vision/fast_pipeline.py` (`1.53s` / `117.9 ms/img` MPS; `8.67s` / `667 ms/img` CPU for 13 × 12 MP photos, `9.45×` speedup with `R² = 0.9869`).
- Added Deep Ocean Navy `#050C16` UI masked crops (`GET /api/measurements/{id}/crop.jpg?bg=navy`) preserving neutral-gray `(128,128,128)` crops for DINOv2-S Re-ID parity.
- Verified: `.venv/bin/python -m pytest tests/ -v` -> **22 passed** (`11/11` in `test_core_and_batch.py`).
