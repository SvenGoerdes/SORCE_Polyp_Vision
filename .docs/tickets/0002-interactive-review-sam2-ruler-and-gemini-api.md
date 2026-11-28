---
id: "0002"
title: "Interactive Review API: SAM 2.1 Click Refinement, 2-Pt Ruler & Gemini 4 Carbon"
status: done
priority: high
branch: "feat/fullstack-polyp-vision"
depends_on: ["0001"]
tags: [backend, sam2, gemini, api, review]
---

# 0002 — Interactive Review API: SAM 2.1 Click Refinement, 2-Pt Ruler & Gemini 4 Carbon

## Goal

Expose the scientist-in-the-loop review endpoints allowing 1-click **SAM 2.1 Tiny** mask corrections (positive/negative points), manual 2-point ruler recalibration, Kara's multi-label health tagging, replant slot tracking, and opt-in low-bandwidth **Gemini 4 Carbon** cloud assist.

## Context & References

- Depends on Ticket `0001` (`src/polyp_vision/api/{db,models,schemas,mask_io}.py`).
- Existing models: `src/polyp_vision/segmenters.py` (`SAM2PromptedSegmenter`), `src/polyp_vision/cloud_and_sam3.py` (`GeminiCoralAnalyzer`, `gemini-4-carbon`, ~`87 KB` JPEG).
- Guardrail (`ADR-004`): Gemini calls must be strictly opt-in, degrade cleanly offline, and include retry + timeout handling for transient `504` responses.

## Scope

**In scope:**
- Add `SAM2PromptedSegmenter.segment_from_points(bgr, points, labels, prompt_bbox=None, exclude_mask=None)` in `src/polyp_vision/segmenters.py`, keeping all connected components containing positive clicks (`label == 1`) while respecting persisted `ruler_mask`.
- Implement `src/polyp_vision/api/routes/measurements.py`:
  - `GET /api/measurements` (filter by `session_id`, `structure`, `review_status`, `condition`, `include_duplicates`)
  - `GET /api/measurements/{id}` (full detail including outer+hole polygons & health fields)
  - `GET /api/measurements/{id}/image?max_side=1440` and `GET /api/measurements/{id}/mask.png`
  - `POST /api/measurements/{id}/refine-mask` (SAM 2.1 Tiny point-click + `reset_to_auto`)
  - `POST /api/measurements/{id}/calibrate-ruler` (`manual_two_point` or `auto` with `ruler_hint`, instant `area_cm2` recomputation)
  - `PATCH /api/measurements/{id}/review` (status `pending|accepted|flagged|excluded`, multi-label conditions, notes)
  - `POST /api/measurements/{id}/gemini-assist` (opt-in `gemini-4-carbon` call with retry, returning payload KB, health conditions, ruler fallback, and scientific notes)
- Implement `src/polyp_vision/api/routes/nursery.py`: `GET /api/nurseries/{id}/slots`, `PATCH /api/slots/{slot_id}`, `POST /api/slots/{slot_id}/replant`.
- Unit & integration tests in `tests/api/test_review_and_sam2.py`.

**Out of scope:**
- Frontend Review Workbench UI (Ticket `0004`).
- Analytics & Excel export (Ticket `0003`).

## Acceptance Criteria

- [x] `POST /api/measurements/{id}/refine-mask` updates mask PNG, outer+hole polygons, `area_px`, `area_cm2`, and `is_mask_edited=true` using real local `sam2.1_t.pt`.
- [x] `POST /api/measurements/{id}/calibrate-ruler` recomputes `px_per_cm` and `area_cm2` accurately from 2 pixel points + `known_cm` without re-running segmentation.
- [x] `PATCH /api/measurements/{id}/review` persists multiple overlapping conditions from Kara's 9-tag taxonomy and review status.
- [x] `POST /api/measurements/{id}/gemini-assist` returns clean `503` with actionable message when offline / unconfigured, and succeeds with mocked & live `gemini-4-carbon` (logging exact payload bytes).
- [x] `POST /api/slots/{slot_id}/replant` increments `replant_cycle` without deleting historical measurements.
- [x] `.venv/bin/python -m pytest tests/api/test_review_and_sam2.py -v` passes.
- [x] Docs updated (`.docs/architecture.md`, `.docs/api_contract.md`).

## Verification Plan

**Automated tests / CLI checks:**
- [x] `.venv/bin/python -m pytest tests/api/test_review_and_sam2.py -v`

**Browser / UI self-test (Playwright MCP or `@playwright/cli`):**
- [x] Verified live `POST /api/measurements/{id}/refine-mask` (HTTP 200), Undo, `PATCH /review`, and `POST /triage` via headless Playwright.

## Implementation & Verification Notes

- Implemented `SAM2PromptedSegmenter.segment_from_points()` in `src/polyp_vision/segmenters.py` and full review/nursery routes in `src/polyp_vision/api/routes/{measurements,nursery}.py`.
- Verified: `.venv/bin/python -m pytest tests/api/test_review_and_sam2.py -v` -> **4/4 passed** (part of 22/22 green suite).
