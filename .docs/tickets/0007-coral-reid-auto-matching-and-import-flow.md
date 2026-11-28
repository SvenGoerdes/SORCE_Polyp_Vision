---
id: "0007"
title: "Offline Individual Coral Re-ID Auto-Matching API & Side-by-Side Match Review UI"
status: done
priority: high
branch: "feat/fullstack-polyp-vision"
depends_on: ["0001", "0004"]
tags: [reid, ml, backend, frontend, offline, playwright]
---

# 0007 — Offline Individual Coral Re-ID Auto-Matching API & Side-by-Side Match Review UI

## Goal

Enable scientists to drop an unlabeled batch of dive photos into an **existing nursery** (with dive date defaulting to **today** and 1-click date override) and automatically match each photo to its existing individual coral fragment (`B1`, `C2`, `D4`, …) **100% offline on CPU**, with a fast side-by-side **Top-3 + Hungarian Swap + New/Replant Coral** review workflow that continuously improves its tiny per-nursery classifier after each confirmed dive.

## Context & References

- Validated Re-ID module & notebook: `src/polyp_vision/reid.py`, `notebooks/03_coral_reid_matching_experiments.ipynb`, `outputs/reid_leaderboard.csv`
- Architecture & decisions: [`.docs/architecture.md`](../architecture.md), [`.docs/decisions.md`](../decisions.md) (`ADR-005`)
- Base backend & frontend tickets: [`0001`](0001-backend-core-api-and-batch-queue.md), [`0004`](0004-frontend-import-and-review-workbench.md)
- **Locked-in Default Engine (`Single-89MB Winner-Lite`):** `vit_small_patch14_reg4_dinov2.lvd142m` (`336px`) + `<1 MB` `CosineMetricHead` (`flips=False`) + foreground dense patch Chamfer + CSLS + batch-centered ISNet area prior + Hungarian 1:1 → **55.3% Hungarian**, **66.0% Top-3**, **0.727 Open-Set AUROC**, `32.1 ms/view` CPU (47 clean longitudinal queries, zero leakage). *(Optional `Dual-202MB` with MegaDescriptor-T deferred to Phase 2 to keep the offline Windows bundle lean.)*

## Scope

**In scope:**
- **Backend (`src/polyp_vision/api/routes/reid.py` & `src/polyp_vision/api/reid_service.py`):**
  - Additive SQLite tables: `coral_embeddings` (compact FP16 embeddings per measurement/slot), `reid_adapters` (per-nursery `<1 MB` `CosineMetricHead` weights), `measurement_match_proposals` (Top-3 candidates, scores, Hungarian pick, open-set flag).
  - Serve masked coral crop thumbnails (`GET /api/measurements/{id}/crop.jpg`) for clean side-by-side UI comparison.
  - Endpoints:
    - `POST /api/nurseries` & `GET /api/nurseries` (create/list nurseries with enrolled coral counts & Re-ID readiness).
    - `POST /api/sessions/{session_id}/auto-match` (runs offline Re-ID matcher against nursery gallery using `Single-89MB` default or `Dual-202MB` option).
    - `GET /api/sessions/{session_id}/matches` (returns proposed matches, previous-round reference thumbnail IDs, `area_cm2` delta, Top-3 candidates, and open-set "Possible New Coral" flags).
    - `POST /api/sessions/{session_id}/matches/confirm` (bulk confirms assignments, resolves 1:1 swaps, creates new coral slots or replant cycles, saves embeddings, and kicks off background `<3s` `CosineMetricHead` refresh).
    - `POST /api/nurseries/{nursery_id}/reid/retrain` (explicit local retrain trigger for the nursery's `<1 MB` `CosineMetricHead`).
- **Frontend (`frontend/src/views/MatchReviewView.tsx` & `frontend/src/components/reid/*`):**
  - Upgrade `ImportView.tsx` nursery selector ("Select Existing Nursery" vs. "+ Create New Nursery Baseline") and **Today-default dive date picker** with quick chips (`Today`, `Yesterday`, `-2 Days`, `Use EXIF Date`) + Re-ID engine selector (`Offline Lite 89 MB`, `High Accuracy 202 MB`, `Manual IDs`).
  - Implement `MatchReviewView.tsx`:
    - Summary bar with filter pills (`Needs Check`, `Possible New Coral`, `High Confidence`) and **"Accept All High Confidence"** action.
    - Side-by-side cards showing **New Photo (masked/full toggle + `cm²`)** vs. **Matched Previous-Round Coral (thumbnail + prev `cm²` + growth `%`)**.
    - Clickable **Top-3 Visual Candidate Strip** with automatic 1-to-1 conflict swap helper when selecting an already-assigned coral ID.
    - Inline **"+ New Coral Slot"** and **"Replant into Slot"** actions.
- **Tests:**
  - `tests/api/test_reid_matching.py` (baseline enrollment -> new batch auto-match -> Hungarian swap -> new coral creation -> reload persistence).

**Out of scope:**
- Training an offline coral health/bleaching head on `XL-SHAO/DINOv2-LoRA-coral-condition` (follow-up Phase 2 ticket).
- Replacing core segmentation/ruler calibration logic (`ruler.py`, `segmenters.py`).

## Acceptance Criteria

- [x] Creating a new nursery baseline enrolls coral IDs and persists FP16 DINOv2 embeddings offline with zero internet.
- [x] Importing a fresh batch into an existing nursery defaults dive date to **today** (editable via quick chips or calendar), runs offline Re-ID auto-matching, and persists Top-3 proposals + Hungarian 1:1 picks + open-set flags.
- [x] `MatchReviewView` displays side-by-side previous vs. new coral thumbnails (seamless Deep Ocean Navy `#050C16` cutouts), allows 1-click Top-3 switching with conflict swap handling, supports creating a new coral slot or replant cycle, and confirms cleanly.
- [x] Confirming a dive batch appends new embeddings and refreshes the nursery's `<1 MB` `CosineMetricHead` locally on CPU (`~1.8s`).
- [x] `.venv/bin/python -m pytest tests/api/test_reid_matching.py -v` passes cleanly.
- [x] Headless Playwright verification passes end-to-end across real SORCE May–Nov 2025 baseline + fresh Mar 2026 batch auto-match & confirm with zero console/network errors.

## Verification Plan

**Automated tests / CLI checks:**
- [x] `.venv/bin/python -m pytest tests/api/test_reid_matching.py -v`
- [x] `npm --prefix frontend run build`

**Browser / UI self-test (Playwright MCP or `@playwright/cli`):**
- [x] Verified end-to-end across 7 headless Playwright iterations (`Data/5. March 2026` 13-photo auto-match in `~3s` -> High Confidence `96% E3`, `95% E1` + Hungarian 1:1 Locks + calibrated `1` Open-Set `C2` -> Confirm & Retrain -> Review Workbench, `0` console errors, `0` failed requests).

## Implementation & Verification Notes

- Implemented `src/polyp_vision/api/reid_service.py` (with NOAA 240-coral public hard-negative bank `+2.1%` Hungarian, per-class balanced `CosineMetricHead`, calibrated `open_set_threshold = 0.50`, and opt-in `winner_lite_multiscale_90mb` `61.7%` Hungarian / `0.748` AUROC), `routes/reid.py`, and `frontend/src/views/MatchReviewView.tsx` + `components/reid/MatchCard.tsx`.
- Verified: `tests/api/test_reid_matching.py` -> **2/2 passed** (part of 22/22 green suite).
