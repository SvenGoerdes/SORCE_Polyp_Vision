---
id: "0007"
title: "Offline Individual Coral Re-ID Auto-Matching API & Side-by-Side Match Review UI"
status: backlog
priority: high
branch: ""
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

- [ ] Creating a new nursery baseline enrolls coral IDs and persists FP16 DINOv2 embeddings offline with zero internet.
- [ ] Importing a fresh batch into an existing nursery defaults dive date to **today** (editable via quick chips or calendar), runs offline Re-ID auto-matching, and persists Top-3 proposals + Hungarian 1:1 picks + open-set flags.
- [ ] `MatchReviewView` displays side-by-side previous vs. new coral thumbnails, allows 1-click Top-3 switching with conflict swap handling, supports creating a new coral slot or replant cycle, and confirms cleanly.
- [ ] Confirming a dive batch appends new embeddings and refreshes the nursery's `<1 MB` `CosineMetricHead` locally on CPU.
- [ ] `.venv/bin/python -m pytest tests/api/test_reid_matching.py -v` passes cleanly.
- [ ] Headless Playwright verification passes end-to-end across both flows (New Nursery enrollment + Existing Nursery auto-match & confirm) with zero console/network errors.

## Verification Plan

**Automated tests / CLI checks:**
- [ ] `.venv/bin/python -m pytest tests/api/test_reid_matching.py -v`
- [ ] `npm --prefix frontend run build`

**Browser / UI self-test (Playwright MCP or `@playwright/cli`):**
- [ ] Launch FastAPI + Vite on ephemeral free ports against a temporary DB.
- [ ] Enroll a baseline nursery (3 sample corals), then import a second-date batch with default today's date, adjust date to yesterday, run offline auto-match, switch one match via Top-3 picker, mark one as New Coral, confirm, reload, and verify persisted slot assignments with zero console/network errors; stop both servers afterward.

## Implementation & Verification Notes

*(Filled in by implementing agent before moving status to `review` / `done`.)*
