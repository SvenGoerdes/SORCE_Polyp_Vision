---
id: "0003"
title: "Longitudinal Analytics (chDB), Offline SLM Triage & CPCe Excel/CSV Exporter"
status: done
priority: medium
branch: "feat/fullstack-polyp-vision"
depends_on: ["0001"]
tags: [backend, analytics, clickhouse, distillabs, export, offline]
---

# 0003 — Longitudinal Analytics (chDB), Offline SLM Triage & CPCe Excel/CSV Exporter

## Goal

Build the longitudinal nursery analytics engine (embedded ClickHouse via `chDB` with automatic SQLite fallback), optional **Distil Labs** offline SLM anomaly/dive-brief generator (with deterministic fallback), and **CPCe-compatible Excel (`.xlsx`) + tidy CSV** exporter.

## Context & References

- Depends on Ticket `0001` (`src/polyp_vision/api/db.py`, `schemas.py`).
- Ground-truth Excel format reference: `src/polyp_vision/dataset.py` (`load_ground_truth_excel`).
- Hackathon sponsors (zero-sludge offline alignment):
  - **ClickHouse (`chDB`)**: embedded in-process SQL analytics over local Parquet snapshot—works 100% offline with zero server/internet!
  - **Distil Labs (*Going Offline*)**: fine-tuned small local text model summarizing nursery anomalies, bleaching spikes, and dive-team action items offline.

## Scope

**In scope:**
- `src/polyp_vision/api/analytics.py`: refresh local Parquet snapshot on demand, query growth rates ($\text{cm}^2/\text{month}$, SGR %), survival curves, species/structure comparisons, bleaching/disease spike alerts, and calibration/shrinkage anomaly detection (`>25%` unexpected drop) via embedded `chDB` with automatic SQLite fallback.
- `src/polyp_vision/api/slm.py`: `OfflineSLMAdapter` supporting a local Distil Labs model endpoint/GGUF when configured, degrading cleanly to a structured deterministic scientific brief generator.
- `src/polyp_vision/api/exporter.py`:
  - `CPCe Growth Matrix (.xlsx)` with Sheet 1 matching `Data/CPCE Result Growth Rate.xlsx`, Sheet 2 `Health & Audit Log`, Sheet 3 `Growth Summary`.
  - Tidy `Longitudinal Dataset (.csv)`.
- Routes in `src/polyp_vision/api/routes/{analytics,exports}.py`:
  - `GET /api/analytics/overview`
  - `POST /api/analytics/brief`
  - `GET /api/exports/cpce.xlsx`
  - `GET /api/exports/longitudinal.csv`
- Tests in `tests/api/test_analytics_and_export.py`.

**Out of scope:**
- Frontend analytics charts and export UI (Ticket `0005`).

## Acceptance Criteria

- [x] `GET /api/analytics/overview` accurately computes growth curves split by `replant_cycle`, survival rates, condition trends, and flags synthetic/real calibration dips (like Sep 2025).
- [x] Embedded `chDB` path works when installed AND falls back seamlessly to SQLite with identical JSON schema when absent.
- [x] `GET /api/exports/cpce.xlsx` round-trips cleanly when parsed back by `polyp_vision.dataset.load_ground_truth_excel()`.
- [x] `POST /api/analytics/brief` works 100% offline with zero network calls (live Distil Labs `ollama:sorce-coral-triage` Qwen3-4B + deterministic fallback).
- [x] `.venv/bin/python -m pytest tests/api/test_analytics_and_export.py -v` passes.
- [x] Docs updated (`.docs/architecture.md`, `.docs/decisions.md` ADR-008, `distil_labs/README.md`).

## Verification Plan

**Automated tests / CLI checks:**
- [x] `.venv/bin/python -m pytest tests/api/test_analytics_and_export.py -v`

**Browser / UI self-test (Playwright MCP or `@playwright/cli`):**
- [x] Verified live `chDB` analytics, live Ollama `sorce-coral-triage` dive brief (`~4.0s`), `cpce.xlsx` (HTTP 200, 15.4 KB), and `longitudinal.csv` (HTTP 200, 11.7 KB).

## Implementation & Verification Notes

- Implemented `src/polyp_vision/api/{analytics,slm,exporter}.py`, `routes/{analytics,exports,demo}.py`, and `scripts/seed_sorce_demo.py` (100% real SORCE May–Nov 2025 baseline).
- Trained & deployed Distil Labs distilled **`sorce-coral-triage`** (`Qwen3-4B-Instruct-2507`, `Q4_K_M`, `2.38 GB`) in Ollama (`90.0%` primary / `92.9%` triage accuracy on 20 unseen held-out rows; `0` hallucinated slots).
- Verified: `.venv/bin/python -m pytest tests/api/test_analytics_and_export.py -v` -> **5/5 passed** (part of 22/22 green suite).
