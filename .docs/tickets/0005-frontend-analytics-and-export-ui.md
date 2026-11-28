---
id: "0005"
title: "Frontend Longitudinal Analytics Dashboard, Replant Workflow & Export UI"
status: done
priority: medium
branch: "feat/fullstack-polyp-vision"
depends_on: ["0003", "0004"]
tags: [frontend, ui, analytics, export, playwright]
---

# 0005 — Frontend Longitudinal Analytics Dashboard, Replant Workflow & Export UI

## Goal

Implement the **Longitudinal Growth & Nursery Analytics Dashboard** (`AnalyticsView.tsx`) and **CPCe Excel / CSV Export UI** (`ExportView.tsx`) connected to Ticket `0003`'s backend endpoints.

## Context & References

- Depends on Ticket `0003` (analytics/SLM/export endpoints) and Ticket `0004` (`frontend/` shell & typed API client).
- Browser QA skill: `.agents/skills/browser-testing/SKILL.md`.

## Scope

**In scope:**
- `frontend/src/views/AnalyticsView.tsx` + `frontend/src/components/analytics/{GrowthCurveChart,SurvivalMatrix,AlertsPanel}.tsx`:
  - KPI cards (Active Fragments, Survival %, Mean Growth $\text{cm}^2/\text{month}$, Health Alerts, Review Progress).
  - Multi-fragment growth curves (Recharts) with Structure/Species/Coral filters, replant-cycle series separation (`B1#1` vs `B1#2`), and clickable anomaly badges jumping straight to the Review Workbench.
  - Structure × Slot survival/health heatmap with "Record Replant" modal calling `POST /api/slots/{id}/replant`.
  - Bleaching/disease/calibration alerts panel + Offline SLM dive-team brief card (`POST /api/analytics/brief`).
- `frontend/src/views/ExportView.tsx`:
  - Live CPCe growth matrix preview table, filter toggles (accepted only, exclude MD5 duplicates), and 1-click download buttons for `CPCe Growth Matrix (.xlsx)` and `Longitudinal Dataset (.csv)`.

**Out of scope:**
- Tauri desktop packaging (Ticket `0006`).

## Acceptance Criteria

- [x] Analytics view renders KPIs, growth curves, survival heatmap, and alerts from `/api/analytics/overview`.
- [x] Recording a replant splits future slot history cleanly without erasing prior fragment data.
- [x] Offline SLM dive-team brief renders cleanly with zero internet access.
- [x] Export view previews the CPCe matrix and downloads valid `.xlsx` and `.csv` files.
- [x] `npm --prefix frontend run build` passes with zero errors.
- [x] Headless Playwright self-test passes with zero console/network errors.
- [x] Docs updated (`.docs/architecture.md`).

## Verification Plan

**Automated tests / CLI checks:**
- [x] `npm --prefix frontend run build`

**Browser / UI self-test (Playwright MCP or `@playwright/cli`):**
- [x] Start FastAPI + Vite on ephemeral free ports against a seeded multi-date DB.
- [x] Verify Analytics filters, growth chart render, replant modal submission, SLM brief generation, and Export `.xlsx`/`.csv` downloads with zero console/network errors; stop servers afterward.

## Implementation & Verification Notes

- Implemented `AnalyticsView.tsx`, `GrowthCurveChart.tsx` (true time-scaled X-axis, focus/dim tracks, B1 expected-trend reference bridge, E4 `−31%` leader & `4.9× replant?` marker), `DiveBriefCard.tsx` (live offline Distil Labs `Qwen3-4B` in Ollama with grounded arithmetic), `SurvivalMatrix.tsx` (sequential navy-to-teal heatmap ramp + `ReplantModal.tsx`), and `ExportView.tsx` (3-sheet live CPCe `.xlsx` + `.csv` preview with `All (13) | Accepted only`, `n=8 partial` mean disclosure, and pixel-aligned decimal anomaly pills).
- Verified end-to-end in headless Playwright (`1440×900`, zero scroll, zero clipping, 0 console errors, 0 failed requests) and `.venv/bin/python -m pytest tests/api/test_analytics_and_export.py -v` (`5 passed`).
- Verified `npm --prefix frontend run build` (`tsc -b && vite build`) passes cleanly in `1.04s`.
