---
id: "0005"
title: "Frontend Longitudinal Analytics Dashboard, Replant Workflow & Export UI"
status: backlog
priority: medium
branch: ""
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

- [ ] Analytics view renders KPIs, growth curves, survival heatmap, and alerts from `/api/analytics/overview`.
- [ ] Recording a replant splits future slot history cleanly without erasing prior fragment data.
- [ ] Offline SLM dive-team brief renders cleanly with zero internet access.
- [ ] Export view previews the CPCe matrix and downloads valid `.xlsx` and `.csv` files.
- [ ] `npm --prefix frontend run build` passes with zero errors.
- [ ] Headless Playwright self-test passes with zero console/network errors.
- [ ] Docs updated (`.docs/architecture.md`).

## Verification Plan

**Automated tests / CLI checks:**
- [ ] `npm --prefix frontend run build`

**Browser / UI self-test (Playwright MCP or `@playwright/cli`):**
- [ ] Start FastAPI + Vite on ephemeral free ports against a seeded multi-date DB.
- [ ] Verify Analytics filters, growth chart render, replant modal submission, SLM brief generation, and Export `.xlsx`/`.csv` downloads with zero console/network errors; stop servers afterward.

## Implementation & Verification Notes

*(Filled in by implementing agent before moving status to `review` / `done`.)*
