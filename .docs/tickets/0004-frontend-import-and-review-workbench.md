---
id: "0004"
title: "Frontend Core: React/Vite Shell, Batch Import Mapper & Interactive Review Canvas"
status: backlog
priority: high
branch: ""
depends_on: ["0001", "0002"]
tags: [frontend, ui, canvas, review, playwright]
---

# 0004 — Frontend Core: React/Vite Shell, Batch Import Mapper & Interactive Review Canvas

## Goal

Create the `frontend/` React + TypeScript + Vite web application (Tauri-ready) with the navigation shell, **Batch Import & Folder Mapper**, and **Interactive Review Workbench** featuring an HTML5 Canvas mask+hole overlay, 1-click SAM 2.1 point refinement, 2-point ruler recalibration, and Kara's multi-label health chips.

## Context & References

- Backend API contract: Tickets `0001` & `0002`, [`.docs/architecture.md`](../architecture.md).
- Browser QA skill: `.agents/skills/browser-testing/SKILL.md` (Playwright MCP `--headless --isolated` or `@playwright/cli` on ephemeral free ports).
- Can be developed in parallel against typed mocks and wired live once `0001`/`0002` merge.

## Scope

**In scope:**
- Scaffold `frontend/` (React, TypeScript, Vite, Tailwind CSS, TanStack Query, Lucide Icons) + typed API/SSE client (`frontend/src/lib/{api,types}.ts`) supporting `API_PORT` env proxy.
- `App.tsx`: top navigation (`Import`, `Review`, `Analytics`, `Export`), offline/cloud indicator badge, keyboard shortcuts (`A` Accept, `F` Flag, `X` Exclude, `S` SAM tool, `R` Ruler tool).
- `ImportView.tsx`: folder path / drag-drop upload, editable session date & ruler-type table, MD5 duplicate badges, model selector (`ISNet Fast CPU` default vs `BiRefNet`), opt-in Gemini toggle (`~87 KB/photo`), and live SSE job progress bar.
- `ReviewWorkbench.tsx` + `components/{canvas,review}/*`:
  - `QueueSidebar` (filter by Pending / Needs Review / Flagged / Accepted).
  - `CoralCanvas` with pan/zoom, opacity toggle, `evenodd` polygon+hole mask overlay, `SamPointLayer` (left-click +1 green / right-click 0 red + Undo/Reset), and `RulerCalibLayer` (2-point click line + known-cm popover).
  - `HealthChips` (Kara's 9 multi-label conditions), `GeminiAssistCard` (explicit opt-in button + offline fallback notice), notes, and Accept/Flag/Exclude auto-advance.
- Add `frontend/node_modules/` and `frontend/dist/` to `.gitignore`.

**Out of scope:**
- Analytics charts & Export configurator views (Ticket `0005`, keep placeholder tabs).
- Tauri Rust wrapper (Ticket `0006`).

## Acceptance Criteria

- [ ] `npm --prefix frontend run build` compiles with zero TypeScript or Vite errors.
- [ ] Import flow scans/uploads photos, highlights MD5 duplicates, launches a batch job, and streams progress live.
- [ ] Review Canvas renders EXIF-aligned coral photo + polygon mask with visible interior holes (`evenodd`).
- [ ] Clicking SAM 2.1 add/remove points and 2-point ruler override updates `area_cm2` live and persists across reload.
- [ ] Multi-label health chips and Accept/Flag status save cleanly and auto-advance the queue.
- [ ] Zero browser console errors and zero failed network requests (`>= 400`) during Playwright verification.
- [ ] Docs updated (`.docs/architecture.md`).

## Verification Plan

**Automated tests / CLI checks:**
- [ ] `npm --prefix frontend run build`

**Browser / UI self-test (Playwright MCP or `@playwright/cli`):**
- [ ] Start FastAPI backend and Vite dev server on ephemeral free ports against a temporary test DB.
- [ ] Run headless isolated Playwright verifying: Import scan & batch progress -> Review Workbench canvas render -> SAM 2.1 click refine -> 2-pt ruler override -> multi-label health save -> reload persistence -> zero console/network errors; stop both dev servers afterward.

## Implementation & Verification Notes

*(Filled in by implementing agent before moving status to `review` / `done`.)*
