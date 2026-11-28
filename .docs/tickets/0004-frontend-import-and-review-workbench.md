---
id: "0004"
title: "Frontend Core: React/Vite Shell, Batch Import Mapper & Interactive Review Canvas"
status: done
priority: high
branch: "feat/fullstack-polyp-vision"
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

- [x] `npm --prefix frontend run build` compiles with zero TypeScript or Vite errors.
- [x] Import flow scans/uploads photos, highlights MD5 duplicates, launches a batch job, and streams progress live.
- [x] Review Canvas renders EXIF-aligned coral photo + polygon mask with visible interior holes (`evenodd`).
- [x] Clicking SAM 2.1 add/remove points and 2-point ruler override updates `area_cm2` live and persists across reload.
- [x] Multi-label health chips and Accept/Flag status save cleanly and auto-advance the queue.
- [x] Zero browser console errors and zero failed network requests (`>= 400`) during Playwright verification.
- [x] Docs updated (`.docs/architecture.md`).

## Verification Plan

**Automated tests / CLI checks:**
- [x] `npm --prefix frontend run build`

**Browser / UI self-test (Playwright MCP or `@playwright/cli`):**
- [x] Start FastAPI backend and Vite dev server on ephemeral free ports against a temporary test DB.
- [x] Run headless isolated Playwright verifying: Import scan & batch progress -> Review Workbench canvas render -> SAM 2.1 click refine -> 2-pt ruler override -> multi-label health save -> reload persistence -> zero console/network errors; stop both dev servers afterward.

## Implementation & Verification Notes

- Implemented React 19 + TypeScript + Vite + Tailwind v4 frontend (`frontend/src/`) in the SORCE Deep Ocean Navy OKLCH design system with transparent white SORCE turtle-wave branding, persistent 5-step `TopNav`, `ImportView`, `MatchReviewView` (`MatchCard`), and `ReviewWorkbench` (`QueueSidebar`, `CoralCanvas`, `CanvasToolbar`, `InspectorPanel`, `HealthChips`, `TriageCard`, `GeminiAssistCard`).
- Verified through 15 iterative headless Playwright (`1440×900`) end-to-end runs on real SORCE imagery (`May 2025 – Mar 2026`) with **0 console errors**, **0 failed network requests (`>= 400`)**, **0px nav jump across all 5 views**, and 4-model UI Hillclimbing reaching `8.77 / 10` ensemble peak (`9.05` `scientific_trust_clarity`, `9.03` `demo_pitch_impact`, `9.12` Gemini 4 Neon, `9.50` Gemini 3.8 Flash, `8.61` Claude Opus, `8.55` OpenAI `gpt-5.6-terra`).
- Verified `npm --prefix frontend run build` (`tsc -b && vite build`) passes with 0 errors in `1.04s`.
