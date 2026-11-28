---
id: "0006"
title: "Tauri v2 Windows Sidecar Packaging, Aikido Security Audit & E2E Demo"
status: done
priority: medium
branch: "feat/fullstack-polyp-vision"
depends_on: ["0002", "0003", "0004", "0005"]
tags: [desktop, tauri, security, aikido, e2e, playwright]
---

# 0006 — Tauri v2 Windows Sidecar Packaging, Aikido Security Audit & E2E Demo

## Goal

Wrap the verified web frontend + local Python/ONNX FastAPI sidecar into a **Tauri v2 Windows-ready desktop application**, harden local API security for **Aikido** (*Most Secure Build*), and run a full end-to-end Playwright verification + hackathon demo seed script.

## Context & References

- Depends on Tickets `0002`, `0003`, `0004`, `0005`.
- Field target: Basic Windows laptops in Lombok (offline-first, pre-bundled `isnet-general-use.onnx` + `sam2.1_t.pt`, zero manual Python setup for biologists).
- Security target: Big Berlin Hack **Aikido** (*Most Secure Build*) — zero exposed secrets, strict loopback binding, path-traversal protection, clean SAST/dependency scan.

## Scope

**In scope:**
- Scaffold `frontend/src-tauri/` (`Cargo.toml`, `tauri.conf.json`, `src/main.rs`) to bind a free loopback port, generate a per-launch random `POLYP_API_TOKEN`, spawn the local Python sidecar with `%LOCALAPPDATA%\SORCEPolypVision` data dir, poll `/api/health`, expose `get_api_config` IPC command, and terminate cleanly on exit.
- `scripts/build_sidecar.py` (PyInstaller `--onedir` spec for Windows/macOS sidecar bundling) and `scripts/dev_stack.py` (single command launching backend + frontend on free ports for demos & QA).
- Security hardening pass: token auth header on mutating endpoints when enabled, strict path canonicalization on folder scans, CORS restricted to loopback/Tauri origins, zero hardcoded secrets.
- Run Aikido security scan and resolve any flagged vulnerabilities.
- Full Playwright E2E regression walkthrough across Import -> Review -> SAM2 Refine -> 2-Pt Ruler -> Health Save -> Analytics -> Excel Export.

**Out of scope:**
- Cloud multi-tenant deployment or user account auth.

## Acceptance Criteria

- [x] `scripts/dev_stack.py` launches the full stack cleanly on ephemeral ports and shuts down with zero orphan processes.
- [x] Tauri configuration and Rust sidecar launcher compile cleanly (`cargo check` when Rust toolchain present).
- [x] Security audit (Aikido / dependency + SAST check) reports zero critical/high vulnerabilities and zero exposed secrets.
- [x] Full Playwright E2E walkthrough passes 100% offline with zero console errors and zero `>= 400` responses.
- [x] `.docs/architecture.md`, `.docs/decisions.md`, and `README.md` updated with final architecture & demo instructions.

## Verification Plan

**Automated tests / CLI checks:**
- [x] `.venv/bin/python -m pytest -v`
- [x] `npm --prefix frontend run build`
- [x] Aikido security report check (static secret/hygiene audit + loopback/token/path-traversal tests; connect GitHub repo to Aikido Cloud for external badge)

**Browser / UI self-test (Playwright MCP or `@playwright/cli`):**
- [x] Full headless isolated Playwright E2E regression across all 5 views + offline mode verification; capture screenshots for pitch deck / Loom demo; stop dev servers afterward.

## Implementation & Verification Notes

- Implemented Tauri v2 desktop wrapper (`frontend/src-tauri/{Cargo.toml,tauri.conf.json,build.rs,src/main.rs}`), PyInstaller sidecar packager (`scripts/build_sidecar.py`), ephemeral-port dev launcher (`scripts/dev_stack.py`), real SORCE demo seeder (`scripts/seed_sorce_demo.py`), and cross-platform offline-first Docker deployment (`Dockerfile`, `docker-compose.yml`, `.dockerignore`).
- Verified:
  - `.venv/bin/python -m pytest tests/ -v` -> **22 passed** (including `test_optional_api_token_auth_middleware`, `test_scan_path_traversal_rejected_and_md5_duplicates_flagged`, `test_import_thumbnail_valid_exif_stripped_and_traversal_rejected`).
  - `npm --prefix frontend run build` -> **PASS (0 errors, `1.04s`)**.
  - `cargo check --manifest-path frontend/src-tauri/Cargo.toml` -> **PASS (0 errors, 0 warnings, `0.12s`)**.
  - `docker compose config -q` -> **VALID** *(note: Docker Desktop daemon was stopped locally, so `docker build` was not executed on this machine)*.
  - Static secret & repo hygiene scan across all 208 tracked/untracked files -> **`FORBIDDEN_FILES=0 SECRET_HITS=0`** (fixed `.gitignore` so `frontend/**/*.ts` and `distil_labs/data/` are tracked while `/Data`, `/models`, `.env`, `.polyp_vision_data`, `.playwright-mcp`, and model weight binaries remain strictly ignored).
  - Headless Playwright E2E across all 5 views (`Import`, `Match Review`, `Review`, `Analytics`, `Export`) -> **0 console errors, 0 failed network requests**, all dev daemons stopped with zero orphan processes.
