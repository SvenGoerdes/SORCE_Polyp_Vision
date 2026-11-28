---
id: "0006"
title: "Tauri v2 Windows Sidecar Packaging, Aikido Security Audit & E2E Demo"
status: backlog
priority: medium
branch: ""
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

- [ ] `scripts/dev_stack.py` launches the full stack cleanly on ephemeral ports and shuts down with zero orphan processes.
- [ ] Tauri configuration and Rust sidecar launcher compile cleanly (`cargo check` when Rust toolchain present).
- [ ] Security audit (Aikido / dependency + SAST check) reports zero critical/high vulnerabilities and zero exposed secrets.
- [ ] Full Playwright E2E walkthrough passes 100% offline with zero console errors and zero `>= 400` responses.
- [ ] `.docs/architecture.md`, `.docs/decisions.md`, and `README.md` updated with final architecture & demo instructions.

## Verification Plan

**Automated tests / CLI checks:**
- [ ] `.venv/bin/python -m pytest -v`
- [ ] `npm --prefix frontend run build`
- [ ] Aikido security report check

**Browser / UI self-test (Playwright MCP or `@playwright/cli`):**
- [ ] Full headless isolated Playwright E2E regression across all 4 views + offline mode verification; capture screenshots for pitch deck / Loom demo; stop dev servers afterward.

## Implementation & Verification Notes

*(Filled in by implementing agent before moving status to `review` / `done`.)*
