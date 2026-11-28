# AGENTS.md — Repository Guide & Operating Contract

> Single source of truth for all coding agents working in **SORCE Polyp Vision** (Antigravity/`agy` with Gemini, Claude Code via `CLAUDE.md`, and Codex).

---

## 1. Codebase Ownership & Stewardship

**This codebase is your responsibility.** Treat it as a system you own and will maintain for months—not a one-off prompt:

- **Own the quality end-to-end.** Don't just make the minimum change that "looks right"; verify correctness, edge cases, types, error handling, and clean abstractions.
- **Leave every touched area cleaner than you found it.** Fix small bugs, dead code, stale docs, or brittle assumptions you encounter along the way (while keeping unrelated diffs scoped and easy to review).
- **Protect architectural integrity.** Respect offline-first field constraints, module boundaries, and reproducibility. Push back or log a decision in `.docs/decisions.md` when a shortcut would create long-term debt.
- **Verify, never assume.** Run tests, scripts, and (for any UI/web app) headless browser checks yourself before declaring a task done.
- **Keep memory and tickets accurate.** Code changes without updated docs/tickets create drift for parallel agents. Update `.docs/` whenever you change architecture, make a non-obvious decision, or advance a ticket.

---

## 2. Project Overview & Non-Negotiables

**SORCE Polyp Vision** automates coral fragment projected planar area ($\text{cm}^2$) measurement, longitudinal growth tracking, and health monitoring for SORCE nurseries in Lombok, Indonesia.

### Core Constraints
- **Offline-first primary pipeline:** Must run 100% offline on CPU/ONNX on basic field Windows laptops with zero internet.
- **Ultra-low-bandwidth optional cloud assist:** Gemini Vision/Health features must stay bandwidth-frugal (`1024px` JPEG, ~`89 KB/photo`).
- **Privacy & repo hygiene (NEVER violate):**
  - **Never commit** `Data/` (unpublished SORCE imagery), `.env` (API keys), or model weight binaries (`models/`, `*.pt`, `*.onnx`, `*.pth`, `*.safetensors`, `*.ts`).
  - Keep `.env.example` in sync if new environment variables are introduced.

### Common Commands
```bash
# Sync Python 3.12 environment (fast via uv cache)
uv sync --python 3.12

# Run Python inside the workspace venv
.venv/bin/python -m pytest                 # once tests are added
.venv/bin/python scripts/download_models.py
.venv/bin/python scripts/run_notebook.py notebooks/01_lightweight_models_benchmark.ipynb
```

---

## 3. Memory Layer (`.docs/`)

The `.docs/` directory is the repository's persistent **memory layer** shared across sessions, subagents, and parallel Orca worktrees.

| Path | Purpose | When to Read / Update |
| :--- | :--- | :--- |
| [`.docs/README.md`](.docs/README.md) | Index of the memory layer and conventions | Read first when orienting on a non-trivial task |
| [`.docs/architecture.md`](.docs/architecture.md) | Modules, data flow, runtime constraints, and boundaries | Read before structural edits; update when adding modules/services/UI |
| [`.docs/decisions.md`](.docs/decisions.md) | Architecture Decision Records (ADRs) & non-obvious findings | Read before changing core design; append a short ADR whenever making a key technical choice |
| [`.docs/tickets/`](.docs/tickets/README.md) | Backlog & active implementation tickets | Check before starting work; update status & notes as you implement |

**Memory Hygiene Rule:** Keep `.docs/` concise, factual, and scannable. Record *why* decisions were made, known pitfalls, and verified interfaces—not chat logs.

---

## 4. Ticket Workflow (`.docs/tickets/`)

All planned features, refactors, and bugfixes live as Markdown files in `.docs/tickets/` (see [`.docs/tickets/README.md`](.docs/tickets/README.md) and [`.docs/tickets/_template.md`](.docs/tickets/_template.md)).

1. **Read the ticket & linked `.docs/` context** completely before writing code.
2. **One ticket = one Orca worktree / branch** (e.g. `feat/0003-web-review-ui`). Avoid editing the same ticket from two parallel worktrees simultaneously.
3. **Update frontmatter status** (`backlog` → `in-progress` → `review` → `done`) and record the branch name when you start.
4. **Satisfy every Acceptance Criterion** and record concrete verification evidence (commands run, test results, Playwright checks) in the ticket's Verification section before marking `done`.
5. **Discovered follow-ups:** If you spot out-of-scope improvements or bugs while working, file a new ticket in `.docs/tickets/` instead of silently ignoring them or bloating the current PR.

---

## 5. Autonomous Subagent Orchestration

You are **explicitly empowered and expected to launch subagents and orchestrate multi-step work on your own** whenever splitting work improves speed, isolation, or verification quality.

### When to Delegate to Subagents
- **Parallel research / exploration:** Fan out read-only subagents to inspect multiple modules, notebooks, or docs simultaneously so your main context stays clean.
- **Independent implementation slices:** Delegate clearly separated modules (e.g., backend endpoint vs. frontend component vs. unit tests) with **non-overlapping file ownership**.
- **Independent QA & Browser Verification:** Spawn a dedicated QA/Tester subagent to start the app, exercise user flows with Playwright, check console/network errors, and report pass/fail evidence back to you.
- **Self-Review before handoff:** For large changes, spawn a Reviewer subagent to audit your diff for regressions, missing edge cases, or violations of `.docs/architecture.md`.

### Orchestration Mechanics
- **In Antigravity (`agy`):**
  - Use `invoke_subagent` with built-in `research` for read-only codebase exploration, or `self` when the subagent needs your full toolset (including MCP tools).
  - Use `define_subagent` + `invoke_subagent` to create specialized roles (e.g., `qa-playwright-tester`, `code-reviewer`). **Important:** Pass `EnableMCPTools: true` and `EnableWriteTools: true` when defining a QA/Playwright subagent so it can start dev servers and invoke Playwright MCP tools.
  - Keep `Workspace: "inherit"` for readers and sequential QA testers; use `Workspace: "share"` or `"branch"` if multiple subagents will edit files concurrently.
- **In Claude Code:**
  - Use the Agent/Task subagent tool to delegate research, isolated implementation slices, and browser verification.

### Orchestration Guardrails
- Always give each subagent a **crisp brief**: exact goal, files it owns (or read-only scope), relevant `.docs/` files to read, and what "done" looks like.
- Never have two subagents edit the same file in the same workspace concurrently.
- You remain the **orchestrator and owner**: review and integrate subagent results, run final verification, and never trust unverified claims.

---

## 6. Self-Testing Applications (Playwright MCP + `@playwright/cli`)

Whenever a ticket builds or modifies a web UI, notebook viewer, or local web app, **you (or a QA subagent) must test the running application end-to-end in a real headless browser** before considering the task complete.

Load the `browser-testing` skill (`.agents/skills/browser-testing/SKILL.md`) for full runbooks. Key rules:

1. **Two complementary tools are supported:**
   - **Playwright MCP (`@playwright/mcp --headless --isolated`)** — configured repo-locally for both Antigravity (`.agents/plugins/playwright/mcp_config.json`) and Claude Code (`.mcp.json`). Best for interactive exploration, DOM/accessibility inspection, and visual checks.
   - **`@playwright/cli` (`playwright-cli`)** — token-efficient shell CLI (~4× fewer tokens than MCP). Ideal for subagents running scripted verification loops or when MCP isn't loaded.
2. **Parallel Orca worktree safety:**
   - Always run Playwright **headless and isolated** (`--headless --isolated`) so parallel worktrees never collide on browser profile locks.
   - Always bind local dev servers to an **ephemeral or task-specific free port** (never assume `3000`, `5173`, `8000`, or `8501` is free when other Orca worktrees are running).
3. **What to verify:**
   - Core happy-path user flows + key error/empty states.
   - Zero uncaught browser console errors and zero failed network requests (`>= 400`).
   - Stop any background dev servers you started once verification finishes.

---

## 7. Orca Parallel Worktrees (`orca.yaml`)

This repository is configured for [Orca](https://orca.dev/) parallel Git worktrees via `orca.yaml`:
- New worktrees automatically run `uv sync --python 3.12` before agents start (`setupAgentStartupPolicy: wait-for-setup`).
- Large ignored directories (`Data`, `models`, `.cache`) are shared across worktrees via `worktree.sharedDirectories` so parallel agents don't re-download weights or duplicate dataset files.
- If a task requires API keys (`.env`) and `.env` is absent in a new worktree, remind the user or copy from the main checkout—never commit `.env`.
