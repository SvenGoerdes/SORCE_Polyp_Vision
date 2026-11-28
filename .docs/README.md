# `.docs/` — Project Memory Layer

This directory is the persistent knowledge base for humans and AI coding agents (Antigravity/Gemini, Claude Code, Codex) working in parallel Orca worktrees.

## Structure

- [context.md](context.md) — SORCE NGO background, Kara's field workflow & functional requirements, hardware/mobile-data constraints, scientific references (FragSize/TagLab), and Big Berlin Hack 2026 rules/sponsors.
- [architecture.md](architecture.md) — Current codebase map, pipeline architecture, offline constraints, and module boundaries.
- [api_contract.md](api_contract.md) — Complete local FastAPI REST + SSE contract shared between the Python sidecar and React/Tauri frontend.
- [decisions.md](decisions.md) — Architecture Decision Records (ADRs) and validated scientific/engineering findings.
- [tickets/](tickets/README.md) — Active backlog and implementation tickets (`NNNN-short-slug.md`).

## How Agents Should Use This Folder

1. **Read before building:** Before starting any ticket or refactor, read `context.md`, `architecture.md`, relevant entries in `decisions.md`, and the target ticket in `tickets/`.
2. **Write back what matters:**
   - Added a new module, UI, service, or data schema? Update `architecture.md`.
   - Made a non-obvious technical tradeoff or discovered a data/runtime quirk? Append an ADR to `decisions.md`.
   - Started, blocked, or finished a ticket? Update its file in `tickets/`.
3. **Keep it high-signal:** Prefer concise tables, exact file paths, and bulleted rationale over long prose. Outdated docs are worse than missing docs—fix inaccuracies immediately when you spot them.
