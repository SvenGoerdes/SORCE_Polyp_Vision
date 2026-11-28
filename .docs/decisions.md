# Decisions & Non-Obvious Findings (ADRs)

Append a short entry whenever a significant architectural choice, tradeoff, or dataset quirk is discovered so future agents and parallel worktrees don't rediscover or undo it.

---

## ADR-001: Offline-First CPU/ONNX Primary Pipeline with Optional Compressed Gemini Cloud Assist
- **Status:** Accepted
- **Context:** Field laptops in Lombok lack GPUs and reliable internet, while Indonesian mobile data is metered.
- **Decision:** Keep core scale calibration + segmentation 100% offline on CPU (`BiRefNet-general-lite` / `ISNet-general-use` ONNX via `onnxruntime`/`rembg`). Gate Gemini Vision/Health behind explicit optional cloud calls compressed to `1024px` (`q=82`, ~`89 KB/photo`).
- **Consequences:** All new features and UIs must degrade gracefully offline and never hard-require API keys for core area measurement.

## ADR-002: Known Dataset & Field-Photo Hygiene Pitfalls
- **Status:** Active constraint
- **Findings:**
  1. **Duplicate exports:** 4 files in `4. November 2025` (`B1`, `B2`, `C3`, `C6`) are MD5 duplicates of `3. September 2025`; `Nov C2` is missing. Keep MD5 deduplication in ingestion workflows.
  2. **Olympus TG-7 EXIF orientation:** Some top-down photos carry spurious `EXIF Orientation = 8` tags that rotate horizontal slates 90° under naive loaders. Always use orientation-aware loading from `dataset.py`.
  3. **September 2025 CPCe anomaly:** Manual September CPCe ground truth underestimates area by ~`1.54×` compared to all 4 independent neural models and smooth longitudinal growth curves. Benchmark analyses separate the 47 consistently calibrated images from the full 60-image set.

## ADR-003: Multi-Agent Parallel Development via Orca, `.docs/` Memory Layer, and Headless Playwright
- **Status:** Accepted
- **Context:** We want parallel feature development in [Orca](https://orca.dev/) using Antigravity (`agy`/Gemini) and Claude Code, with autonomous subagents that can self-test applications.
- **Decision:**
  - Use `AGENTS.md` as the single source of truth for agent instructions, with `CLAUDE.md` importing `@AGENTS.md`.
  - Store persistent project context in `.docs/` and pending work in `.docs/tickets/`.
  - Configure `orca.yaml` to run `uv sync --python 3.12` on worktree creation and share heavy gitignored folders (`Data`, `models`, `.cache`).
  - Configure Playwright MCP (`@playwright/mcp@latest --headless --isolated`) repo-locally for both Antigravity (`.agents/plugins/playwright/mcp_config.json`) and Claude Code (`.mcp.json`), paired with `@playwright/cli` documented in `.agents/skills/browser-testing/SKILL.md` for token-efficient subagent runs.
- **Consequences:** Every parallel worktree stays isolated (own branch, ephemeral dev-server port, isolated headless browser profile) while sharing a consistent memory layer and tooling setup.
