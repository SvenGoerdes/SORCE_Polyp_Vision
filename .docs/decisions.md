# Decisions & Non-Obvious Findings (ADRs)

Append a short entry whenever a significant architectural choice, tradeoff, or dataset quirk is discovered so future agents and parallel worktrees don't rediscover or undo it.

---

## ADR-001: Offline-First CPU/ONNX Primary Pipeline with Optional Compressed Gemini Cloud Assist
- **Status:** Accepted
- **Context:** Field laptops in Lombok lack GPUs and reliable internet, while Indonesian mobile data is metered (`~250,000 IDR / 30 GB`).
- **Decision:** Keep core scale calibration + segmentation 100% offline on CPU (`ISNet-general-use` / `BiRefNet-general-lite` ONNX via `onnxruntime`/`rembg`). Gate Gemini Vision/Health behind explicit optional cloud calls compressed to `1024px` (`q=82`, ~`87–89 KB/photo`, ~€0.039 per 1,000 corals).
- **Consequences:** All new features and UIs must degrade gracefully offline and never hard-require API keys for core area measurement.

## ADR-002: Known Dataset & Field-Photo Hygiene Pitfalls
- **Status:** Active constraint
- **Findings:**
  1. **Duplicate exports & 60 vs. 64 dataset accounting:** 4 files in `4. November 2025` (`B1`, `B2`, `C3`, `C6`) share identical MD5 hashes with `3. September 2025`, and `Nov C2` is missing. Notebook 01 benchmarks the 60 unique primary pairs (`lightweight_benchmark_60.csv`), while Notebook 02 evaluates all 64 available files (`sam3_benchmark_64.csv`, `gemini_benchmark_64.csv`) plus a dedicated `nov4_comparison.csv`. Keep MD5 deduplication as a warning/toggle in ingestion workflows rather than silently dropping files.
  2. **Olympus TG-7 EXIF orientation:** 4 top-down photos (`Nov E5`, `Mar D4/E5/F2`) carry spurious `EXIF Orientation = 8` tags that rotate horizontal slates 90° under naive loaders. Always load via `dataset.load_image_bgr()` (`cv2.IMREAD_IGNORE_ORIENTATION`) and serve EXIF-stripped JPEGs to browser canvases so UI clicks align 1:1 with backend masks.
  3. **September 2025 CPCe anomaly:** Manual September CPCe ground truth underestimates area by ~`1.54×` compared to all independent neural models (`ISNet`, `BiRefNet`, `FastSAM`, `SAM 2.1`, `SAM 3`, `Gemini 4 Carbon`) and smooth longitudinal growth curves. Benchmark analyses report both full-dataset metrics and the 47 consistently calibrated images (May, Jul, Nov 2025 + Mar 2026).

## ADR-003: Multi-Agent Parallel Development via Orca, `.docs/` Memory Layer, and Headless Playwright
- **Status:** Accepted
- **Context:** We want parallel feature development in [Orca](https://orca.dev/) using Antigravity (`agy`/Gemini) and Claude Code, with autonomous subagents that can self-test applications.
- **Decision:**
  - Use `AGENTS.md` as the single source of truth for agent instructions, with `CLAUDE.md` importing `@AGENTS.md`.
  - Store persistent project context in `.docs/` and pending work in `.docs/tickets/`.
  - Configure `orca.yaml` to run `uv sync --python 3.12` on worktree creation and share heavy gitignored folders (`Data`, `models`, `.cache`).
  - Configure Playwright MCP (`@playwright/mcp@latest --headless --isolated`) repo-locally for both Antigravity (`.agents/plugins/playwright/mcp_config.json`) and Claude Code (`.mcp.json`), paired with `@playwright/cli` documented in `.agents/skills/browser-testing/SKILL.md`.
- **Consequences:** Every parallel worktree stays isolated (own branch, ephemeral dev-server port, isolated headless browser profile) while sharing a consistent memory layer and tooling setup.

## ADR-004: Validated Two-Tier Model Selection & Local Sidecar Architecture
- **Status:** Accepted
- **Context:** Full 9-pipeline validation (`outputs/unified_model_leaderboard.csv`) across 47 consistently calibrated images and 64 total images established exact accuracy/latency/footprint trade-offs.
- **Decision:**
  - **Default offline batch model:** `ISNet-general-use` ONNX (`179 MB`, `0.69 s` CPU, `R² 0.9870`, `5.57%` median APE) paired with `ruler.py` (`32.5 ms`, `60/60` = `100%` accuracy).
  - **High-accuracy offline mode:** `BiRefNet-general-lite` ONNX (`224 MB`, `4.92 s` CPU, `R² 0.9874`, `91.5%` within ±10%).
  - **Interactive 1-click UI mask editor:** `SAM 2.1 Tiny` (`78 MB`, `0.42 s` CPU) for scientist positive/negative click corrections.
  - **Opt-in cloud assist & health model:** `Gemini 4 Carbon` (`86.8 KB/img`, `R² 0.9921`, `4.11%` median APE, `97.9%` within ±15%, zero-shot multi-label health & universal ruler fallback). Always protect with per-call timeouts and automatic retries (8/64 calls saw transient `504 DEADLINE_EXCEEDED` at high concurrency).
  - **Research reference only:** `Meta SAM 3` (`3.45 GB`, `0.98 s` M5 Pro MPS, `R² 0.9850`) is kept as a Mac MPS benchmark reference, not bundled for basic Windows laptops.
  - **Application architecture:** FastAPI local loopback sidecar (`src/polyp_vision/api/`) + SQLite (WAL) source of truth + optional embedded `chDB` (ClickHouse SQL) analytics + React/Vite/TypeScript frontend (browser-testable first via Playwright, then wrapped in Tauri v2 for Windows distribution).
- **Consequences:** Zero-internet field operation works out of the box at <1 s/photo, while scientists gain 1-click mask/ruler overrides, longitudinal replant tracking, and opt-in Gemini health diagnostics.

## ADR-005: Offline Individual Coral Re-ID & Batch Auto-Matching Pipeline
- **Status:** Accepted
- **Context:** When scientists import a fresh monitoring batch into an existing nursery, manually matching unlabeled photos (`IMG_0421.JPG`) to existing coral IDs (`B1`, `C2`, …) is slow and error-prone. We evaluated 31 local/offline approaches across 47 clean chronological longitudinal queries (`notebooks/03_coral_reid_matching_experiments.ipynb`, excluding the 4 MD5-identical Nov duplicates for zero leakage; random chance = `7.7%`).
- **Decision:**
  - **Mandatory ISNet background masking:** Cropping corals with ISNet masks onto neutral gray removes slate-change bias (`blue_slate` → `tank_banger` → `grid_slate`) and more than doubles accuracy (`21.3% → 42.6%` Hungarian on `DINOv2-S@224`).
  - **Locked-in Default Offline Re-ID Engine (`Single-89MB Winner-Lite`, `32.1 ms/view` CPU):** Frozen `vit_small_patch14_reg4_dinov2.lvd142m` (`336px`, 12-rotation + perspective TTA) + per-nursery `<1 MB` custom `CosineMetricHead` (CosFace+SupCon trained on 40× synthetic underwater augmentations in `<3s` CPU) + zero-extra-MB foreground dense patch Chamfer + CSLS hubness reduction + batch-centered offline ISNet area prior + Hungarian 1-to-1 assignment (**55.3% Hungarian**, **66.0% Top-3**, **0.727 Open-Set AUROC**). Locked in for optimal footprint-to-accuracy ratio and Phase 2 backbone reuse (offline coral health/bleaching).
  - **Deferred Optional Reference (`Dual-202MB`, `50.6 ms/view` CPU):** Adding `hf-hub:BVRA/MegaDescriptor-T-224` reaches **61.7% Hungarian / 61.8% macro**, **66.0% Top-3**, **0.733 Open-Set AUROC**; deferred as an optional future bundle to keep the field Windows installer lean.
  - **Preserve branch chirality (`flips=False`):** Horizontal mirror flips break branching coral handedness and cost `-10.6%` Hungarian accuracy; never use horizontal flips in Re-ID augmentation.
  - **Human-in-the-loop UX:** Present Hungarian 1:1 assignments side-by-side with previous-round thumbnails, Top-3 visual pickers with swap helpers, and open-set "Possible New Coral / Replant" flags rather than silent blind assignment.
  - **Future Phase 2 Synergy:** Public Indo-Pacific dataset `XL-SHAO/DINOv2-LoRA-coral-condition` (*Marine Pollution Bulletin 2026*) + `CoralScapes` (`Apache-2.0`) share the exact same `DINOv2-Small` backbone for a future `<1 MB` offline health/bleaching head.
- **Consequences:** Scientists can drop unlabeled dive batches into existing nurseries (defaulting dive date to today with 1-click override) and confirm matches rapidly offline, while the per-nursery adapter improves automatically with each round.
