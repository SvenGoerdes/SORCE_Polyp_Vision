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

## ADR-006: `FastCoralPipeline` End-to-End Speedclimbing (Zero Quality Regression)
- **Status:** Accepted (`outputs/speedclimbing_report.json`)
- **Context:** Baseline sequential execution (`rembg` ISNet + separate DINOv2-S TTA passes) took `14.49 s` (`1,114.8 ms/img`) on CPU and `10.45 s` (`804.0 ms/img`) on M5 Pro MPS for 13 × 12 MP field photos.
- **Decision:** Introduce `src/polyp_vision/fast_pipeline.py` (`FastCoralPipeline`) as the default batch path in `jobs.py` / `reid_service.py`:
  1. Direct ONNX Runtime ISNet session requesting only `['output_image']` (eliminates 11 unused side-supervision tensors & `rembg` PIL/float64 overhead); uses CoreML `NeuralNetwork` EP (`MLComputeUnits=ALL`, 2 sessions) on Apple Silicon and hardware-partitioned `CPUExecutionProvider` (`intra=4`, `allow_spinning=0`) on CPU laptops.
  2. Single-pass 1024px mask → native `area_px` + `384px` masked coral crop reuse (eliminates redundant `4000×3000` mask allocation).
  3. Fused batched DINOv2-S forward pass (`forward_features + forward_head`, MPS FP16 / CPU FP32) computing all 16 `rot12_persp` TTA embeddings + view-0 foreground patch tokens in one pass.
  4. 4-stage producer-consumer pipeline overlapping I/O+Ruler, ISNet ONNX, crop+TTA, and batched DINOv2-S.
- **Verified Results (13 × 12 MP March 2026 photos; 100% hard quality gate pass):**
  - `mps_auto` (MacBook Pro M5 Pro): **`1,532.8 ms`** (**`117.9 ms/img`**, **`6.82×`** vs MPS / **`9.45×`** vs CPU baseline; 60-img steady state **`98.9 ms/img`**).
  - `cpu_only` (field laptop proxy): **`8,673.9 ms`** (**`667.2 ms/img`**, **`1.67×`** speedup).
  - Hard quality parity: `60/60` ruler, Area `R² = 0.9869`, `MAPE = 6.94%`, Re-ID `55.3%` Hungarian / `66.0%` Top-3 / `44.7%` Top-1 (`+2.1%`), `0.727` AUROC, MPS-vs-CPU embedding cosine `0.999902`, max area delta `0.0053 cm²`.

## ADR-007: Public Coral Dataset Research — NOAA Hard-Negatives & Zero-Extra-Backbone Multi-Scale Re-ID
- **Status:** Accepted (`research/public_coral_datasets_report.md`)
- **Context:** Evaluated 60 zero-leakage experiments across 14 pretrained vision/biology/wildlife backbones and public coral datasets (`NOAA Pacific Benthic Cover T1`, `CoralScapesV2`, `BioCLIP`, `MiewID-msv3`, `DINOv3`, `EVA-02`, `Wildflow Sweet-Corals`, `Seatizen Atlas`).
- **Findings & Decision:**
  1. **Keep `vit_small_patch14_reg4_dinov2.lvd142m` (`Apache-2.0`, `88.2 MB`):** No compact (`<= 115 MB`) or domain-specific checkpoint beat it standalone. Controlled ablation proved `CoralScapesV2` coral semantic LoRA *hurts* individual coral Re-ID (`-10.6%` zero-shot / `-6.4%` full-stack Hungarian) by collapsing within-species variance across branching *Acropora* individuals.
  2. **Integrate Free-Lunch NOAA Hard-Negative Bank (`+0.37 MB`, `+0.0 ms` inference, US Public Domain):** 240 public Pacific hard-coral crops from `NMFS-OSI/noaa-pacific-benthic-cover-t1` embedded into `models/.cache/public_corals/noaa_hardneg_dinov2s_336.npy` lift `Winner-Lite@336` from `55.3% → 57.4%` Hungarian (`+2.1%`), `42.6% → 44.7%` Top-1, and `0.727 → 0.731` Open-Set AUROC. Integrated into `reid_service.py` with per-class weight balancing and calibrated `open_set_threshold = 0.50`.
  3. **Add Optional Multi-Scale `winner_lite_multiscale_90mb` (`90.2 MB`, 100% Apache-2.0 + Public Domain):** Reusing the exact same DINOv2-S checkpoint at `336px (NOAA-HN) + 448px` matches `Dual-202MB Champion` at **`61.7%` Hungarian**, achieves **`#1` `61.5%` March 2026 Hungarian**, and sets a new **`#1` `0.748` Open-Set AUROC** record while saving `112 MB` and removing `MegaDescriptor`'s non-commercial `CC-BY-NC-4.0` license.

## ADR-008: Distil Labs Offline Coral Triage & Dive Briefing SLM (`sorce-coral-triage`, `Qwen3-4B`)
- **Status:** Accepted (`distil_labs/README.md`, `distil_labs/run_log.md`)
- **Context:** Biologists need offline structured triage (`accept | flag_recheck | urgent_dive_inspect | replant_candidate | recalibrate_ruler` + Kara's 9 health tags) and dive-team anomaly briefings working **100% from measurement metrics without requiring free-text notes** (`Data/CPCE Result Growth Rate.xlsx` has zero free-text notes).
- **Decision:** Use **Distil Labs** (`distil` CLI v0.43.0, teacher `zai.glm-5.3-low-thinking`) to generate and audit 1,151 spotless JSON-structured distillation examples (`82.3%` empty `field_note`), fine-tune `Qwen/Qwen3-4B-Instruct-2507` via 2-stage LoRA SFT (`val_loss 3.078 → 0.595`), fuse & quantize to `Q4_K_M` GGUF (`2.38 GB`, gitignored in `models/distil_labs/`), and serve locally via Ollama (`sorce-coral-triage:latest`, auto-detected by `src/polyp_vision/api/slm.py` with deterministic offline fallback).
- **Verified Unseen 20-Row Eval:** JSON/Schema validity `100% / 100%` (up from `90%`), Overall Primary Accuracy **`60.0% → 90.0%` (`+30.0%`, matching teacher)**, `coral_triage` Decision Accuracy **`57.1% → 92.9%` (`+35.8%`, beating teacher)**, Sep-2025 Calibration Dip **`1/3 → 3/3 (100%)`**, Mature Replant **`0/2 → 2/2 (100%)`**, Kara 9-Tag Jaccard **`0.679 → 0.893`**, `0` hallucinated coral slots, `~650–924 ms` local triage / `~4.0 s` dive brief. Distil Labs remaining balance: **`$199.76 / $200.00`**.

## ADR-009: Cross-Platform Packaging (Docker + Tauri v2) & Multimodal UI Hillclimbing
- **Status:** Accepted
- **Decision:**
  - Provide both **Docker / Docker Compose** (`Dockerfile`, `docker-compose.yml` mounting `./Data`, `./models`, persistent `polyp_vision_data` volume, optional Ollama host bridge) and **Tauri v2** desktop packaging (`frontend/src-tauri/`, PyInstaller `scripts/build_sidecar.py`) for platform-independent offline deployment.
  - Serve UI-facing masked coral crops (`GET /api/measurements/{id}/crop.jpg?bg=navy`) composited onto Deep Ocean Navy `#050C16` while preserving neutral-gray `(128, 128, 128)` internal crops for `DINOv2-S` Re-ID parity.
  - Standardize the UI on the SORCE Deep Ocean Navy OKLCH design system (following Jakub Krehel craft skills) validated across 15 iterative `1440×900` headless Playwright captures scored by a 4-model ensemble (`Gemini 4 Neon` up to `9.12`, `Gemini 3.8 Flash` up to `9.50`, `Claude Opus` up to `8.61`, `OpenAI gpt-5.6-terra` up to `8.55`; ensemble progression `8.05 -> 8.77` peak / `8.76` final Iter 15 with `scientific_trust_clarity 9.05` and `demo_pitch_impact 9.03`, 0 console errors).

## ADR-010: Optional Online Voice via Gradium (Dictated Notes + Read-Aloud Briefing)
- **Status:** Accepted (ticket `0008`)
- **Context:** The pitch needs a further partner technology. The core must stay offline, so voice can only be an opt-in online extra, like Gemini.
- **Decision:** Two thin relay routes in `src/polyp_vision/api/routes/voice.py` call Gradium's REST API (`/speech/asr`, `/speech/tts`, header `x-api-key`) with `GRADIUM_API_KEY` from `.env`; the browser never sees the key. The browser records raw PCM and encodes WAV itself (`frontend/src/lib/voice.ts`), because Gradium does not accept MediaRecorder's WebM and field laptops have no ffmpeg. Dictated text is appended to the triage field note, so the local Distil Labs model evaluates it. TTS input is capped at 1,400 characters (free tier: 1,500 per session).
- **Consequences:** Without key or internet the routes return 503 and the buttons show the reason; nothing else changes. No streaming/WebSocket on purpose (KISS).
