# Architecture — SORCE Polyp Vision

## 1. Mission & Deployment Constraints

SORCE Polyp Vision measures coral fragment projected planar area ($\text{cm}^2$), tracks longitudinal growth across monitoring dates, and supports coral health diagnostics for SORCE nurseries in Lombok, Indonesia.

- **Primary target:** Basic field Windows laptops running **100% offline on CPU** (ONNX Runtime / Python 3.12).
- **Optional cloud assist:** Ultra-low-bandwidth **Google Gemini 4 Carbon** Vision/Health integration (`1024px` JPEG, `q=82`, ~`87–89 KB/photo`, ~€0.039 per 1,000 corals on Indonesian mobile data) for difficult frames, universal ruler fallback, and multi-label coral health diagnostics.
- **Data sensitivity:** Raw unpublished SORCE imagery (`Data/`), credentials (`.env`), runtime app databases (`.polyp_vision_data/`), and model weight binaries (`models/`, `*.onnx`, `*.pt`, `*.ts`) are strictly gitignored.

## 2. Repository Map

```text
├── AGENTS.md / CLAUDE.md        # Agent operating contract & cross-CLI instructions
├── orca.yaml                    # Orca parallel worktree setup & shared directories
├── .mcp.json                    # Repo-scoped Playwright MCP config (Claude Code)
├── .agents/
│   ├── plugins/playwright/      # Repo-scoped Playwright MCP plugin (Antigravity)
│   └── skills/browser-testing/  # Headless Playwright MCP + @playwright/cli skill
├── .docs/
│   ├── README.md                # Memory layer index
│   ├── architecture.md          # This file
│   ├── decisions.md             # ADRs & scientific findings (ADR-001..ADR-009)
│   ├── api_contract.md          # Unified REST + SSE API specification
│   └── tickets/                 # Implemented ticket queue (0001..0007)
├── src/polyp_vision/
│   ├── dataset.py               # CPCe Excel parser, MD5 duplicate detector, EXIF-safe loader
│   ├── ruler.py                 # 3-type automatic scale calibrator (blue_slate, tank_banger, grid_slate)
│   ├── segmenters.py            # Offline segmenters (BiRefNet ONNX, ISNet ONNX, SAM 2.1 Tiny + segment_from_points)
│   ├── fast_pipeline.py         # Fused 4-stage FastCoralPipeline (CoreML/ORT ISNet + FP16/CPU DINOv2-S, 9.45× speedup)
│   ├── cloud_and_sam3.py        # Google Gemini 4 Carbon (google-genai) & Meta SAM 3 MPS wrappers
│   ├── reid.py                  # Offline Individual Coral Re-ID (DINOv2-S + CosineMetricHead + Hungarian)
│   ├── metrics.py               # MAE, MAPE, R², Pearson r, Bland–Altman LoA
│   ├── viz.py                   # Validation plots, unified leaderboard & mask overlay renderers
│   └── api/                     # FastAPI local loopback sidecar (SQLite WAL, chDB, Ollama SLM, Re-ID, CPCe Export)
├── frontend/
│   ├── src/                     # React 19 + TS + Vite + Tailwind v4 workbench (Import, Match Review, Review, Analytics, Export)
│   ├── public/sorce-logo.png    # Transparent off-white SORCE turtle-wave mark
│   └── src-tauri/               # Tauri v2 Windows/macOS desktop wrapper & sidecar lifecycle manager
├── distil_labs/                 # Distil Labs teacher distillation + local MLX Qwen3-4B LoRA -> GGUF -> Ollama pipeline
├── research/                    # Zero-leakage 60-run public coral dataset & checkpoint Re-ID benchmark
├── tests/api/                   # Automated backend regression suite (21+ tests)
├── Dockerfile / docker-compose.yml # Cross-platform offline-first container deployment
├── scripts/
│   ├── download_models.py                   # Offline model weight pre-fetcher (~500 MB)
│   ├── dev_stack.py                         # Single-command ephemeral-port FastAPI + Vite dev launcher
│   ├── build_sidecar.py                     # PyInstaller --onedir Windows/macOS sidecar packager
│   ├── seed_sorce_demo.py                   # Real SORCE May–Nov 2025 baseline seeder (leaves Mar 2026 unimported)
│   ├── benchmark_speedclimbing.py           # Reproducible MPS & CPU speedclimbing harness with hard quality gates
│   ├── check_gemini_and_download_sam3.py    # Gemini API check & SAM 3 weight downloader
│   ├── build_notebook_01.py / 02.py         # Reproducible notebook generators
│   └── run_notebook.py                      # Headless in-process notebook runner
├── notebooks/                   # Executed benchmark & validation notebooks (01, 02 & 03 Re-ID)
└── outputs/                     # Committed benchmark CSVs, speedclimbing_report.json & validation figures
```

## 3. Validated Core Processing Pipeline (9-Pipeline Benchmark)

1. **Ingestion (`dataset.py`)**: Load field photos via `load_image_bgr()` ignoring spurious Olympus TG-7 `EXIF Orientation = 8` tags, compute MD5 hashes to flag duplicate exports, and join with CPCe ground-truth Excel sheets.
2. **Automatic Scale Calibration (`ruler.py`)**: Classify all 3 field scale setups (`blue_slate`, `tank_banger`, `grid_slate`) and compute `px/cm` with **60/60 (100%) accuracy** in **`32.5 ms/img` on CPU** (`0 MB` weights).
3. **Segmentation & Area (`segmenters.py`, `cloud_and_sam3.py`)** — validated on 47 consistently calibrated photos (May, Jul, Nov 2025 + Mar 2026; full 60/64-image data in `outputs/unified_model_leaderboard.csv`):
   - **Default Fast Offline Field Model:** **`ISNet-general-use` (ONNX)** — `179 MB`, **`0.69 s` CPU**, `MAE 2.31 cm²`, `MAPE 6.94%`, `Median APE 5.57%`, **`R² 0.9870`**, `85.1%` within ±10%.
   - **High-Accuracy Offline Option:** **`BiRefNet-general-lite` (ONNX)** — `224 MB`, `4.92 s` CPU, `MAE 2.25 cm²`, `MAPE 6.36%`, `Median APE 5.57%`, **`R² 0.9874`**, `91.5%` within ±10%.
   - **Interactive 1-Click Mask Refiner:** **`SAM 2.1 Tiny` (`sam2.1_t.pt`)** — `78 MB`, `0.42 s` CPU, `R² 0.9556`; powers scientist add/remove point refinement in the UI.
   - **Best Overall (Optional Cloud Assist):** **`Gemini 4 Carbon (E2E ruler + BBox + SAM 2.1 Tiny)`** — `86.8 KB/img` compressed JPEG, `MAE 2.00 cm²`, `MAPE 5.54%`, **`Median APE 4.11%`**, **`R² 0.9921`**, **`97.9%` within ±15%**, zero-shot multi-label coral health diagnostics.
   - **Heavy Local Research Reference:** **`Meta SAM 3` (`sam3.pt`)** — `3.45 GB`, `0.98 s` on Apple M5 Pro MPS (`R² 0.9850`, `Median APE 5.57%`; too heavy for field Windows CPUs).
4. **Metrics & Visualization (`metrics.py`, `viz.py`)**: Convert segmented mask pixels via `area_px / (px_per_cm ** 2)` into $\text{cm}^2$, compute Bland–Altman agreement (matching *FragSize* 2026), and plot longitudinal growth trajectories.

## 4. Full-Stack Local Application Architecture (Implemented: Tickets `0001`–`0007`)

All 7 tickets are implemented, verified end-to-end in headless Playwright on real SORCE data, and packaged for browser dev, **Docker / Docker Compose**, and **Tauri v2 Windows/macOS Desktop**:

```text
React 19 + TypeScript + Vite + Tailwind v4 (Browser / Docker / Tauri v2 Desktop)
        │  REST JSON + SSE batch progress + EXIF-stripped JPEGs & Deep-Ocean-Navy masked crops
        ▼
FastAPI Local Sidecar (src/polyp_vision/api/, loopback 127.0.0.1:<ephemeral>)
   ├── Fused FastCoralPipeline (src/polyp_vision/fast_pipeline.py):
   │     ruler.py + CoreML/ORT ISNet ONNX + Single-Pass DINOv2-S@336 Re-ID (117.9 ms/img M5 Pro MPS; 667.2 ms/img CPU)
   ├── Interactive Review: SAM 2.1 Tiny point refinement + 2-Pt manual ruler + opt-in Gemini 4 Carbon (~87 KB JPEG)
   ├── Offline Coral Re-ID: Winner-Lite 89 MB + NOAA 240-coral Hard-Negatives (+0.37 MB) + balanced CosineMetricHead + Hungarian 1:1
   ├── Local SQLite (WAL) store (9 tables): nurseries / structures / coral_slots / sessions / measurements / embeddings / adapters / proposals / jobs
   ├── Embedded ClickHouse chDB over atomic local Parquet snapshot (with identical-schema SQLite fallback)
   ├── Distil Labs Offline SLM (Ollama `sorce-coral-triage`, Qwen3-4B Q4_K_M, 90.0% primary / 92.9% triage) + deterministic fallback
   └── 3-sheet CPCe-compatible .xlsx (round-trip verified) + tidy longitudinal .csv exporter
```

- **Ticket `0001` (`done`):** Backend Core (`FastAPI` sidecar, SQLite WAL, `ModelRegistry` + `FastCoralPipeline`, EXIF-safe image/mask/navy-crop serving, folder scan + MD5 dedup, SSE batch queue).
- **Ticket `0002` (`done`):** Interactive Review API (`SAM2PromptedSegmenter.segment_from_points`, 2-point ruler override, Kara's 9-tag multi-label health review, opt-in Gemini 4 Carbon assist, replant slots).
- **Ticket `0003` (`done`):** Longitudinal Analytics (embedded `chDB` ClickHouse SQL + SQLite fallback), Distil Labs offline `Qwen3-4B` SLM adapter (`sorce-coral-triage`), and CPCe `.xlsx`/`.csv` exporter.
- **Ticket `0004` (`done`):** Frontend Core (`frontend/` React 19 + Vite + Tailwind v4 in SORCE Deep Ocean Navy): Import & Folder Staging + Interactive Review Workbench Canvas (double-edge outer+hole overlay, SAM 2.1 points, 2-pt ruler, Compare Previous split, health chips, 2-tab Offline Qwen3-4B / Gemini panel).
- **Ticket `0005` (`done`):** Frontend Longitudinal Analytics Dashboard (5-hue + 5-dash growth curves, 14-cell sequential survival heatmap + replant modal, offline Dive-Team Briefing) & Export Preview UI.
- **Ticket `0006` (`done`):** Cross-platform `Dockerfile` + `docker-compose.yml`, Tauri v2 Rust sidecar wrapper (`cargo check` clean), PyInstaller sidecar packager, `dev_stack.py`, security hardening, and Playwright E2E regression suite.
- **Ticket `0007` (`done`):** Offline Individual Coral Re-ID Auto-Matching (`reid_service.py` with NOAA Hard-Negatives + balanced `CosineMetricHead` + calibrated `τ = 0.50`, Side-by-Side `MatchReviewView` with seamless navy coral crops, 3-tier confidence badges, implausible-growth guard, Hungarian 1:1 Swap, and Open-Set New/Replant controls).
