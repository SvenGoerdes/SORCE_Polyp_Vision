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
│   ├── decisions.md             # ADRs & scientific findings
│   └── tickets/                 # Parallel implementation ticket queue (0001..0006)
├── src/polyp_vision/
│   ├── dataset.py               # CPCe Excel parser, MD5 duplicate detector, EXIF-safe loader
│   ├── ruler.py                 # 3-type automatic scale calibrator (blue_slate, tank_banger, grid_slate)
│   ├── segmenters.py            # Offline segmenters (BiRefNet ONNX, ISNet ONNX, SAM 2.1 Tiny, FastSAM-s, YOLOE-11s, OpenCV)
│   ├── cloud_and_sam3.py        # Google Gemini 4 Carbon (google-genai) & Meta SAM 3 MPS wrappers
│   ├── reid.py                  # Offline Individual Coral Re-ID (DINOv2-S + CosineMetricHead + MegaDesc-T + Hungarian)
│   ├── metrics.py               # MAE, MAPE, R², Pearson r, Bland–Altman LoA
│   └── viz.py                   # Validation plots, unified leaderboard & mask overlay renderers
├── scripts/
│   ├── download_models.py                   # Offline model weight pre-fetcher (~500 MB)
│   ├── check_gemini_and_download_sam3.py    # Gemini API check & SAM 3 weight downloader
│   ├── build_notebook_01.py                 # Reproducible Notebook 01 generator
│   ├── build_notebook_02.py                 # Reproducible Notebook 02 generator
│   └── run_notebook.py                      # Headless in-process notebook runner
├── notebooks/                   # Executed benchmark & validation notebooks (01, 02 & 03 Re-ID)
└── outputs/                     # Committed benchmark CSVs (60/64-img, Re-ID) & validation figures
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

## 4. Planned Extensions (Backend + Frontend + Desktop Sidecar)

Implemented via non-overlapping parallel tickets in `.docs/tickets/` (`0001`–`0006`):

```text
React + TypeScript + Vite (Browser Dev / Tauri v2 Windows Desktop)
        │  REST JSON + SSE progress + EXIF-stripped JPEG/PNG proxy
        ▼
FastAPI Local Sidecar (src/polyp_vision/api/, loopback 127.0.0.1:<ephemeral>)
   ├── Lazy ModelRegistry: ruler.py + ISNet ONNX (default) + BiRefNet + SAM 2.1 Tiny + opt-in Gemini 4 Carbon
   ├── Single-worker CPU batch queue + SSE/polling progress
   ├── Local SQLite (WAL) store: nurseries / structures / coral_slots (with replant_cycle) / sessions / measurements
   ├── Optional embedded chDB (ClickHouse SQL over local Parquet) with SQLite fallback for longitudinal analytics
   ├── Optional offline Distil Labs SLM adapter (with deterministic rule fallback) for dive-team anomaly briefs
   └── CPCe-compatible matrix .xlsx + tidy longitudinal .csv exporter
```

- **Ticket `0001`:** Backend Core (FastAPI sidecar, SQLite WAL store, `ModelRegistry`, EXIF-safe image/mask proxy, folder scan + MD5 dedup, single-worker batch queue + SSE).
- **Ticket `0002`:** Interactive Review API (`SAM2PromptedSegmenter.segment_from_points`, 2-point manual ruler override, Kara's multi-label health review, opt-in Gemini 4 Carbon assist, replant slots).
- **Ticket `0003`:** Longitudinal Analytics (`chDB` ClickHouse SQL + SQLite fallback), Distil Labs offline SLM triage adapter, and CPCe Excel/CSV exporter.
- **Ticket `0004`:** Frontend Core (`frontend/` React + Vite + Tailwind): Batch Import & Folder Mapper + Interactive Review Workbench Canvas (polygon+hole overlay, 1-click SAM2 add/remove points, 2-point ruler tool, health chips).
- **Ticket `0005`:** Frontend Longitudinal Analytics Dashboard (growth curves with replant splits, survival heatmap, anomaly alerts, SLM brief) & Export UI.
- **Ticket `0006`:** Tauri v2 Windows desktop sidecar wrapper, Aikido security audit, and full Playwright E2E regression suite.
- **Ticket `0007`:** Offline Individual Coral Re-ID Auto-Matching (`reid.py` API, SQLite `coral_embeddings` + incremental `<1 MB` `CosineMetricHead`, New-vs-Existing Nursery & Today-default Date UX, Side-by-Side `MatchReviewView` with Top-3 picker, swap helper & open-set new/replant coral handling).
