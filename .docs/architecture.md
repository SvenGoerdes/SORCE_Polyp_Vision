# Architecture — SORCE Polyp Vision

## 1. Mission & Deployment Constraints

SORCE Polyp Vision measures coral fragment projected planar area ($\text{cm}^2$), tracks longitudinal growth across monitoring dates, and supports coral health diagnostics for SORCE nurseries in Lombok, Indonesia.

- **Primary target:** Basic field Windows laptops running **100% offline on CPU** (ONNX Runtime / Python 3.12).
- **Optional cloud assist:** Ultra-low-bandwidth Google Gemini Vision/Health integration (`1024px` JPEG, ~`89 KB/photo`) for difficult frames and health assessment on Indonesian mobile data.
- **Data sensitivity:** Raw unpublished SORCE imagery (`Data/`), credentials (`.env`), and model weight binaries (`models/`, `*.onnx`, `*.pt`, etc.) are strictly gitignored.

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
│   └── tickets/                 # Implementation ticket queue
├── src/polyp_vision/
│   ├── dataset.py               # CPCe Excel parser, MD5 duplicate detector, EXIF-safe loader
│   ├── ruler.py                 # 3-type automatic scale calibrator (blue_slate, tank_banger, grid_slate)
│   ├── segmenters.py            # Offline segmenters (BiRefNet ONNX, ISNet ONNX, SAM 2.1 Tiny, FastSAM-s, YOLOE-11s, OpenCV)
│   ├── cloud_and_sam3.py        # Google Gemini (google-genai) & Meta SAM 3 MPS wrappers
│   ├── metrics.py               # MAE, MAPE, R², Pearson r, Bland–Altman LoA
│   └── viz.py                   # Validation plots & mask overlay renderers
├── scripts/
│   ├── download_models.py                   # Offline model weight pre-fetcher (~500 MB)
│   ├── check_gemini_and_download_sam3.py    # Gemini API check & SAM 3 weight downloader
│   ├── build_notebook_01.py                 # Reproducible Notebook 01 generator
│   ├── build_notebook_02.py                 # Reproducible Notebook 02 generator
│   └── run_notebook.py                      # Headless in-process notebook runner
├── notebooks/                   # Benchmark & validation notebooks
└── outputs/                     # Committed benchmark CSV & validation figures
```

## 3. Core Processing Pipeline

1. **Ingestion (`dataset.py`)**: Load field photos with EXIF-orientation safety, detect MD5 duplicate exports, and align against CPCe ground-truth Excel sheets.
2. **Scale Calibration (`ruler.py`)**: Classify the field scale reference (`blue_slate`, `tank_banger`, `grid_slate`) and compute `px/cm` (`~32.5 ms/img` on CPU, `0 MB` weights).
3. **Segmentation (`segmenters.py`)**:
   - Best accuracy offline: **`BiRefNet-general-lite` (ONNX)** (`224 MB`, `4.92 s` CPU, `MAPE 6.36%`, `R² 0.9874`).
   - Best speed/accuracy offline: **`ISNet-general-use` (ONNX)** (`179 MB`, `0.69 s` CPU, `MAPE 6.94%`, `R² 0.9870`).
4. **Area & Metrics (`metrics.py`, `viz.py`)**: Convert segmented mask pixels via `(px/cm)^2` into $\text{cm}^2$, compute agreement stats, and render overlays/trajectories.
5. **Optional Cloud Assist (`cloud_and_sam3.py`)**: Downscale to `1024px` (`q=82`) before calling Gemini Vision/Health APIs.

## 4. Planned Extensions

*(Update this section as UI, backend API, or desktop/web field app tickets are designed and shipped.)*
