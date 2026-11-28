# SORCE Polyp Vision 🪸

Automated coral fragment projected planar area ($\text{cm}^2$) measurement, longitudinal growth tracking, and health monitoring for [SORCE](https://sorce.org/expeditions/) coral restoration nurseries in Lombok, Indonesia.

Built for **Big Berlin Hack 2026** — engineered **offline-first** for basic field Windows laptops (CPU/ONNX, zero internet required) with optional ultra-low-bandwidth (`89 KB/photo`, ~€0.04 per 1,000 corals on Indonesian mobile data) **Google Gemini** cloud assist for difficult frames and coral health diagnostics.

---

## Key Benchmark Results (Validated Against SORCE CPCe Ground Truth)

All local models were benchmarked **100% offline on CPU** across 60 clean image/ground-truth pairs (13 coral fragments across 5 monitoring dates, May 2025 – March 2026, covering 3 completely different field scale-bar setups).

### 1. Automatic Multi-Ruler Scale Calibration (`0 MB`, `32.5 ms/img` CPU)

| Field Scale Setup | Detection & Classification Accuracy | Mean Confidence | Measured `px/cm` Range | Avg Time (CPU) |
| :--- | :---: | :---: | :---: | :---: |
| White slate + blue 0.5/1.0 cm ticks (`May`, `Sep`, `Nov 2025`) | **34 / 34 (100%)** | 0.95 | 245 – 446 | 33.7 ms |
| Black cylindrical tank banger, arbitrary angle (`Jul 2025`) | **13 / 13 (100%)** | 1.00 | 316 – 467 | 37.6 ms |
| White slate + 15 cm / 6 in grid ruler (`Mar 2026`) | **13 / 13 (100%)** | 0.83 | 179 – 259 | 24.5 ms |
| **Total** | **60 / 60 (100%)** | **0.93** | — | **32.5 ms** |

### 2. All Local, MPS & Cloud Models (47 Consistently Calibrated Images: May, Jul, Nov 2025 & Mar 2026)

| Model | Runtime | Weights | Avg Latency | MAE ($\text{cm}^2$) | MAPE | Median APE | Within ±10% | Within ±15% | $R^2$ | Pearson $r$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Gemini 4 Carbon (E2E ruler + BBox + SAM2.1-t)`** *(Best Overall)* | Cloud (87 KB) + Local | 78 MB | 13.7 s | **2.00** | **5.54%** | **4.11%** | **87.2%** | **97.9%** | **0.9921** | **0.9971** |
| **`BiRefNet-general-lite` (ONNX)** | Offline CPU | 224 MB | 4.92 s | 2.25 | 6.36% | 5.57% | **91.5%** | 95.7% | 0.9874 | 0.9948 |
| **`ISNet-general-use` (ONNX)** *(Best Offline Field Model)* | Offline CPU | **179 MB** | **0.69 s** | 2.31 | 6.94% | 5.57% | 85.1% | 91.5% | 0.9870 | 0.9944 |
| **`Meta SAM 3` (`sam3.pt`)** | Local M5 Pro MPS | 3,450 MB | 0.98 s | 2.57 | 7.14% | 5.57% | 80.9% | 93.6% | 0.9850 | 0.9948 |
| **`Gemini 4 Carbon (BBox + SAM2.1-t + CV ruler)`** | Cloud (87 KB) + Local | 78 MB | 13.7 s | 2.79 | 6.86% | 6.09% | 78.7% | 93.6% | 0.9808 | 0.9946 |
| **`FastSAM-s` (CNN)** | Offline CPU | **24 MB** | **0.13 s** | 5.12 | 29.01% | 7.35% | 68.1% | 83.0% | 0.9256 | 0.9649 |
| **`SAM 2.1 Tiny` (Prompted)** | Offline CPU | 78 MB | 0.42 s | 3.83 | 8.71% | 7.36% | 68.1% | 87.2% | 0.9556 | 0.9848 |
| **`YOLOE-11s-seg` (Zero-shot open-vocab)** | Offline CPU | 28 MB | **0.07 s** | 20.22 | 40.42% | 11.10% | 46.8% | 55.3% | -0.1194 | 0.5628 |
| **`OpenCV Lab/HSV` baseline** | Offline CPU | 0 MB | 0.05 s | 8.39 | 49.30% | 17.83% | 29.8% | 42.6% | 0.8270 | 0.9329 |

> **Scientific Data-Hygiene Findings Surfaced by the Pipeline:**
> 1. **Duplicate & missing export files**: 4 files in `4. November 2025` (`B1`, `B2`, `C3`, `C6`) were byte-for-byte MD5 duplicates of `3. September 2025`, and `Nov C2` was missing.
> 2. **Olympus TG-7 EXIF orientation**: 4 top-down shots carried spurious `EXIF Orientation = 8` tags that rotated horizontal slates 90° under standard loaders; handled automatically via orientation-aware loading.
> 3. **September 2025 manual CPCe calibration anomaly**: Across all 13 September 2025 photos (shot on the *exact same* `CM` blue slate as November 2025), all 4 independent neural models agreed tightly with each other ($r > 0.93$) and produced smooth biological exponential growth curves from July → September → November → March, whereas the manual September CPCe column underestimated areas by ~1.54× (showing corals flat/shrinking before jumping 2.5–3× in November).

### 3. Low-Bandwidth Cloud Assist (Indonesian Mobile Data Economics)

Compressing `4000×3000` (`5.75 MB`) field JPEGs to `1024px` (`q=82`) reduces upload volume by **64.5×** to **`89.1 KB/photo`** (`85 MB` per 1,000 corals — ~`692 IDR` / **€0.039** at SORCE's `250,000 IDR / 30 GB` Lombok mobile data rate).

---

## Repository Structure

```text
├── notebooks/
│   ├── 01_lightweight_models_benchmark.ipynb   # Executed 60-image x 6-model offline benchmark & Bland–Altman plots
│   └── 02_gemini_and_sam3_benchmark.ipynb      # Mobile bandwidth analysis + Gemini Vision/Health & SAM 3 MPS benchmark
├── src/polyp_vision/
│   ├── dataset.py                              # CPCe Excel parser, MD5 duplicate detector, EXIF-safe loader
│   ├── ruler.py                                # Automatic 3-type scale calibrator (blue_slate, tank_banger, grid_slate)
│   ├── segmenters.py                           # OpenCV, FastSAM-s, YOLOE-11s, ISNet ONNX, BiRefNet ONNX, SAM 2.1 Tiny
│   ├── cloud_and_sam3.py                       # Google Gemini (google-genai) & Meta SAM 3 MPS wrappers
│   ├── metrics.py                              # MAE, MAPE, R², Pearson r, Bland–Altman LoA
│   └── viz.py                                  # Scientific validation plots & mask overlay renderers
├── scripts/
│   ├── download_models.py                      # One-time offline weight pre-fetcher
│   ├── build_notebook_01.py                    # Reproducible Notebook 01 generator
│   ├── build_notebook_02.py                    # Reproducible Notebook 02 generator
│   └── run_notebook.py                         # Headless in-process notebook executor
└── outputs/
    ├── lightweight_benchmark_60.csv            # Full 60-image quantitative predictions & latencies
    ├── fig_validation_47.png                   # Predicted vs. CPCe + Bland–Altman agreement
    ├── fig_growth_trajectories.png             # Longitudinal coral growth curves (May 2025 – Mar 2026)
    └── fig_model_mask_grid.jpg                 # Side-by-side mask & bbox overlays across all 3 ruler setups
```

## Quickstart

```bash
# 1. Install Python 3.12 dependencies with uv
uv sync --python 3.12

# 2. Pre-download lightweight local models (~500 MB total, then runs 100% offline)
.venv/bin/python scripts/download_models.py

# 3. Optional: add API keys for Notebook 02 (Gemini Vision/Health + gated SAM 3)
cp .env.example .env

# 4. Launch JupyterLab
.venv/bin/jupyter lab notebooks/
```

## Privacy & Security

- Raw unpublished SORCE academic photos (`Data/`), credentials (`.env`), and large model weight binaries (`models/`, `*.pt`, `*.onnx`, `*.ts`) are excluded via `.gitignore`.
- Zero API keys or tokens are stored in source control.
