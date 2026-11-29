# SORCE Polyp Vision 🪸

Automated coral fragment projected planar area ($\text{cm}^2$) measurement, offline individual coral re-identification (Re-ID), longitudinal growth analytics, and health monitoring for [SORCE](https://sorce.org/expeditions/) coral restoration nurseries in Lombok, Indonesia.

Built for **Big Berlin Hack 2026** — engineered **100% offline-first** for standard Windows/macOS field laptops and **Docker**, with optional ultra-low-bandwidth (`86.8 KB/photo`, ~€0.039 per 1,000 corals on Indonesian mobile data) **Google Gemini 4 Carbon** cloud assist.

---

## Full-Stack Offline Workbench & 4 Sponsor Tracks (Zero Sludge)

| Layer | Technology | Role in SORCE Polyp Vision |
| :--- | :--- | :--- |
| **Web & Desktop UI** | React 19 + TypeScript + Vite + Tailwind v4 + **Tauri v2** + **Docker** | 5-view SORCE Deep Ocean Navy workbench (`Import`, `Match Review`, `Review`, `Analytics`, `Export`) refined across 15 headless Playwright 4-model UI Hillclimbing iterations (`8.05 → 8.77 / 10` ensemble; `9.05` scientific trust, `9.03` pitch impact, 0 console errors). |
| **Fast Local CV & Re-ID** | `FastCoralPipeline` (CoreML / ONNX Runtime `ISNet` + `DINOv2-S@336` + NOAA Hard-Negatives + `CosineMetricHead`) | **13 × 12 MP dive photos in `1.53 s`** (`117.9 ms/img` on MacBook Pro M5 Pro; `667 ms/img` strict CPU) with zero quality regression (`R² = 0.9869`, `MAPE = 6.94%`, `60/60` ruler). |
| **ClickHouse (`chDB`)** | Embedded in-process ClickHouse SQL over atomic local Parquet (+ SQLite fallback) | Sub-millisecond longitudinal growth slopes, survival matrices, replant cycle splits, and automatic Sep-2025 calibration dip / shrinkage anomaly detection — 100% offline. |
| **Distil Labs (*Going Offline*)** | Fine-tuned **`sorce-coral-triage`** (`Qwen3-4B-Instruct-2507`, `Q4_K_M` GGUF, `2.38 GB` in Ollama) | Measurement-driven offline coral triage & dive-team briefings (works with zero free-text notes): **`90.0%` primary** (`+30.0%` vs base, matching teacher) & **`92.9%` triage accuracy** (`+35.8%`, beating teacher) in `~0.8–4.0 s` locally. |
| **Google DeepMind** | Opt-in **`Gemini 4 Carbon`** (`google-genai`, `1024px` JPEG `q=82`, `86.8 KB/img`) | Best overall segmentation/ruler fallback (`R² = 0.9921`, `4.11%` median APE) + zero-shot multi-label health diagnostics via **Rerun with Gemini**, OFF by default for zero-internet dives. |
| **Gradium** | Opt-in real-time voice (`POST /speech/asr` + `/speech/tts`, relayed by the local backend so the key never reaches the browser) | When online, divers **dictate field notes** (mic button next to the triage notes, transcript feeds the local Distil Labs triage) and **listen to the dive-team briefing** (Listen button). Offline, both buttons simply report "needs internet". |
| **Aikido Security** | Loopback-only FastAPI sidecar (`127.0.0.1`), optional per-launch `POLYP_API_TOKEN`, canonical path-traversal guards, zero committed secrets/data/binaries | Clean local-first security posture ready for field deployment. |

---

## Running on a New Machine (Quickstart)

> **Why aren't `models/` or `Data/` in Git?**
> Large binary weights (`*.onnx`, `*.pt`, `*.gguf`) and SORCE's unpublished academic reef imagery (`Data/`) are intentionally excluded from GitHub. Everything needed to run the full application downloads cleanly in one command below — and you can test with **any coral/object photos containing a ruler or scale bar**.

### Prerequisites
- **Python 3.12** + [`uv`](https://docs.astral.sh/uv/) (for local dev / Tauri)
- **Node.js 20+** & `npm` (for local dev / Tauri)
- **Optional:** [Ollama](https://ollama.com/) (for local LLM triage & dive briefings; without Ollama, the built-in offline scientific rules engine runs automatically)
- **Optional:** [Docker Desktop](https://www.docker.com/products/docker-desktop/) (for zero-dependency containerized launch)

### Option A — Local Full-Stack App (Fastest)

```bash
# 1. Clone the repository
git clone https://github.com/SvenGoerdes/SORCE_Polyp_Vision.git
cd SORCE_Polyp_Vision

# 2. Install Python 3.12 backend & React frontend dependencies
uv sync --python 3.12
npm --prefix frontend install

# 3. Pre-download the 3 core offline CV/Re-ID weights (~345 MB total into ./models)
#    After this step, the entire workbench runs 100% offline.
.venv/bin/python scripts/download_models.py

# 4. Launch FastAPI + Vite on automatic free local ports
.venv/bin/python scripts/dev_stack.py
```

Open the printed `Frontend (Vite)` URL (e.g. `http://127.0.0.1:<port>`):
- **Without private `Data/`:** In the **Import** tab, click **Create New Nursery**, drag & drop your own coral/ruler photos (or pick a local folder), and run the full 5-view workflow (`Import → Match Review → Review → Analytics → Export`).
- **With SORCE `Data/` (internal team):** Click **Load SORCE Demo Data** in the Import tab (or run `.venv/bin/python scripts/seed_sorce_demo.py`) to load the May–Nov 2025 baseline and leave `Data/5. March 2026` ready for live import.

### Option B — Cross-Platform Docker / Docker Compose

```bash
# Optional: pre-cache the ~345 MB offline weights into ./models before going offline
docker compose build
docker compose run --rm polyp-vision python scripts/download_models.py

# Start the full offline workbench (FastAPI + built React SPA)
docker compose up
```

Open **`http://127.0.0.1:8000`** (override port via `POLYP_PORT=8080 docker compose up`). Persistent SQLite state, masks, crops, and cached weights live in `./.polyp_vision_data` and `./models`.

### Option C — Native Desktop App (Tauri v2, Windows / macOS)

```bash
# Requires Rust toolchain (rustup) + Python/Node setup from Option A
.venv/bin/python scripts/build_sidecar.py
npm --prefix frontend run tauri build
```

---

## Model Weights & Optional AI Setup

All models are downloaded cleanly from public sources or configured optionally — no manual file hunting required:

| Model | Size | Purpose | Required? | How to Get It |
| :--- | :---: | :--- | :---: | :--- |
| **`ISNet-general-use` (ONNX)** | ~179 MB | Default offline coral segmentation | **Yes** (auto-cached) | `scripts/download_models.py` (or auto-downloads on first batch) |
| **`SAM 2.1 Tiny` (`sam2.1_t.pt`)** | ~78 MB | 1-click interactive mask refinement (`+1`/`-1`) | **Yes** (for SAM clicks) | `scripts/download_models.py` (or auto-downloads on first click) |
| **`DINOv2-Small` (`timm` / HF)** | ~88 MB | Offline longitudinal coral Re-ID | **Yes** (for Re-ID) | `scripts/download_models.py` (public Apache-2.0 on Hugging Face) |
| **Distil Labs `Qwen3-4B` (`sorce-coral-triage`)** | 2.38 GB | Offline coral triage & dive-team briefing | **Optional** *(auto-fallback)* | See Ollama setup below (without Ollama, built-in offline scientific fallback runs automatically) |
| **Google `Gemini 4 Carbon`** | Cloud (`87 KB/img`) | Opt-in **Rerun with Gemini** health & ruler fallback | **Optional** | Copy `.env.example` → `.env` and set `GEMINI_API_KEY=...` |
| **Gradium voice (STT + TTS)** | Cloud | Opt-in dictated field notes & read-aloud dive briefing | **Optional** | Set `GRADIUM_API_KEY=...` in `.env` |
| **Benchmark-only models** (`BiRefNet`, `FastSAM`, `YOLOE`) | ~276 MB | Reproducing research notebooks (`01`, `02`) | **Optional** | `.venv/bin/python scripts/download_models.py --all` |

### Setting Up the Optional Local Offline SLM (Ollama + Distil Labs)

The app works **100% offline even without Ollama** (falling back to our deterministic scientific triage & briefing engine). To enable local neural triage and briefings:

1. **Quickest local LLM (1 command, public `Qwen3-4B`):**
   ```bash
   ollama pull qwen3:4b
   ```
   `src/polyp_vision/api/slm.py` automatically detects `qwen3:4b` on `http://127.0.0.1:11434/v1` whenever `sorce-coral-triage` is not registered.
2. **Exact Distil Labs fine-tuned model (`sorce-coral-triage`, `+30%` accuracy):**
   Place `sorce-coral-triage-Q4_K_M.gguf` into `models/distil_labs/` (reproducible from our committed Distil Labs dataset, scripts, and config in [`distil_labs/README.md`](distil_labs/README.md)), then register it in Ollama:
   ```bash
   ollama create sorce-coral-triage -f distil_labs/Modelfile
   ```

### Optional Environment Variables (`.env`)

Copy `.env.example` to `.env` (never commit `.env`):
```bash
cp .env.example .env
```
- `GEMINI_API_KEY` — enables the optional **Rerun with Gemini** button in the Review Workbench (`~87 KB/photo`).
- `GRADIUM_API_KEY` — enables optional online voice: dictate field notes in Review and hear the dive briefing in Analytics (English, voice "Marlowe"; text capped at 1,400 characters per request for the free tier).
- `POLYP_SLM_URL` / `POLYP_SLM_MODEL` — defaults to `http://127.0.0.1:11434/v1` and `sorce-coral-triage` (auto-falls back to `qwen3:4b` → offline rules).
- `POLYP_DATA_DIR` / `POLYP_MODELS_DIR` — defaults to `.polyp_vision_data` and `models`.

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

### 3. End-to-End Speedclimbing (`FastCoralPipeline` — Zero Quality Regression)

Fused 4-stage pipeline (`src/polyp_vision/fast_pipeline.py`) benchmarked on **13 × 12 MP March 2026 dive photos** (`ruler` + `ISNet` + `area` + 16-view `DINOv2-S@336` Re-ID + Hungarian 1:1; full report in [`outputs/speedclimbing_report.json`](outputs/speedclimbing_report.json)):

| Runtime Mode | Baseline 13-Photo Batch | `FastCoralPipeline` 13-Photo Batch | Per-Image Latency | Speedup | Hard Quality Gate (`R²≥0.985`, `Hung≥55.3%`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MacBook Pro M5 Pro (`mps_auto`)** | `10,452 ms` (`804 ms/img`) | **`1,533 ms`** | **`117.9 ms/img`** *(98.9 ms/img steady state)* | **`6.82×` vs MPS / `9.45×` vs CPU** | **PASS** (`R² 0.9869`, `60/60` ruler, `55.3%` Hung) |
| **Strict CPU (`cpu_only`, field laptop proxy)** | `14,492 ms` (`1,115 ms/img`) | **`8,674 ms`** | **`667.2 ms/img`** | **`1.67×` vs CPU** | **PASS** (`R² 0.9869`, `60/60` ruler, `55.3%` Hung) |

### 4. Offline Individual Coral Re-ID & Public Dataset Research (47 Clean Longitudinal Queries)

Evaluated across 60 zero-leakage experiments spanning 14 pretrained vision/marine/wildlife backbones ([`research/public_coral_datasets_report.md`](research/public_coral_datasets_report.md)):

| Engine | Disk Footprint | License | Hungarian 1:1 | Top-3 | Open-Set AUROC | Notes |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **`Winner-Lite@336` + NOAA 240-Coral Hard-Negs** *(Default)* | **89.4 MB** | Apache-2.0 + US Public Domain | **57.4%** (`+2.1%`) | 63.8% | **0.731** | Zero extra inference latency (`+0.0 ms`); integrated in `reid_service.py` |
| **`Winner-Lite Multi-Scale` (`336px NOAA-HN + 448px`)** *(Opt-In)* | **90.2 MB** | Apache-2.0 + US Public Domain | **61.7%** (`+6.4%`) | 63.8% | **0.748 (#1)** | Ties `Dual-202MB Champion` at half the footprint & `#1` Mar-26 (`61.5%`) |
| `Dual-202MB Champion` (`DINOv2-S + MegaDesc-T`) | 202.0 MB | Apache-2.0 + CC-BY-NC-4.0 | 61.7% | 66.0% | 0.726 | Legacy reference |

### 5. Distil Labs Offline SLM (`sorce-coral-triage`, `Qwen3-4B-Instruct-2507` Q4_K_M)

Distilled via Distil Labs (`zai.glm-5.3-low-thinking` teacher, 1,151 spotless rows, `82.3%` empty `field_note`) and deployed locally in Ollama ([`distil_labs/README.md`](distil_labs/README.md)):

| Model (20 Unseen Held-Out Rows) | Schema Valid | Overall Primary Acc | `coral_triage` Decision Acc | Sep-2025 Dip (`recalibrate_ruler`) | Kara 9-Tag Jaccard | Local Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen3-4B` (Untuned) | `90.0%` | `60.0%` (12/20) | `57.1%` (8/14) | `1/3` *(FAIL)* | `0.679` | `1,168 ms` |
| **Fine-Tuned `sorce-coral-triage`** | **`100.0%`** | **`90.0%` (18/20)** *(+30%)* | **`92.9%` (13/14)** *(beats teacher!)* | **`3/3` (`100%`)** | **`0.893`** | **`~0.8–1.2 s`** |

### 6. Low-Bandwidth Cloud Assist (Indonesian Mobile Data Economics)

Compressing `4000×3000` (`5.75 MB`) field JPEGs to `1024px` (`q=82`) reduces upload volume by **64.5×** to **`86.8–89.1 KB/photo`** (`85 MB` per 1,000 corals — ~`692 IDR` / **€0.039** at SORCE's `250,000 IDR / 30 GB` Lombok mobile data rate).

---

## Repository Structure

```text
├── src/polyp_vision/
│   ├── dataset.py / ruler.py / segmenters.py   # EXIF-safe loader, 3-type ruler, ISNet/BiRefNet/SAM 2.1
│   ├── fast_pipeline.py                        # 4-stage CoreML/ORT + DINOv2-S FastCoralPipeline (9.45× speedup)
│   ├── reid.py / cloud_and_sam3.py             # Offline Coral Re-ID & opt-in Gemini 4 Carbon / SAM 3
│   └── api/                                    # FastAPI sidecar (SQLite WAL, chDB, Ollama SLM, Re-ID, Excel Export)
├── frontend/
│   ├── src/                                    # React 19 + TS + Vite + Tailwind v4 5-view workbench
│   └── src-tauri/                              # Tauri v2 Windows/macOS desktop wrapper & sidecar manager
├── distil_labs/                                # Distil Labs distillation configs, scripts, Modelfile & eval reports
├── research/                                   # 60-run zero-leakage public coral datasets Re-ID benchmark
├── tests/api/                                  # Automated FastAPI/Re-ID/chDB/Export regression test suite
├── Dockerfile & docker-compose.yml             # Cross-platform offline-first Docker deployment
├── scripts/
│   ├── dev_stack.py                            # Single-command ephemeral-port FastAPI + Vite dev launcher
│   ├── download_models.py                      # One-time offline weight pre-fetcher (core ~345 MB or --all)
│   ├── seed_sorce_demo.py                      # Seed May–Nov 2025 SORCE baseline (when Data/ is present)
│   ├── build_sidecar.py                        # PyInstaller --onedir Windows/macOS sidecar packager
│   └── benchmark_speedclimbing.py              # Reproducible MPS & CPU speedclimbing harness
├── notebooks/                                  # Executed validation & Re-ID experiment notebooks (01, 02, 03)
└── outputs/                                    # Committed benchmark CSVs, speedclimbing_report.json & figures
```

---

## Verification Commands

```bash
.venv/bin/python -m pytest tests/ -v
npm --prefix frontend run build
cargo check --manifest-path frontend/src-tauri/Cargo.toml
docker compose config -q
```

## Privacy & Security

- Raw unpublished SORCE academic photos (`Data/`), credentials (`.env`), runtime app state (`.polyp_vision_data/`), and large model weight binaries (`models/`, `*.pt`, `*.onnx`, `*.gguf`, `*.ts`) are strictly excluded via `.gitignore`.
- Zero API keys or tokens are stored in source control; FastAPI binds strictly to loopback (`127.0.0.1`) with optional `POLYP_API_TOKEN` auth and path-traversal guards.
