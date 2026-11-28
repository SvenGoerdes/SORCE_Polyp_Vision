"""Generate Jupyter Notebook 02 (Google Gemini Vision & Health + Meta SAM 3 MPS)."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def build_notebook_02(out_path: Path = Path("notebooks/02_gemini_and_sam3_benchmark.ipynb")) -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# SORCE Polyp Vision — Experiment 02: Google Gemini Vision & Health + Meta SAM 3 (MPS)

This notebook benchmarks our **cloud-assist** and **high-capacity Apple Silicon (M5 Pro MPS)** models against SORCE's CPCe ground truth ([Data/CPCE Result Growth Rate.xlsx](../Data/CPCE%20Result%20Growth%20Rate.xlsx)):

1. **Google Gemini Multimodal Vision (`google-genai`)**
   - Compresses `4000×3000` (`~5.7 MB`) raw photos down to `1024px` (`~90–120 KB`) JPEGs before upload — measuring exact Indonesian mobile data cost per 1,000 corals (`250,000 IDR / 30 GB`).
   - Evaluates **Gemini `box_2d` + SAM 2.1 Tiny**, **Gemini native segmentation masks**, and **Gemini ruler tick fallback**.
   - Performs **multi-label coral condition & health assessment** matching Kara's taxonomy (`alive_healthy`, `dead`, `missing_or_dislodged`, `bleached`, `partially_bleached`, `diseased`, `damaged`, `partial_mortality`, `needs_manual_review`).
2. **Meta SAM 3 (`sam3.pt`) Promptable Concept Segmentation on M5 Pro MPS**
   - Zero-shot open-vocabulary text concept segmentation (`text=["coral fragment"]`) running locally on Apple Silicon MPS.

### Prerequisites
Copy `.env.example` to `.env` and fill in:
- `GEMINI_API_KEY=...` (from Big Berlin Hack Google AI Studio Tier 3 account)
- `HF_TOKEN=...` (Hugging Face token with granted access to `facebook/sam3`)
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """import os
import sys
from pathlib import Path

ROOT = Path("..").resolve() if Path.cwd().name == "notebooks" else Path(".").resolve()
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)
os.environ.setdefault("U2NET_HOME", str((ROOT / "models" / "rembg").resolve()))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from polyp_vision.dataset import build_manifest, load_image_bgr
from polyp_vision.ruler import calibrate_ruler_auto
from polyp_vision.segmenters import SAM2PromptedSegmenter
from polyp_vision.cloud_and_sam3 import GeminiCoralAnalyzer, SAM3CoralSegmenter, compress_for_field_upload
from polyp_vision.metrics import evaluate_predictions, evaluate_by_group
from polyp_vision.viz import plot_scatter_and_bland_altman, render_mask_overlay

GEMINI_KEY_SET = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
HF_TOKEN_SET = bool(os.environ.get("HF_TOKEN"))
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

print(f"PyTorch: {torch.__version__} | Device: {DEVICE}")
print(f"GEMINI_API_KEY configured: {GEMINI_KEY_SET}")
print(f"HF_TOKEN configured      : {HF_TOKEN_SET}")

manifest = build_manifest("Data")
clean = manifest[manifest["is_clean_gt"]].copy().reset_index(drop=True)
print(f"Clean ground-truth image pairs: {len(clean)} (flagged anomalies: {(~manifest['is_clean_gt']).sum()})")
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 1. Indonesian Mobile Data Cost Analysis (Compression Trade-off)

Kara noted SORCE pays roughly **250,000 IDR (~€14) per 30 GB** of mobile data in Lombok. Let's measure the exact upload payload of compressing all 60 raw coral photos to `1024px` JPEG (`q=82`)."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """raw_sizes = []
comp_sizes = []
for row in clean.itertuples():
    raw_sizes.append(Path(row.image_path).stat().st_size)
    bgr = load_image_bgr(row.image_path)
    jb, _ = compress_for_field_upload(bgr, max_side=1024, jpeg_quality=82)
    comp_sizes.append(len(jb))

raw_mb_1k = np.mean(raw_sizes) * 1000 / (1024 ** 2)
comp_mb_1k = np.mean(comp_sizes) * 1000 / (1024 ** 2)
idr_per_gb = 250_000 / 30.0
eur_per_gb = 14.0 / 30.0

print(f"Avg raw photo        : {np.mean(raw_sizes)/1e6:.2f} MB  -> 1,000 photos = {raw_mb_1k/1024:.2f} GB (~{raw_mb_1k/1024*idr_per_gb:,.0f} IDR / €{raw_mb_1k/1024*eur_per_gb:.2f})")
print(f"Avg 1024px JPEG (q82): {np.mean(comp_sizes)/1e3:.1f} KB -> 1,000 photos = {comp_mb_1k:.1f} MB (~{comp_mb_1k/1024*idr_per_gb:,.0f} IDR / €{comp_mb_1k/1024*eur_per_gb:.3f})")
print(f"Bandwidth reduction  : {np.mean(raw_sizes)/np.mean(comp_sizes):.1f}x smaller!")
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 2. Google Gemini Vision Benchmark (BBox + SAM 2.1 Tiny, Native Mask, Scale Fallback & Coral Health)

Choose `GEMINI_MODEL` below (e.g. `"gemini-2.5-flash"`, `"gemini-2.5-pro"`, or your hackathon Gemini 4 Neon model ID).
By default we run a representative 15-image stratified subset (5 per ruler type) first, or set `RUN_ALL_60 = True` to evaluate all 60 images."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
RUN_ALL_60 = False  # Set True to benchmark all 60 clean pairs

if not GEMINI_KEY_SET:
    print("⚠️ Set GEMINI_API_KEY in .env to run the live Gemini benchmark.")
else:
    analyzer = GeminiCoralAnalyzer(model=GEMINI_MODEL)
    sam2 = SAM2PromptedSegmenter(weights="models/sam2.1_t.pt", device=DEVICE, work_width=1024)

    subset = clean if RUN_ALL_60 else clean.groupby("expected_ruler_type", group_keys=False).head(5).reset_index(drop=True)
    gem_rows = []
    for row in subset.itertuples():
        bgr = load_image_bgr(row.image_path)
        cal = calibrate_ruler_auto(bgr)
        ga = analyzer.analyze(bgr, max_side=1024)

        # Hybrid: Gemini box_2d -> local SAM 2.1 Tiny mask
        sam_res = sam2.segment(bgr, exclude_mask=cal.ruler_mask, prompt_bbox=ga.coral_bbox)
        area_cv_ruler = sam_res.area_px / (cal.px_per_cm ** 2) if cal.px_per_cm else np.nan
        area_gem_ruler = sam_res.area_px / (ga.ruler_px_per_cm ** 2) if ga.ruler_px_per_cm else np.nan

        gem_rows.append({
            "date": row.date,
            "coral_id": row.coral_id,
            "expected_ruler_type": row.expected_ruler_type,
            "gt_area_cm2": row.gt_area_cm2,
            "cv_px_per_cm": cal.px_per_cm,
            "gemini_px_per_cm": ga.ruler_px_per_cm,
            "pred_gemini_box_sam2_cm2": area_cv_ruler,
            "pred_gemini_ruler_sam2_cm2": area_gem_ruler,
            "conditions": ", ".join(ga.conditions),
            "needs_review": ga.needs_manual_review,
            "confidence": ga.confidence,
            "payload_kb": round(ga.payload_bytes / 1024.0, 1),
            "latency_ms": round(ga.latency_ms, 0),
            "notes": ga.notes,
        })

    gem_df = pd.DataFrame(gem_rows)
    display(pd.DataFrame([
        evaluate_predictions(gem_df, "pred_gemini_box_sam2_cm2", label=f"Gemini({GEMINI_MODEL}) bbox + SAM2.1-t + CV ruler"),
        evaluate_predictions(gem_df, "pred_gemini_ruler_sam2_cm2", label=f"Gemini({GEMINI_MODEL}) bbox + SAM2.1-t + Gemini ruler"),
    ]))
    display(gem_df[["date", "coral_id", "gt_area_cm2", "pred_gemini_box_sam2_cm2", "conditions", "needs_review", "payload_kb", "notes"]])
    gem_df.to_csv("outputs/gemini_benchmark.csv", index=False)
    plot_scatter_and_bland_altman(gem_df, "pred_gemini_box_sam2_cm2", f"Gemini + SAM2.1-Tiny")
    plt.show()
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 3. Meta SAM 3 Benchmark on Apple Silicon MPS

SAM 3 (`facebook/sam3`, ~474M params, ~3.45 GB) supports **Promptable Concept Segmentation** directly from text prompts (`text=["coral fragment"]`). Once `HF_TOKEN` is configured in `.env` (and `sam3.pt` downloaded into `models/sam3.pt`), this cell evaluates SAM 3 across the 60 clean pairs."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """sam3_weights = Path("models/sam3.pt")
if not (sam3_weights.exists() or HF_TOKEN_SET):
    print("⚠️ Set HF_TOKEN in .env (with facebook/sam3 access) or place sam3.pt in models/sam3.pt to run SAM 3.")
else:
    if not sam3_weights.exists() and HF_TOKEN_SET:
        from huggingface_hub import hf_hub_download
        sam3_weights.parent.mkdir(exist_ok=True)
        hf_hub_download(repo_id="facebook/sam3", filename="sam3.pt", local_dir="models", token=os.environ["HF_TOKEN"])

    sam3 = SAM3CoralSegmenter(weights=str(sam3_weights), device=DEVICE)
    sam3_rows = []
    for row in clean.itertuples():
        bgr = load_image_bgr(row.image_path)
        cal = calibrate_ruler_auto(bgr)
        sr = sam3.segment(bgr, prompts=["coral fragment"], exclude_mask=cal.ruler_mask)
        pred_cm2 = sr.area_px / (cal.px_per_cm ** 2) if cal.px_per_cm else np.nan
        sam3_rows.append({
            "date": row.date,
            "coral_id": row.coral_id,
            "expected_ruler_type": row.expected_ruler_type,
            "gt_area_cm2": row.gt_area_cm2,
            "pred_sam3_cm2": pred_cm2,
            "inference_ms": sr.inference_ms,
        })

    sam3_df = pd.DataFrame(sam3_rows)
    display(pd.DataFrame([evaluate_predictions(sam3_df, "pred_sam3_cm2", label=f"SAM 3 ({DEVICE})")]))
    display(evaluate_by_group(sam3_df, "pred_sam3_cm2"))
    sam3_df.to_csv("outputs/sam3_benchmark.csv", index=False)
    plot_scatter_and_bland_altman(sam3_df, "pred_sam3_cm2", f"Meta SAM 3 ({DEVICE})")
    plt.show()
"""
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    build_notebook_02()
