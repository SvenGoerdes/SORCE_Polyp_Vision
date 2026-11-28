"""Generate Jupyter Notebook 02 (Meta SAM 3 MPS + Google Gemini 4 Carbon + Unified Leaderboard)."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def build_notebook_02(out_path: Path = Path("notebooks/02_gemini_and_sam3_benchmark.ipynb")) -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# SORCE Polyp Vision — Experiment 02: Meta SAM 3 (MPS), Google Gemini 4 Carbon & Unified Model Comparison

This notebook benchmarks our **Apple Silicon M5 Pro MPS** model (**Meta SAM 3**) and **Google Gemini 4 Carbon** multimodal pipeline across **all 64 photographs** (60 primary + the 4 November test files `B1, B2, C3, C6`), and builds a **unified side-by-side comparison across all 9 pipelines**:

1. **Indonesian Mobile Data Compression Check** (`5.75 MB` raw → `89 KB` JPEG, **64.5× reduction**, €0.039 per 1,000 corals)
2. **Meta SAM 3 (`sam3.pt`, 3.45 GB) on Apple Silicon M5 Pro MPS** — Promptable Concept Segmentation (`text=["coral fragment"]`) across all 64 images
3. **Google Gemini 4 Carbon (`gemini-4-carbon`)** across all 64 compressed `89 KB` field JPEGs:
   - **Gemini 4 Carbon BBox + SAM 2.1 Tiny + OpenCV Ruler**
   - **End-to-End Gemini 4 Carbon Ruler + SAM 2.1 Tiny** (zero classical ruler math!)
   - **Multi-label Coral Condition & Health Assessment** matching Kara's taxonomy (`alive_healthy`, `bleached`, `partially_bleached`, `diseased`, `damaged`, `partial_mortality`, `needs_manual_review`)
4. **Unified All-Model Leaderboard & Executive Comparison Charts** (Accuracy vs. Speed vs. Model Size, plus the 4 November test files comparison)
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path("..").resolve() if Path.cwd().name == "notebooks" else Path(".").resolve()
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)
os.environ.setdefault("U2NET_HOME", str((ROOT / "models" / "rembg").resolve()))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_polyp_vision")

from dotenv import load_dotenv
load_dotenv(ROOT / ".env", override=True)

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from polyp_vision.dataset import build_manifest, load_image_bgr
from polyp_vision.ruler import calibrate_ruler_auto
from polyp_vision.segmenters import (
    FastSAMCoralSegmenter,
    RembgSalientSegmenter,
    SAM2PromptedSegmenter,
)
from polyp_vision.cloud_and_sam3 import GeminiCoralAnalyzer, SAM3CoralSegmenter, compress_for_field_upload
from polyp_vision.metrics import evaluate_predictions, evaluate_by_group
from polyp_vision.viz import plot_scatter_and_bland_altman, plot_model_comparison_dashboard

GEMINI_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
SAM3_PATH = Path("models/sam3.pt")

print(f"PyTorch       : {torch.__version__} | Active Device: {DEVICE}")
print(f"SAM 3 weights : {'READY (' + str(round(SAM3_PATH.stat().st_size / 1e9, 2)) + ' GB)' if SAM3_PATH.exists() else 'Not downloaded'}")
print(f"Gemini API Key: {'CONFIGURED' if GEMINI_KEY else 'Not set in .env'}")

manifest = build_manifest("Data")
all_images = manifest[~manifest["is_missing_image"]].copy().reset_index(drop=True)
clean_60 = manifest[manifest["is_clean_gt"]].copy().reset_index(drop=True)
nov_4 = manifest[(manifest["date"] == "2025-11-01") & (manifest["coral_id"].isin(["B1", "B2", "C3", "C6"]))].copy().reset_index(drop=True)
print(f"Total available images: {len(all_images)} (60 primary + 4 Nov test files; 1 missing: Nov C2)")
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 1. Indonesian Mobile Data Cost Analysis (Compression Trade-off)

Measuring the exact payload reduction of compressing SORCE's `4000×3000` raw photos to `1024px` JPEGs (`q=82`) for optional Gemini cloud assist at Lombok's `250,000 IDR (~€14) / 30 GB` mobile data cost."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """raw_sizes, comp_sizes = [], []
for row in clean_60.itertuples():
    raw_sizes.append(Path(row.image_path).stat().st_size)
    bgr = load_image_bgr(row.image_path)
    jb, _ = compress_for_field_upload(bgr, max_side=1024, jpeg_quality=82)
    comp_sizes.append(len(jb))

raw_mb_1k = np.mean(raw_sizes) * 1000 / (1024 ** 2)
comp_mb_1k = np.mean(comp_sizes) * 1000 / (1024 ** 2)
idr_per_gb, eur_per_gb = 250_000 / 30.0, 14.0 / 30.0

print(f"Avg raw photo        : {np.mean(raw_sizes)/1e6:.2f} MB  -> 1,000 photos = {raw_mb_1k/1024:.2f} GB (~{raw_mb_1k/1024*idr_per_gb:,.0f} IDR / €{raw_mb_1k/1024*eur_per_gb:.2f})")
print(f"Avg 1024px JPEG (q82): {np.mean(comp_sizes)/1e3:.1f} KB -> 1,000 photos = {comp_mb_1k:.1f} MB (~{comp_mb_1k/1024*idr_per_gb:,.0f} IDR / €{comp_mb_1k/1024*eur_per_gb:.3f})")
print(f"Bandwidth reduction  : {np.mean(raw_sizes)/np.mean(comp_sizes):.1f}x smaller!")
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 2. Meta SAM 3 (`sam3.pt`, 3.45 GB) on Apple Silicon MPS — All 64 Images

Loads cached `outputs/sam3_benchmark_64.csv` if already executed (set `RECOMPUTE_SAM3 = True` to re-run from scratch)."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """RECOMPUTE_SAM3 = False
sam3_csv = Path("outputs/sam3_benchmark_64.csv")
sam3_df = None

if sam3_csv.exists() and not RECOMPUTE_SAM3:
    sam3_df = pd.read_csv(sam3_csv)
    print(f"Loaded cached Meta SAM 3 MPS results ({len(sam3_df)} images) from {sam3_csv}")
elif not SAM3_PATH.exists():
    print("⚠️ models/sam3.pt not found.")
else:
    sam3 = SAM3CoralSegmenter(weights=str(SAM3_PATH), device=DEVICE, conf=0.20)
    sam3_rows = []
    t0 = time.perf_counter()
    for idx, row in enumerate(all_images.itertuples(), 1):
        bgr = load_image_bgr(row.image_path)
        cal = calibrate_ruler_auto(bgr)
        sr = sam3.segment(bgr, prompts=["coral fragment", "coral"], exclude_mask=cal.ruler_mask)
        pred_cm2 = (sr.area_px / (cal.px_per_cm ** 2)) if (cal.px_per_cm and sr.area_px > 0) else np.nan
        sam3_rows.append({
            "date": row.date,
            "coral_id": row.coral_id,
            "status": row.status,
            "expected_ruler_type": row.expected_ruler_type,
            "px_per_cm": cal.px_per_cm,
            "gt_area_cm2": row.gt_area_cm2,
            "pred_sam3_mps": pred_cm2,
            "ms_sam3_mps": sr.inference_ms,
        })
        if idx % 16 == 0 or idx == len(all_images):
            print(f"  SAM 3 ({DEVICE}): {idx}/{len(all_images)} images ({time.perf_counter()-t0:.1f}s)")
    sam3_df = pd.DataFrame(sam3_rows)
    sam3_df.to_csv(sam3_csv, index=False)

if sam3_df is not None:
    sam3_60 = sam3_df[sam3_df["status"] == "clean_gt"]
    sam3_47 = sam3_60[sam3_60["date"] != "2025-09-01"]
    display(pd.DataFrame([
        evaluate_predictions(sam3_df, "pred_sam3_mps", label="SAM 3 (mps) — All 64 images"),
        evaluate_predictions(sam3_60, "pred_sam3_mps", label="SAM 3 (mps) — 60 primary"),
        evaluate_predictions(sam3_47, "pred_sam3_mps", label="SAM 3 (mps) — 47 clean-calibrated"),
    ]))
    display(evaluate_by_group(sam3_47, "pred_sam3_mps", group_col="expected_ruler_type"))
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 3. Google Gemini 4 Carbon (`gemini-4-carbon`) — All 64 Images (Vision + Ruler + Coral Health)

Runs **Google Gemini 4 Carbon** across all **64 compressed `89 KB` field JPEGs** in parallel, evaluating:
1. **Gemini 4 Carbon BBox → local `SAM 2.1 Tiny` (MPS) + OpenCV Ruler** (hybrid cloud-detect + local-mask)
2. **Gemini 4 Carbon BBox → local `SAM 2.1 Tiny` (MPS) + Gemini 4 Carbon Ruler** (100% AI, zero hand-coded ruler math!)
3. **Coral Health & Condition Assessment** (Kara's multi-label scientific condition taxonomy + automatic manual-review flagging)"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """RECOMPUTE_GEMINI = False
gem_csv = Path("outputs/gemini_benchmark_64.csv")
gem_df = None
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-4-carbon")

if gem_csv.exists() and not RECOMPUTE_GEMINI:
    gem_df = pd.read_csv(gem_csv)
    print(f"Loaded cached Gemini 4 Carbon results ({len(gem_df)} images) from {gem_csv}")
elif not GEMINI_KEY:
    print("⚠️ GEMINI_API_KEY is empty in .env — paste & save your key in .env to run the live Gemini benchmark.")
else:
    t_start = time.perf_counter()
    # Step 3A: Parallel Gemini API calls across all 64 compressed 89 KB images
    def _call_gemini(row_tuple):
        bgr = load_image_bgr(row_tuple.image_path)
        cal = calibrate_ruler_auto(bgr)
        analyzer = GeminiCoralAnalyzer(model=GEMINI_MODEL, api_key=GEMINI_KEY, thinking_level="LOW")
        try:
            ga = analyzer.analyze(bgr, max_side=1024)
            return row_tuple, bgr, cal, ga, None
        except Exception as exc:
            return row_tuple, bgr, cal, None, str(exc)

    api_results = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_call_gemini, r) for r in all_images.itertuples()]
        for done_i, fut in enumerate(as_completed(futs), 1):
            api_results.append(fut.result())
            if done_i % 16 == 0 or done_i == len(all_images):
                print(f"  Gemini ({GEMINI_MODEL}) API: {done_i}/{len(all_images)} images ({time.perf_counter()-t_start:.1f}s)")

    api_results.sort(key=lambda x: (x[0].date, x[0].coral_id))

    # Step 3B: Refine Gemini bounding boxes locally with SAM 2.1 Tiny on MPS/CPU
    sam2 = SAM2PromptedSegmenter(weights="models/sam2.1_t.pt", device=DEVICE, work_width=1024)
    gem_rows = []
    for row, bgr, cal, ga, err in api_results:
        if ga is None:
            gem_rows.append({
                "date": row.date, "coral_id": row.coral_id, "status": row.status,
                "expected_ruler_type": row.expected_ruler_type, "gt_area_cm2": row.gt_area_cm2,
                "cv_px_per_cm": cal.px_per_cm, "gemini_px_per_cm": np.nan,
                "pred_gemini_sam2_cm2": np.nan, "pred_gemini_e2e_cm2": np.nan,
                "ruler_type_match": False, "conditions": "api_error", "needs_review": True,
                "confidence": 0.0, "payload_kb": np.nan, "ms_gemini": np.nan, "notes": err or "error",
            })
            continue

        sam_res = sam2.segment(bgr, exclude_mask=cal.ruler_mask, prompt_bbox=ga.coral_bbox)
        area_cv_ruler = (sam_res.area_px / (cal.px_per_cm ** 2)) if (cal.px_per_cm and sam_res.area_px > 0) else np.nan
        area_gem_ruler = (sam_res.area_px / (ga.ruler_px_per_cm ** 2)) if (ga.ruler_px_per_cm and sam_res.area_px > 0) else np.nan
        gem_rows.append({
            "date": row.date,
            "coral_id": row.coral_id,
            "status": row.status,
            "expected_ruler_type": row.expected_ruler_type,
            "gemini_ruler_type": ga.ruler_type,
            "ruler_type_match": ga.ruler_type == row.expected_ruler_type,
            "gt_area_cm2": row.gt_area_cm2,
            "cv_px_per_cm": round(cal.px_per_cm, 1) if cal.px_per_cm else np.nan,
            "gemini_px_per_cm": round(ga.ruler_px_per_cm, 1) if ga.ruler_px_per_cm else np.nan,
            "ruler_err_pct": round(abs(ga.ruler_px_per_cm - cal.px_per_cm) / cal.px_per_cm * 100.0, 2) if (ga.ruler_px_per_cm and cal.px_per_cm) else np.nan,
            "pred_gemini_sam2_cm2": area_cv_ruler,
            "pred_gemini_e2e_cm2": area_gem_ruler,
            "conditions": ", ".join(ga.conditions),
            "needs_review": ga.needs_manual_review,
            "confidence": ga.confidence,
            "payload_kb": round(ga.payload_bytes / 1024.0, 1),
            "ms_gemini": round(ga.latency_ms, 1),
            "notes": ga.notes,
        })

    gem_df = pd.DataFrame(gem_rows)
    gem_df.to_csv(gem_csv, index=False)

if gem_df is not None:
    print(f"Gemini ruler-type accuracy: {gem_df['ruler_type_match'].sum()}/{len(gem_df)} ({gem_df['ruler_type_match'].mean()*100:.1f}%) | Median ruler px/cm diff vs CV: {gem_df['ruler_err_pct'].median():.2f}% | Avg payload: {gem_df['payload_kb'].mean():.1f} KB")
    gem_60 = gem_df[gem_df["status"] == "clean_gt"]
    gem_47 = gem_60[gem_60["date"] != "2025-09-01"]
    display(pd.DataFrame([
        evaluate_predictions(gem_47, "pred_gemini_e2e_cm2", label="Gemini 4 Carbon bbox + SAM2.1-t + Gemini ruler (47)"),
        evaluate_predictions(gem_47, "pred_gemini_sam2_cm2", label="Gemini 4 Carbon bbox + SAM2.1-t + CV ruler (47)"),
        evaluate_predictions(gem_df, "pred_gemini_e2e_cm2", label="Gemini 4 Carbon bbox + SAM2.1-t + Gemini ruler (All 64)"),
    ]))

    print("\\n=== CORAL HEALTH & CONDITION SUMMARY (ALL 64 PHOTOS) ===")
    display(gem_df["conditions"].value_counts().to_frame("count"))
    flagged = gem_df[(gem_df["needs_review"]) | (~gem_df["conditions"].str.contains("alive_healthy", na=False)) | (gem_df["conditions"].str.contains(","))]
    print(f"Corals flagged with non-trivial health observations or manual review ({len(flagged)}/{len(gem_df)}):")
    display(flagged[["date", "coral_id", "conditions", "needs_review", "confidence", "notes"]].head(15))

    plot_scatter_and_bland_altman(
        gem_47,
        pred_col="pred_gemini_e2e_cm2",
        model_label="Gemini 4 Carbon End-to-End (Gemini Ruler + BBox + SAM2.1-t)",
        save_path="outputs/fig_gemini_validation.png",
    )
    plt.show()
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 4. Unified Executive Comparison — All Models Side-by-Side (Offline CPU, Apple MPS & Google Gemini 4 Carbon)

Combining every benchmarked model into one leaderboard and executive 3-panel comparison chart, plus the dedicated evaluation on the **4 November 2025 test files (`B1`, `B2`, `C3`, `C6`)**."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """local_df = pd.read_csv("outputs/lightweight_benchmark_60.csv")
local_47 = local_df[local_df["date"] != "2025-09-01"].copy()

WEIGHTS_MAP = {
    "opencv_lab_baseline": (0.0, "Offline CPU"),
    "fastsam_s_cpu": (23.9, "Offline CPU"),
    "yoloe_11s_seg_cpu": (27.8, "Offline CPU"),
    "sam21_tiny_cpu": (78.1, "Offline CPU"),
    "rembg_isnet_general_use": (178.6, "Offline ONNX CPU"),
    "rembg_birefnet_general_lite": (224.0, "Offline ONNX CPU"),
}

rows = []
for mname, (w_mb, runtime) in WEIGHTS_MAP.items():
    m = evaluate_predictions(local_47, pred_col=f"pred_{mname}", label=mname.replace("rembg_", ""))
    m["runtime"] = runtime
    m["weights_mb"] = w_mb
    m["avg_ms"] = round(float(local_47[f"ms_{mname}"].mean()), 1)
    rows.append(m)

if sam3_df is not None:
    s47 = sam3_df[(sam3_df["status"] == "clean_gt") & (sam3_df["date"] != "2025-09-01")]
    m = evaluate_predictions(s47, pred_col="pred_sam3_mps", label="SAM 3 (mps)")
    m["runtime"] = "Local MPS"
    m["weights_mb"] = round(SAM3_PATH.stat().st_size / 1e6, 1)
    m["avg_ms"] = round(float(s47["ms_sam3_mps"].mean()), 1)
    rows.append(m)

if gem_df is not None:
    g47 = gem_df[(gem_df["status"] == "clean_gt") & (gem_df["date"] != "2025-09-01")]
    if len(g47) > 0:
        m1 = evaluate_predictions(g47, pred_col="pred_gemini_sam2_cm2", label="Gemini 4 Carbon + CV ruler")
        m1["runtime"] = "Cloud + Local"
        m1["weights_mb"] = 78.1
        m1["avg_ms"] = round(float(g47["ms_gemini"].mean()), 1)
        rows.append(m1)

        m2 = evaluate_predictions(g47, pred_col="pred_gemini_e2e_cm2", label="Gemini 4 Carbon (E2E ruler)")
        m2["runtime"] = "Cloud + Local"
        m2["weights_mb"] = 78.1
        m2["avg_ms"] = round(float(g47["ms_gemini"].mean()), 1)
        rows.append(m2)

unified_df = pd.DataFrame(rows).sort_values("median_ape_pct").reset_index(drop=True)
cols = ["model", "runtime", "weights_mb", "avg_ms", "n_valid", "mae_cm2", "mape_pct", "median_ape_pct", "within_10pct", "within_15pct", "r2", "pearson_r"]
print("=== UNIFIED MODEL LEADERBOARD (47 CLEAN-CALIBRATED IMAGES) ===")
display(unified_df[cols])
unified_df.to_csv("outputs/unified_model_leaderboard.csv", index=False)

fig = plot_model_comparison_dashboard(
    unified_df,
    title_suffix="47 Clean-Calibrated Coral Photos",
    save_path="outputs/fig_all_models_comparison.png",
)
plt.show()
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """### Dedicated Evaluation on the 4 November 2025 Test Files (`B1`, `B2`, `C3`, `C6`)"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """isnet = RembgSalientSegmenter("isnet-general-use", work_width=1024)
biref = RembgSalientSegmenter("birefnet-general-lite", work_width=1024)
fastsam = FastSAMCoralSegmenter(weights="models/FastSAM-s.pt", device="cpu", imgsz=640)
sam2 = SAM2PromptedSegmenter(weights="models/sam2.1_t.pt", device="cpu", work_width=1024, proposer=isnet)

nov_rows = []
for r in nov_4.itertuples():
    bgr = load_image_bgr(r.image_path)
    cal = calibrate_ruler_auto(bgr)
    sr_is = isnet.segment(bgr, exclude_mask=cal.ruler_mask)
    sr_bi = biref.segment(bgr, exclude_mask=cal.ruler_mask)
    sr_fs = fastsam.segment(bgr, exclude_mask=cal.ruler_mask)
    sr_s2 = sam2.segment(bgr, exclude_mask=cal.ruler_mask, prompt_bbox=sr_is.bbox, prompt_mask=sr_is.mask)

    rec = {
        "coral_id": r.coral_id,
        "excel_nov_cm2": round(r.gt_area_cm2, 2),
        "isnet_cm2": round(sr_is.area_px / cal.px_per_cm**2, 2),
        "birefnet_cm2": round(sr_bi.area_px / cal.px_per_cm**2, 2),
        "fastsam_cm2": round(sr_fs.area_px / cal.px_per_cm**2, 2),
        "sam21_tiny_cm2": round(sr_s2.area_px / cal.px_per_cm**2, 2),
    }
    if sam3_df is not None:
        m3 = sam3_df[(sam3_df["date"] == "2025-11-01") & (sam3_df["coral_id"] == r.coral_id)]
        if len(m3):
            rec["sam3_mps_cm2"] = round(float(m3.iloc[0]["pred_sam3_mps"]), 2)
    if gem_df is not None:
        mg = gem_df[(gem_df["date"] == "2025-11-01") & (gem_df["coral_id"] == r.coral_id)]
        if len(mg):
            rec["gemini_cv_cm2"] = round(float(mg.iloc[0]["pred_gemini_sam2_cm2"]), 2)
            rec["gemini_e2e_cm2"] = round(float(mg.iloc[0]["pred_gemini_e2e_cm2"]), 2)
    nov_rows.append(rec)

nov_comp = pd.DataFrame(nov_rows)
display(nov_comp)
nov_comp.to_csv("outputs/nov4_comparison.csv", index=False)

plot_cols = [c for c in nov_comp.columns if c != "coral_id"]
ax = nov_comp.set_index("coral_id")[plot_cols].plot(kind="bar", figsize=(12, 4.6), rot=0, width=0.80)
ax.set_ylabel("Projected Planar Area (cm²)")
ax.set_title("4 November 2025 Test Files — All Models vs. CPCe Excel Ground Truth")
ax.grid(axis="y", alpha=0.25)
ax.legend(fontsize=8.5, ncol=4)
plt.tight_layout()
plt.savefig("outputs/fig_nov4_comparison.png", bbox_inches="tight", dpi=120)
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
