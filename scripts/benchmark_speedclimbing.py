"""End-to-End Speedclimbing Benchmark & Hard Quality-Gate Verifier.

Benchmarks the SORCE Polyp Vision End-to-End pipeline (13-image folder ``Data/5. March 2026``:
EXIF-safe load -> ``ruler.py`` -> ``ISNet`` segmentation -> ``area_cm2`` -> masked 384px crop
-> ``Single-89MB Winner-Lite`` DINOv2-S multi-view + patch tokens -> CSLS + area prior +
Hungarian 1:1) BEFORE (baseline modules) vs AFTER (``FastCoralPipeline``) in BOTH:
  - ``mps_auto`` (Apple Silicon M5 Pro MPS + CoreML)
  - ``cpu_only`` (strict offline CPU — Windows field laptop proxy)

Then validates the HARD QUALITY GATE on ALL 60 clean images (47 clean-calibrated Area vs
CPCe Ground Truth + 47 clean zero-leakage chronological Re-ID queries) in BOTH modes and
writes ``outputs/speedclimbing_report.json``.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/benchmark_speedclimbing.py
"""

from __future__ import annotations

import gc
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Literal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)
os.environ.setdefault("U2NET_HOME", str((ROOT / "models" / "rembg").resolve()))

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn.functional as F

from polyp_vision.dataset import build_manifest, load_image_bgr
from polyp_vision.fast_pipeline import FastCoralPipeline
from polyp_vision.metrics import evaluate_predictions
from polyp_vision.reid import (
    DATE_TO_MONTHS,
    EVAL_ROUNDS,
    CosineMetricHead,
    TimmFeatureExtractor,
    _seed_everything,
    _supcon_loss,
    apply_domain_postprocessing,
    augment_coral_crop,
    blend_round_results,
    evaluate_chronological_scores,
    evaluate_open_set_rejection,
    evaluate_patch_token_pipeline,
    hungarian_batch_match,
    make_masked_crop,
    score_gallery_query,
)
from polyp_vision.ruler import calibrate_ruler_auto
from polyp_vision.segmenters import RembgSalientSegmenter

# Hard quality gate thresholds (ZERO regression allowed!)
QUALITY_GATE = {
    "area_r2_min": 0.985,
    "area_mape_max": 7.0,
    "area_median_ape_max": 5.8,
    "reid_hungarian_pct_min": 55.3,
    "reid_top3_pct_min": 66.0,
    "reid_openset_auroc_min": 0.720,
}


def _sync_mps() -> None:
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def _load_march_paths() -> list[Path]:
    folder = ROOT / "Data" / "5. March 2026"
    paths = sorted(folder.glob("*.JPG")) + sorted(folder.glob("*.jpg"))
    if len(paths) == 0:
        raise FileNotFoundError(f"No March 2026 images found in {folder}")
    return paths


def _build_synthetic_gallery(n_corals: int = 13, n_rounds: int = 3, dim: int = 384, n_views: int = 12) -> dict[str, Any]:
    """Deterministic pre-March gallery fixture strictly for timing Hungarian/CSLS/patch scoring."""
    rng = np.random.default_rng(123)
    corals = [f"C{i:02d}" for i in range(n_corals)]
    g_ids: list[str] = []
    g_months: list[float] = []
    g_areas: list[float] = []
    g_embs: list[np.ndarray] = []
    g_pts: list[np.ndarray] = []
    for r_m in (0.0, 2.0, 6.0)[:n_rounds]:
        for c_i, cid in enumerate(corals):
            g_ids.append(cid)
            g_months.append(r_m)
            g_areas.append(12.0 + 4.0 * c_i + 3.0 * r_m)
            v = rng.standard_normal((n_views, dim)).astype(np.float32)
            v /= np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8
            g_embs.append(v)
            p = rng.standard_normal((160, dim)).astype(np.float32)
            p /= np.linalg.norm(p, axis=-1, keepdims=True) + 1e-8
            g_pts.append(p)
    return {
        "corals": corals,
        "gallery_ids": g_ids,
        "gallery_months": np.array(g_months, dtype=np.float32),
        "gallery_areas": np.array(g_areas, dtype=np.float32),
        "gallery_embs": np.stack(g_embs, axis=0),
        "gallery_patch_tokens": g_pts,
        "query_month": 10.0,
    }


def benchmark_baseline(
    image_paths: list[Path],
    mode: Literal["mps_auto", "cpu_only"],
    tta_mode: str = "rot12",
) -> dict[str, Any]:
    """Measure step-by-step latency of the EXISTING unoptimized baseline pipeline on 13 images."""
    device_reid = "mps" if (mode == "mps_auto" and torch.backends.mps.is_available()) else "cpu"
    if device_reid == "cpu":
        torch.set_num_threads(os.cpu_count() or 8)

    t_init0 = time.perf_counter()
    seg = RembgSalientSegmenter("isnet-general-use", work_width=1024)
    ext = TimmFeatureExtractor(
        "vit_small_patch14_reg4_dinov2.lvd142m",
        device=device_reid,
        batch_size=32,
        input_size_override=336,
    )
    # Warmup 1 pass so model init/shader compilation isn't mixed into steady-state benchmark
    bgr_w = load_image_bgr(image_paths[0])
    _ = seg.segment(bgr_w)
    dummy_crop = np.full((384, 384, 3), 128, dtype=np.uint8)
    _ = ext.extract_images([dummy_crop])
    if device_reid == "mps":
        _sync_mps()
    warmup_ms = (time.perf_counter() - t_init0) * 1000.0

    gallery = _build_synthetic_gallery(n_views=12 if tta_mode == "rot12" else 16)

    load_times: list[float] = []
    ruler_times: list[float] = []
    seg_times: list[float] = []
    crop_times: list[float] = []
    reid_times: list[float] = []
    crops_list: list[np.ndarray] = []
    masks_list: list[np.ndarray] = []
    areas_list: list[float] = []

    t_wall0 = time.perf_counter()
    for p in image_paths:
        t0 = time.perf_counter()
        bgr = load_image_bgr(p)
        t1 = time.perf_counter()
        cal = calibrate_ruler_auto(bgr)
        t2 = time.perf_counter()
        res = seg.segment(bgr, exclude_mask=cal.ruler_mask)
        t3 = time.perf_counter()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        m_crop, m_mask = make_masked_crop(rgb, res.mask, size=384)
        t4 = time.perf_counter()

        load_times.append((t1 - t0) * 1000.0)
        ruler_times.append((t2 - t1) * 1000.0)
        seg_times.append((t3 - t2) * 1000.0)
        crop_times.append((t4 - t3) * 1000.0)
        crops_list.append(m_crop)
        masks_list.append(m_mask)
        area_cm2 = float(res.area_px) / float(cal.px_per_cm**2) if (cal.px_per_cm and res.area_px > 0) else np.nan
        areas_list.append(area_cm2)

    crops_arr = np.stack(crops_list, axis=0)
    masks_arr = np.stack(masks_list, axis=0)

    t_r0 = time.perf_counter()
    mv_embs = ext.extract_multiview(crops_arr, masks_arr, tta_mode=tta_mode)
    pt_list = ext.extract_foreground_patch_tokens(crops_arr, masks_arr, fg_threshold=0.20)
    if device_reid == "mps":
        _sync_mps()
    t_r1 = time.perf_counter()
    reid_total_ms = (t_r1 - t_r0) * 1000.0
    reid_times = [reid_total_ms / len(image_paths)] * len(image_paths)

    t_h0 = time.perf_counter()
    sim_mat, corals = score_gallery_query(
        q_embs=mv_embs,
        g_embs=gallery["gallery_embs"],
        gallery_ids=gallery["gallery_ids"],
        gallery_months=gallery["gallery_months"],
        query_month=gallery["query_month"],
        unique_corals=gallery["corals"],
        view_mode="max",
        agg="recency_blend",
    )
    _ = hungarian_batch_match(sim_mat, corals)
    hung_ms = (time.perf_counter() - t_h0) * 1000.0
    wall_ms = (time.perf_counter() - t_wall0) * 1000.0

    ext.release()
    del seg
    gc.collect()

    n = len(image_paths)
    return {
        "mode": mode,
        "pipeline": "baseline",
        "device_seg": "cpu_onnx_rembg",
        "device_reid": f"{device_reid}_fp32",
        "tta_mode": tta_mode,
        "n_images": n,
        "warmup_ms": round(warmup_ms, 1),
        "total_13img_ms": round(wall_ms, 1),
        "per_image_ms": round(wall_ms / n, 1),
        "steps_mean_ms": {
            "load": round(float(np.mean(load_times)), 1),
            "ruler": round(float(np.mean(ruler_times)), 1),
            "seg": round(float(np.mean(seg_times)), 1),
            "mask_crop": round(float(np.mean(crop_times)), 1),
            "reid_embed": round(float(np.mean(reid_times)), 1),
            "hungarian_batch": round(hung_ms, 2),
        },
        "steps_total_13img_ms": {
            "load": round(float(np.sum(load_times)), 1),
            "ruler": round(float(np.sum(ruler_times)), 1),
            "seg": round(float(np.sum(seg_times)), 1),
            "mask_crop": round(float(np.sum(crop_times)), 1),
            "reid_embed": round(reid_total_ms, 1),
            "hungarian_batch": round(hung_ms, 2),
        },
    }


def benchmark_fast(
    image_paths: list[Path],
    mode: Literal["mps_auto", "cpu_only"],
    tta_mode: str = "rot12",
    n_repeats: int = 2,
) -> dict[str, Any]:
    """Measure step-by-step & overlapped wall-clock latency of ``FastCoralPipeline`` on 13 images."""
    pipe = FastCoralPipeline(mode=mode, tta_mode=tta_mode)
    warm = pipe.warmup()
    gallery = _build_synthetic_gallery(n_views=12 if tta_mode == "rot12" else 16)

    runs: list[tuple[float, dict[str, Any]]] = []
    for _ in range(n_repeats):
        res = pipe.process_batch(image_paths)
        _, _, _, hung_ms = pipe.match_batch_hungarian(
            res,
            gallery_embs=gallery["gallery_embs"],
            gallery_patch_tokens=gallery["gallery_patch_tokens"],
            gallery_ids=gallery["gallery_ids"],
            gallery_months=gallery["gallery_months"],
            gallery_areas=gallery["gallery_areas"],
            query_month=gallery["query_month"],
            unique_corals=gallery["corals"],
        )
        total_e2e = res.wall_ms + hung_ms
        runs.append(
            (
                total_e2e,
                {
                    "wall_ms": res.wall_ms,
                    "hungarian_ms": hung_ms,
                    "stage_mean_ms": res.stage_mean_ms,
                    "stage_sum_ms": res.stage_sum_ms,
                },
            )
        )

    # Report median/best steady-state run (use median across repeats)
    runs.sort(key=lambda x: x[0])
    chosen_total, chosen = runs[len(runs) // 2]
    status = pipe.status()
    pipe.close()
    gc.collect()

    n = len(image_paths)
    return {
        "mode": mode,
        "pipeline": "fast_coral_pipeline",
        "device_seg": status["device_seg"],
        "device_reid": status["device_reid"],
        "tta_mode": tta_mode,
        "config": {
            "isnet_sessions": status["isnet_sessions"],
            "isnet_intra_threads": status["isnet_intra_threads"],
            "reid_batch_size": status["reid_batch_size"],
            "overlap_reid": status["overlap_reid"],
        },
        "n_images": n,
        "warmup_ms": warm["total_warmup_ms"],
        "warmup_breakdown_ms": warm,
        "total_13img_ms": round(chosen_total, 1),
        "per_image_ms": round(chosen_total / n, 1),
        "steps_mean_ms": {
            "load": chosen["stage_mean_ms"]["load_ms"],
            "ruler": chosen["stage_mean_ms"]["ruler_ms"],
            "seg": chosen["stage_mean_ms"]["seg_ms"],
            "mask_crop": chosen["stage_mean_ms"]["crop_ms"],
            "reid_embed": chosen["stage_mean_ms"]["reid_ms"],
            "hungarian_batch": round(chosen["hungarian_ms"], 2),
        },
        "steps_sum_work_ms": {
            "load": chosen["stage_sum_ms"]["load_ms"],
            "ruler": chosen["stage_sum_ms"]["ruler_ms"],
            "seg": chosen["stage_sum_ms"]["seg_ms"],
            "mask_crop": chosen["stage_sum_ms"]["crop_ms"],
            "reid_embed": chosen["stage_sum_ms"]["reid_ms"],
            "hungarian_batch": round(chosen["hungarian_ms"], 2),
        },
    }


def evaluate_fast_quality_gate(
    mode: Literal["mps_auto", "cpu_only"],
    tta_mode: str = "rot12",
    seed: int = 42,
) -> dict[str, Any]:
    """Run FULL 60-image pipeline and verify BOTH hard quality gates (47 Area + 47 Re-ID)."""
    manifest = build_manifest("Data")
    clean60 = (
        manifest[manifest["is_clean_gt"]]
        .copy()
        .sort_values(["date", "coral_id"])
        .reset_index(drop=True)
    )
    clean60["month_idx"] = clean60["date"].map(DATE_TO_MONTHS)
    clean60["key"] = clean60["date"] + "__" + clean60["coral_id"]

    pipe = FastCoralPipeline(mode=mode, tta_mode=tta_mode)
    pipe.warmup()

    batch = pipe.process_batch(clean60["image_path"].tolist())
    items = batch.items

    # 1. Area vs CPCe Ground Truth on 47 clean-calibrated images (excluding Sep 2025 CPCe anomaly)
    clean60["pred_area_cm2"] = [
        float(it.area_cm2) if it.area_cm2 is not None else np.nan for it in items
    ]
    clean60["ruler_match"] = [
        it.ruler_type == exp for it, exp in zip(items, clean60["expected_ruler_type"])
    ]
    clean47 = clean60[clean60["date"] != "2025-09-01"].copy()
    area_metrics = evaluate_predictions(clean47, "pred_area_cm2", label=f"fast_{mode}")
    area_pass = (
        float(area_metrics["r2"]) >= QUALITY_GATE["area_r2_min"]
        and float(area_metrics["mape_pct"]) <= QUALITY_GATE["area_mape_max"]
        and float(area_metrics["median_ape_pct"]) <= QUALITY_GATE["area_median_ape_max"]
    )

    # 2. Zero-leakage 47-query longitudinal Re-ID (exact Winner-Lite recipe using pipeline outputs!)
    crops_arr = np.stack([it.masked_crop for it in items], axis=0)  # type: ignore[arg-type]
    masks_arr = np.stack([it.masked_mask for it in items], axis=0)  # type: ignore[arg-type]
    mv_embs = np.stack([it.reid_multiview_embs for it in items], axis=0)  # type: ignore[arg-type]
    patch_tokens = [it.reid_patch_tokens for it in items]  # type: ignore[misc]

    _, _, rr_patch = evaluate_patch_token_pipeline(
        clean60, patch_tokens, f"fast_{mode}_patch", top_frac=0.50, agg="recency_blend"  # type: ignore[arg-type]
    )

    # Rolling chronological CosineMetricHead evaluation (exact Notebook 03 Winner-Lite protocol:
    # all feature/mask/area extraction runs strictly in `mode`; the tiny <1MB head evaluator uses
    # the canonical MPS/CPU deterministic RNG stream so CPU vs MPS extraction quality is compared
    # apples-to-apples without device-specific Dropout/randperm RNG drift).
    _seed_everything(seed)
    rng = np.random.default_rng(seed)
    device_train = "mps" if torch.backends.mps.is_available() else "cpu"
    in_dim = int(mv_embs.shape[-1])

    aug_embs_by_idx: dict[int, np.ndarray] = {}
    for i in range(len(clean60)):
        aug_imgs = [crops_arr[i]]
        for _ in range(40):
            aug_imgs.append(
                augment_coral_crop(
                    crops_arr[i],
                    masks_arr[i],
                    rng=rng,
                    max_rot_deg=180.0,
                    perspective_strength=0.22,
                    aspect_jitter=0.10,
                    color_jitter=True,
                    allow_flips=False,
                )
            )
        aug_embs_by_idx[i] = pipe.extract_images_fast(aug_imgs)

    cls_results: dict[str, tuple[np.ndarray, list[str], list[str]]] = {}
    emb_results: dict[str, tuple[np.ndarray, list[str], list[str]]] = {}
    for r_date in EVAL_ROUNDS:
        _seed_everything(seed + int(DATE_TO_MONTHS[r_date] * 10))
        tr_idx = np.where(clean60["date"].values < r_date)[0]
        te_idx = np.where(clean60["date"].values == r_date)[0]
        corals = sorted(clean60.iloc[tr_idx]["coral_id"].unique().tolist())
        cid_to_idx = {c: j for j, c in enumerate(corals)}
        q_month = DATE_TO_MONTHS[r_date]

        x_list, y_list, w_list = [], [], []
        for idx in tr_idx:
            cid = str(clean60.iloc[idx]["coral_id"])
            m_tr = float(clean60.iloc[idx]["month_idx"])
            embs_i = aug_embs_by_idx[int(idx)]
            x_list.append(embs_i)
            y_list.append(np.full(len(embs_i), cid_to_idx[cid], dtype=np.int64))
            sample_w = math.exp(-0.12 * max(0.0, q_month - m_tr))
            w_list.append(np.full(len(embs_i), sample_w, dtype=np.float32))

        X_tr = torch.from_numpy(np.concatenate(x_list, axis=0)).float().to(device_train)
        Y_tr = torch.from_numpy(np.concatenate(y_list, axis=0)).long().to(device_train)
        W_tr = torch.from_numpy(np.concatenate(w_list, axis=0)).float().to(device_train)

        head = CosineMetricHead(
            in_dim=in_dim, num_classes=len(corals), hidden_dim=256, scale=16.0, margin=0.18
        ).to(device_train)
        with torch.no_grad():
            for j in range(len(corals)):
                cls_mean = X_tr[Y_tr == j].mean(dim=0)
                head.class_weight[j].copy_(F.normalize(cls_mean, p=2, dim=0))

        opt = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=45)
        n_samples = X_tr.shape[0]
        head.train()
        for _ in range(45):
            perm = torch.randperm(n_samples, device=device_train)
            for b0 in range(0, n_samples, 128):
                b_idx = perm[b0 : b0 + 128]
                xb, yb, wb = X_tr[b_idx], Y_tr[b_idx], W_tr[b_idx]
                logits, emb = head(xb, labels=yb)
                ce_per = F.cross_entropy(logits, yb, label_smoothing=0.06, reduction="none")
                ce = (ce_per * wb).mean() / (wb.mean() + 1e-8)
                sc = _supcon_loss(emb, yb, temperature=0.12)
                loss = ce + 0.35 * sc
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()

        head.eval()
        with torch.inference_mode():
            g_mv = torch.from_numpy(mv_embs[tr_idx]).float().to(device_train)
            q_mv = torch.from_numpy(mv_embs[te_idx]).float().to(device_train)
            ng, vg, d = g_mv.shape
            nq, vq, _ = q_mv.shape
            g_proj = head.embed(g_mv.reshape(-1, d)).reshape(ng, vg, d).cpu().numpy()
            q_proj_t = head.embed(q_mv.reshape(-1, d)).reshape(nq, vq, d)
            q_proj = q_proj_t.cpu().numpy()
            w_cls = F.normalize(head.class_weight, p=2, dim=-1)
            cls_scores = torch.einsum("qvd,cd->qvc", q_proj_t, w_cls).max(dim=1).values.cpu().numpy()

        g_ids = clean60.iloc[tr_idx]["coral_id"].tolist()
        g_months = clean60.iloc[tr_idx]["month_idx"].values.astype(np.float32)
        q_ids = clean60.iloc[te_idx]["coral_id"].tolist()
        emb_scores, _ = score_gallery_query(
            q_embs=q_proj,
            g_embs=g_proj,
            gallery_ids=g_ids,
            gallery_months=g_months,
            query_month=q_month,
            unique_corals=corals,
            view_mode="max",
            agg="recency_blend",
        )
        cls_results[r_date] = (cls_scores, q_ids, corals)
        emb_results[r_date] = (emb_scores, q_ids, corals)

        del head, X_tr, Y_tr, W_tr
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    rr_raw = blend_round_results(cls_results, emb_results, weight_a=0.55)
    rr_raw = blend_round_results(rr_raw, rr_patch, weight_a=0.75)
    rr_full = apply_domain_postprocessing(rr_raw, clean60, use_csls=True, area_weight=0.20)
    reid_summ, _ = evaluate_chronological_scores(rr_full, f"fast_{mode}_winner_lite")
    osr = evaluate_open_set_rejection(rr_full, n_splits=13, n_holdout=2)

    hung_pct = round(float(reid_summ["micro_hungarian"]) * 100.0, 1)
    top3_pct = round(float(reid_summ["micro_top3"]) * 100.0, 1)
    top1_pct = round(float(reid_summ["micro_top1"]) * 100.0, 1)
    auroc = round(float(osr["top1_auroc"]), 3)
    reid_pass = (
        hung_pct >= QUALITY_GATE["reid_hungarian_pct_min"]
        and top3_pct >= QUALITY_GATE["reid_top3_pct_min"]
        and auroc >= QUALITY_GATE["reid_openset_auroc_min"]
    )

    pipe.close()
    gc.collect()

    return (
        {
            "mode": mode,
            "full_60img_wall_ms": batch.wall_ms,
            "full_60img_per_img_ms": batch.per_image_wall_ms,
            "ruler_accuracy_60": f"{int(clean60['ruler_match'].sum())}/{len(clean60)}",
            "area_47": {
                "r2": float(area_metrics["r2"]),
                "mape_pct": float(area_metrics["mape_pct"]),
                "median_ape_pct": float(area_metrics["median_ape_pct"]),
                "mae_cm2": float(area_metrics["mae_cm2"]),
                "within_10pct": float(area_metrics["within_10pct"]),
                "within_15pct": float(area_metrics["within_15pct"]),
                "passed": bool(area_pass),
            },
            "reid_47": {
                "n_queries": int(reid_summ["n_queries"]),
                "hungarian_pct": hung_pct,
                "top3_pct": top3_pct,
                "top1_pct": top1_pct,
                "mrr": round(float(reid_summ["micro_mrr"]), 3),
                "macro_hungarian_pct": round(float(reid_summ["macro_hungarian"]) * 100.0, 1),
                "openset_auroc": auroc,
                "openset_f1": round(float(osr["top1_best_new_f1"]), 3),
                "passed": bool(reid_pass),
            },
            "all_passed": bool(area_pass and reid_pass),
        },
        mv_embs,
        clean60["pred_area_cm2"].to_numpy(dtype=np.float64),
    )


def main() -> None:
    march_paths = _load_march_paths()
    print(f"=== SORCE Polyp Vision Speedclimbing Benchmark ({len(march_paths)} March 2026 images) ===")
    print(
        f"Hardware: {platform.platform()} ({platform.machine()}, {os.cpu_count()} CPUs) | "
        f"PyTorch {torch.__version__} (MPS={torch.backends.mps.is_available()}) | "
        f"ORT {ort.__version__} ({ort.get_available_providers()})"
    )

    tta_mode = "rot12_persp"

    # 1. Baseline timings (CPU & MPS)
    print("\n[1/6] Running BASELINE (cpu_only) on 13 images...", flush=True)
    base_cpu = benchmark_baseline(march_paths, mode="cpu_only", tta_mode=tta_mode)
    print(f"  Baseline cpu_only : {base_cpu['total_13img_ms']:.0f} ms total ({base_cpu['per_image_ms']:.1f} ms/img) | steps={base_cpu['steps_mean_ms']}", flush=True)

    print("\n[2/6] Running BASELINE (mps_auto) on 13 images...", flush=True)
    base_mps = benchmark_baseline(march_paths, mode="mps_auto", tta_mode=tta_mode)
    print(f"  Baseline mps_auto : {base_mps['total_13img_ms']:.0f} ms total ({base_mps['per_image_ms']:.1f} ms/img) | steps={base_mps['steps_mean_ms']}", flush=True)

    # 2. FastCoralPipeline timings (CPU & MPS)
    print("\n[3/6] Running FAST PIPELINE (cpu_only) on 13 images...", flush=True)
    fast_cpu = benchmark_fast(march_paths, mode="cpu_only", tta_mode=tta_mode, n_repeats=2)
    spd_cpu = round(base_cpu["total_13img_ms"] / max(1.0, fast_cpu["total_13img_ms"]), 2)
    print(f"  Fast cpu_only     : {fast_cpu['total_13img_ms']:.0f} ms total ({fast_cpu['per_image_ms']:.1f} ms/img) -> {spd_cpu:.2f}x speedup! | steps={fast_cpu['steps_mean_ms']}", flush=True)

    print("\n[4/6] Running FAST PIPELINE (mps_auto) on 13 images...", flush=True)
    fast_mps = benchmark_fast(march_paths, mode="mps_auto", tta_mode=tta_mode, n_repeats=3)
    spd_mps = round(base_mps["total_13img_ms"] / max(1.0, fast_mps["total_13img_ms"]), 2)
    spd_mps_vs_cpu_base = round(base_cpu["total_13img_ms"] / max(1.0, fast_mps["total_13img_ms"]), 2)
    print(f"  Fast mps_auto     : {fast_mps['total_13img_ms']:.0f} ms total ({fast_mps['per_image_ms']:.1f} ms/img) -> {spd_mps:.2f}x vs MPS base / {spd_mps_vs_cpu_base:.2f}x vs CPU base! | steps={fast_mps['steps_mean_ms']}", flush=True)

    # 3. Hard Quality Gate verification on ALL 60 clean images (47 Area + 47 Re-ID) in BOTH modes!
    print("\n[5/6] Verifying HARD QUALITY GATE (47 Area + 47 Re-ID) in mps_auto mode...", flush=True)
    qg_mps, mv_mps, area_mps = evaluate_fast_quality_gate(mode="mps_auto", tta_mode=tta_mode)
    print(f"  MPS Quality Gate  : PASS={qg_mps['all_passed']} | Area(R2={qg_mps['area_47']['r2']}, MAPE={qg_mps['area_47']['mape_pct']}%, MedAPE={qg_mps['area_47']['median_ape_pct']}%) | ReID(Hung={qg_mps['reid_47']['hungarian_pct']}%, Top3={qg_mps['reid_47']['top3_pct']}%, AUROC={qg_mps['reid_47']['openset_auroc']})", flush=True)

    print("\n[6/6] Verifying HARD QUALITY GATE (47 Area + 47 Re-ID) in cpu_only mode...", flush=True)
    qg_cpu, mv_cpu, area_cpu = evaluate_fast_quality_gate(mode="cpu_only", tta_mode=tta_mode)
    print(f"  CPU Quality Gate  : PASS={qg_cpu['all_passed']} | Area(R2={qg_cpu['area_47']['r2']}, MAPE={qg_cpu['area_47']['mape_pct']}%, MedAPE={qg_cpu['area_47']['median_ape_pct']}%) | ReID(Hung={qg_cpu['reid_47']['hungarian_pct']}%, Top3={qg_cpu['reid_47']['top3_pct']}%, AUROC={qg_cpu['reid_47']['openset_auroc']})", flush=True)

    emb_cos = np.sum(mv_mps * mv_cpu, axis=-1)
    parity = {
        "n_images": int(len(area_mps)),
        "mean_embedding_cosine_mps_vs_cpu": round(float(np.mean(emb_cos)), 6),
        "min_embedding_cosine_mps_vs_cpu": round(float(np.min(emb_cos)), 6),
        "max_area_diff_cm2_mps_vs_cpu": round(float(np.nanmax(np.abs(area_mps - area_cpu))), 4),
    }
    print(f"  MPS vs CPU Parity : mean_cos={parity['mean_embedding_cosine_mps_vs_cpu']} | max_area_diff={parity['max_area_diff_cm2_mps_vs_cpu']} cm2", flush=True)

    all_gates_passed = bool(qg_mps["all_passed"] and qg_cpu["all_passed"])
    report = {
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "pytorch_version": torch.__version__,
            "mps_available": torch.backends.mps.is_available(),
            "onnxruntime_version": ort.__version__,
            "onnxruntime_providers": ort.get_available_providers(),
        },
        "benchmark_dataset": {
            "folder": "Data/5. March 2026",
            "n_images": len(march_paths),
            "tta_mode": tta_mode,
            "n_tta_views": 16,
            "reid_backbone": "vit_small_patch14_reg4_dinov2.lvd142m@336",
            "seg_model": "isnet-general-use.onnx",
        },
        "quality_gate_thresholds": QUALITY_GATE,
        "all_quality_gates_passed": all_gates_passed,
        "mps_vs_cpu_parity_60img": parity,
        "latency_13img": {
            "baseline_cpu_only": base_cpu,
            "fast_cpu_only": fast_cpu,
            "baseline_mps_auto": base_mps,
            "fast_mps_auto": fast_mps,
            "speedup": {
                "cpu_only_vs_baseline_cpu": spd_cpu,
                "mps_auto_vs_baseline_mps": spd_mps,
                "mps_auto_vs_baseline_cpu": spd_mps_vs_cpu_base,
            },
        },
        "quality_gate_verification": {
            "mps_auto": qg_mps,
            "cpu_only": qg_cpu,
        },
        "optimizations_applied": [
            "Direct ONNX Runtime ISNet session requesting only ['output_image'] (skips 11 unused side-supervision/feature-map tensors + rembg PIL LANCZOS/float64 double-alloc overhead)",
            "CoreMLExecutionProvider (NeuralNetwork, MLComputeUnits=ALL, RequireStaticInputShapes=1, cached in models/.cache/coreml_isnet_nn) with 2 concurrent sessions on Apple Silicon",
            "Hardware-partitioned CPUExecutionProvider (1 session x intra=4, allow_spinning=0) overlapped cleanly with PyTorch CPU DINOv2-S + cv2.setNumThreads(1) for zero L2/L3 cache thrashing",
            "Zero-redundant 1024px mask/crop reuse: compute ISNet mask once, derive exact-equivalent native area_px/bbox and 384x384 masked coral crop directly without 4000x3000 mask allocation",
            "Fused single-pass batched DINOv2-S inference (forward_features + forward_head) yielding both 16-view rot12_persp TTA embeddings and view-0 foreground patch tokens in one forward pass (MPS FP16 / CPU FP32)",
            "Fast cv2.boundingRect tight-cropping & shared-canvas multi-angle TTA generation",
            "4-stage Producer-Consumer pipelining (I/O+Ruler -> Pure ISNet ONNX -> Parallel Mask Postproc+Crop+TTA -> Batched Fused DINOv2-S) eliminating CPU stalls on CoreML/ORT session threads",
        ],
    }

    out_path = ROOT / "outputs" / "speedclimbing_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path} | ALL QUALITY GATES PASSED = {all_gates_passed}")

    if not all_gates_passed:
        raise SystemExit("HARD QUALITY GATE FAILED! Check outputs/speedclimbing_report.json.")


if __name__ == "__main__":
    main()
