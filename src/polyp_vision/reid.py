"""Offline individual coral re-identification (Re-ID) & custom classification module.

Designed for SORCE Polyp Vision's offline-first nursery workflow:
- Zero-leakage longitudinal evaluation (chronological forward matching across monitoring rounds)
- ISNet background removal, tight square normalization, and PCA major-axis alignment
- Underwater coral augmentations (rotations, perspective camera-tilt warps, growth scale, color jitter)
- Local offline feature extractors (classical CV, DINOv2, MegaDescriptor, ConvNeXt) + multi-angle TTA
- Custom trained coral-ID models (Cosine/ArcFace Metric Head + end-to-end fine-tuned backbone)
- Domain post-processing: recency-weighted gallery, biological area-growth prior, Hungarian 1-to-1 matching
- Open-set / new-coral rejection evaluation (AUROC, F1, TPR@10%FPR) and CPU / ONNX latency benchmarking
"""

from __future__ import annotations

import gc
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import linear_sum_assignment

from polyp_vision.dataset import build_manifest, load_image_bgr
from polyp_vision.ruler import calibrate_ruler_auto
from polyp_vision.segmenters import RembgSalientSegmenter

DEFAULT_CACHE_PATH = Path.home() / ".cache" / "sorce_polyp_vision" / "reid_isnet_crops_v1.npz"

ALL_DATES: list[str] = [
    "2025-05-01",
    "2025-07-01",
    "2025-09-01",
    "2025-11-01",
    "2026-03-01",
]
EVAL_ROUNDS: list[str] = [
    "2025-07-01",
    "2025-09-01",
    "2025-11-01",
    "2026-03-01",
]
DATE_TO_MONTHS: dict[str, float] = {
    "2025-05-01": 0.0,
    "2025-07-01": 2.0,
    "2025-09-01": 4.0,
    "2025-11-01": 6.0,
    "2026-03-01": 10.0,
}
DATE_SHORT_LABEL: dict[str, str] = {
    "2025-05-01": "May 25",
    "2025-07-01": "Jul 25",
    "2025-09-01": "Sep 25",
    "2025-11-01": "Nov 25",
    "2026-03-01": "Mar 26",
}


# ---------------------------------------------------------------------------
# 1. Crop Normalization, PCA Alignment & ISNet Mask Caching
# ---------------------------------------------------------------------------


def make_square_raw_crop(rgb: np.ndarray, size: int = 384, bg_value: int = 128) -> np.ndarray:
    """Letterbox a raw underwater RGB image into a clean square canvas without clipping."""
    h, w = rgb.shape[:2]
    scale = size / float(max(h, w))
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), bg_value, dtype=np.uint8)
    y0 = (size - nh) // 2
    x0 = (size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def _tight_square_crop_from_masked(
    rgb: np.ndarray,
    mask_u8: np.ndarray,
    size: int = 384,
    pad_frac: float = 0.10,
    bg_value: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite masked coral onto neutral gray and fit tightly into a padded square crop."""
    ys, xs = np.where(mask_u8 > 127)
    if len(xs) == 0:
        return make_square_raw_crop(rgb, size=size, bg_value=bg_value), np.zeros((size, size), dtype=np.uint8)

    h, w = rgb.shape[:2]
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    bw, bh = x2 - x1, y2 - y1
    side = max(bw, bh)
    pad = int(round(side * pad_frac))
    full_side = side + 2 * pad

    # Crop tight ROI
    roi_rgb = rgb[y1:y2, x1:x2]
    roi_m = mask_u8[y1:y2, x1:x2]

    # Soft 1px alpha feather to avoid harsh binary cutout artifacts on ViT patch boundaries
    alpha = cv2.GaussianBlur(roi_m.astype(np.float32) / 255.0, (3, 3), 0.5)[..., None]
    comp = np.clip(roi_rgb.astype(np.float32) * alpha + float(bg_value) * (1.0 - alpha), 0, 255).astype(np.uint8)

    canvas_rgb = np.full((full_side, full_side, 3), bg_value, dtype=np.uint8)
    canvas_m = np.zeros((full_side, full_side), dtype=np.uint8)
    oy = (full_side - bh) // 2
    ox = (full_side - bw) // 2
    canvas_rgb[oy : oy + bh, ox : ox + bw] = comp
    canvas_m[oy : oy + bh, ox : ox + bw] = roi_m

    out_rgb = cv2.resize(canvas_rgb, (size, size), interpolation=cv2.INTER_AREA if full_side > size else cv2.INTER_LINEAR)
    out_m = (cv2.resize(canvas_m, (size, size), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8) * 255
    return out_rgb, out_m


def make_masked_crop(
    rgb: np.ndarray,
    mask: np.ndarray,
    size: int = 384,
    pad_frac: float = 0.10,
    bg_value: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply ISNet binary mask and produce a tight square coral crop on neutral gray."""
    mask_u8 = (mask.astype(np.uint8) > 0).astype(np.uint8) * 255
    return _tight_square_crop_from_masked(rgb, mask_u8, size=size, pad_frac=pad_frac, bg_value=bg_value)


def compute_pca_angle_deg(mask: np.ndarray) -> float:
    """Compute canonical major-axis angle in degrees (-180, 180] via 2nd & 3rd moments."""
    ys, xs = np.where(mask > 0)
    if len(xs) < 20:
        return 0.0
    pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
    center = pts.mean(axis=0)
    centered = pts - center
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Principal eigenvector (largest eigenvalue is index 1)
    v = eigvecs[:, 1]
    # Disambiguate 180-degree sign using 3rd moment (skewness) along major axis
    proj = centered @ v
    if float(np.mean(proj**3)) < 0:
        v = -v
    angle_deg = float(math.degrees(math.atan2(v[1], v[0])))
    return angle_deg


def rotate_crop_and_mask(
    rgb: np.ndarray,
    mask_u8: np.ndarray,
    angle_deg: float,
    pad_frac: float = 0.10,
    bg_value: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate a masked coral crop by angle_deg (CCW) without clipping any branch tips."""
    h, w = rgb.shape[:2]
    size = max(h, w)
    # Expand canvas before rotation so corners never clip
    big = int(math.ceil(size * 1.45))
    big_rgb = np.full((big, big, 3), bg_value, dtype=np.uint8)
    big_m = np.zeros((big, big), dtype=np.uint8)
    y0 = (big - h) // 2
    x0 = (big - w) // 2
    big_rgb[y0 : y0 + h, x0 : x0 + w] = rgb
    big_m[y0 : y0 + h, x0 : x0 + w] = mask_u8

    M = cv2.getRotationMatrix2D((big / 2.0, big / 2.0), angle_deg, 1.0)
    rot_rgb = cv2.warpAffine(
        big_rgb,
        M,
        (big, big),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(bg_value, bg_value, bg_value),
    )
    rot_m = cv2.warpAffine(
        big_m,
        M,
        (big, big),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return _tight_square_crop_from_masked(rot_rgb, rot_m, size=size, pad_frac=pad_frac, bg_value=bg_value)


def make_aligned_crop(
    rgb: np.ndarray,
    mask: np.ndarray,
    size: int = 384,
    pad_frac: float = 0.10,
    bg_value: int = 128,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Rotate a masked coral so its principal major axis is horizontal."""
    m_crop, m_mask = make_masked_crop(rgb, mask, size=size, pad_frac=pad_frac, bg_value=bg_value)
    angle = compute_pca_angle_deg(m_mask)
    a_crop, a_mask = rotate_crop_and_mask(m_crop, m_mask, angle_deg=angle, pad_frac=pad_frac, bg_value=bg_value)
    return a_crop, a_mask, angle


def normalize_foreground_lighting(
    rgb: np.ndarray,
    mask_u8: np.ndarray,
    target_l_mean: float = 132.0,
    target_l_std: float = 36.0,
    wb_strength: float = 0.55,
    bg_value: int = 128,
) -> np.ndarray:
    """Normalize coral foreground exposure & underwater color cast while preserving local polyp texture.

    Neutralizes the strong cross-round underwater illumination shift (e.g. dark May silhouettes,
    bright cyan July shots, warm gold Sep/Nov shots, cool blue-grey March shots) strictly on
    foreground coral pixels while keeping neutral gray background untouched.
    """
    fg = mask_u8 > 127
    if fg.sum() < 50:
        return rgb.copy()
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[:, :, 0]
    l_fg = L[fg]
    l_mean, l_std = float(l_fg.mean()), float(l_fg.std()) + 1e-6
    L_norm = np.clip((L - l_mean) * (target_l_std / l_std) + target_l_mean, 10.0, 245.0)

    # Partial white-balance on A/B channels (retains true coral pigmentation differences)
    A = lab[:, :, 1]
    B = lab[:, :, 2]
    a_shift = float(A[fg].mean()) - 128.0
    b_shift = float(B[fg].mean()) - 134.0
    A_norm = np.clip(A - wb_strength * a_shift, 80.0, 180.0)
    B_norm = np.clip(B - wb_strength * b_shift, 80.0, 190.0)

    lab_n = np.stack([L_norm, A_norm, B_norm], axis=-1).astype(np.uint8)
    out = cv2.cvtColor(lab_n, cv2.COLOR_LAB2RGB)
    alpha = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (3, 3), 0.5)[..., None]
    return np.clip(out.astype(np.float32) * alpha + float(bg_value) * (1.0 - alpha), 0, 255).astype(np.uint8)


def normalize_crops_lighting(crops: np.ndarray, masks: np.ndarray, bg_value: int = 128) -> np.ndarray:
    """Apply foreground illumination & white-balance normalization across a batch of masked crops."""
    return np.stack(
        [normalize_foreground_lighting(crops[i], masks[i], bg_value=bg_value) for i in range(len(crops))],
        axis=0,
    )


def load_or_build_dataset(
    data_dir: Path | str = "Data",
    benchmark_csv: Path | str = "outputs/lightweight_benchmark_60.csv",
    cache_path: Path | str = DEFAULT_CACHE_PATH,
    crop_size: int = 384,
    force_rebuild: bool = False,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Load the clean 60-photo SORCE dataset (ZERO duplicates) and cached ISNet coral crops.

    Strictly excludes the 4 MD5-identical Nov 2025 copies (B1, B2, C3, C6) and 1 missing image (C2)
    so all Re-ID evaluations have 0% data leakage.
    """
    manifest = build_manifest(data_dir)
    clean = manifest[manifest["is_clean_gt"]].copy().sort_values(["date", "coral_id"]).reset_index(drop=True)
    clean["month_idx"] = clean["date"].map(DATE_TO_MONTHS)
    clean["key"] = clean["date"] + "__" + clean["coral_id"]

    # Attach predicted ISNet areas from benchmark CSV (zero GT leakage!)
    bench_path = Path(benchmark_csv)
    if bench_path.exists():
        bdf = pd.read_csv(bench_path)[["coral_id", "date", "pred_rembg_isnet_general_use", "px_per_cm"]]
        clean = clean.merge(bdf, on=["coral_id", "date"], how="left")
        clean = clean.rename(columns={"pred_rembg_isnet_general_use": "pred_area_cm2"})
    else:
        clean["pred_area_cm2"] = np.nan
        clean["px_per_cm"] = np.nan

    cache_file = Path(cache_path)
    expected_keys = clean["key"].tolist()

    if cache_file.exists() and not force_rebuild:
        data = np.load(cache_file, allow_pickle=False)
        cached_keys = [str(k) for k in data["keys"].tolist()]
        if cached_keys == expected_keys and int(data["raw_crops"].shape[1]) == crop_size:
            if clean["pred_area_cm2"].isna().any() and "pred_area_cm2" in data:
                clean["pred_area_cm2"] = data["pred_area_cm2"]
            crops = {
                "raw": data["raw_crops"],
                "masked": data["masked_crops"],
                "masks": data["masked_masks"],
                "aligned": data["aligned_crops"],
                "aligned_masks": data["aligned_masks"],
                "pca_angles": data["pca_angles"],
            }
            return clean, crops

    # Build ISNet masks & crops once and cache cleanly outside git
    rembg_dir = Path("models/rembg").resolve()
    if rembg_dir.exists():
        os.environ.setdefault("U2NET_HOME", str(rembg_dir))
    seg = RembgSalientSegmenter("isnet-general-use", work_width=1024)

    raw_list: list[np.ndarray] = []
    masked_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    aligned_list: list[np.ndarray] = []
    amask_list: list[np.ndarray] = []
    angles: list[float] = []
    pred_areas: list[float] = []

    for row in clean.itertuples():
        bgr = load_image_bgr(row.image_path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cal = calibrate_ruler_auto(bgr)
        res = seg.segment(bgr, exclude_mask=cal.ruler_mask)

        raw_sq = make_square_raw_crop(rgb, size=crop_size)
        m_sq, m_mask = make_masked_crop(rgb, res.mask, size=crop_size)
        a_sq, a_mask, ang = make_aligned_crop(rgb, res.mask, size=crop_size)

        raw_list.append(raw_sq)
        masked_list.append(m_sq)
        mask_list.append(m_mask)
        aligned_list.append(a_sq)
        amask_list.append(a_mask)
        angles.append(ang)

        if pd.notna(row.pred_area_cm2):
            pred_areas.append(float(row.pred_area_cm2))
        else:
            area_cm2 = float(res.area_px) / float(cal.px_per_cm**2) if cal.px_per_cm > 0 else np.nan
            pred_areas.append(area_cm2)

    clean["pred_area_cm2"] = pred_areas
    crops = {
        "raw": np.stack(raw_list, axis=0),
        "masked": np.stack(masked_list, axis=0),
        "masks": np.stack(mask_list, axis=0),
        "aligned": np.stack(aligned_list, axis=0),
        "aligned_masks": np.stack(amask_list, axis=0),
        "pca_angles": np.array(angles, dtype=np.float32),
    }

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_file,
        keys=np.array(expected_keys),
        raw_crops=crops["raw"],
        masked_crops=crops["masked"],
        masked_masks=crops["masks"],
        aligned_crops=crops["aligned"],
        aligned_masks=crops["aligned_masks"],
        pca_angles=crops["pca_angles"],
        pred_area_cm2=np.array(pred_areas, dtype=np.float32),
    )
    return clean, crops


# ---------------------------------------------------------------------------
# 2. Underwater Coral Augmentations & Multi-View / Perspective TTA
# ---------------------------------------------------------------------------


def perspective_warp_crop(
    rgb: np.ndarray,
    mask_u8: np.ndarray,
    tilt_x: float = 0.0,
    tilt_y: float = 0.0,
    pad_frac: float = 0.10,
    bg_value: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a 3D camera-viewing-angle tilt via projective homography."""
    h, w = rgb.shape[:2]
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)

    # Projective foreshortening along X (left/right tilt) and Y (top/bottom tilt)
    dx_t = tilt_x * w * 0.5
    dy_t = tilt_y * h * 0.5
    dst = np.array(
        [
            [max(0.0, dx_t), max(0.0, dy_t)],
            [min(w - 1.0, (w - 1.0) + min(0.0, dx_t)), max(0.0, -dy_t)],
            [min(w - 1.0, (w - 1.0) - max(0.0, dx_t)), min(h - 1.0, (h - 1.0) + min(0.0, dy_t))],
            [max(0.0, -dx_t), min(h - 1.0, (h - 1.0) - max(0.0, dy_t))],
        ],
        dtype=np.float32,
    )
    # Apply mild corner pinch for realistic trapezoidal perspective
    dst = np.array(
        [
            [w * max(0.0, tilt_y) * 0.45, h * max(0.0, tilt_x) * 0.45],
            [w * (1.0 - max(0.0, tilt_y) * 0.45), h * max(0.0, -tilt_x) * 0.45],
            [w * (1.0 - max(0.0, -tilt_y) * 0.45), h * (1.0 - max(0.0, -tilt_x) * 0.45)],
            [w * max(0.0, -tilt_y) * 0.45, h * (1.0 - max(0.0, tilt_x) * 0.45)],
        ],
        dtype=np.float32,
    )

    H = cv2.getPerspectiveTransform(src, dst)
    warped_rgb = cv2.warpPerspective(
        rgb,
        H,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(bg_value, bg_value, bg_value),
    )
    warped_m = cv2.warpPerspective(
        mask_u8,
        H,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return _tight_square_crop_from_masked(warped_rgb, warped_m, size=w, pad_frac=pad_frac, bg_value=bg_value)


def apply_underwater_color_jitter(
    rgb: np.ndarray,
    mask_u8: np.ndarray,
    rng: np.random.Generator,
    bg_value: int = 128,
) -> np.ndarray:
    """Apply realistic underwater illumination, white-balance & turbidity jitter strictly to coral foreground."""
    out = rgb.astype(np.float32)
    fg = mask_u8 > 127

    # Brightness & contrast shift
    alpha = float(rng.uniform(0.82, 1.18))
    beta = float(rng.uniform(-16.0, 16.0))
    out = (out - 128.0) * alpha + 128.0 + beta

    # Underwater white-balance shift (red attenuation vs cyan-green cast)
    r_gain = float(rng.uniform(0.86, 1.16))
    g_gain = float(rng.uniform(0.92, 1.10))
    b_gain = float(rng.uniform(0.88, 1.16))
    out[:, :, 0] *= r_gain
    out[:, :, 1] *= g_gain
    out[:, :, 2] *= b_gain

    # Mild gamma shift
    gamma = float(rng.uniform(0.86, 1.16))
    out = np.clip(out, 0, 255)
    out = ((out / 255.0) ** gamma) * 255.0

    out_u8 = np.clip(out, 0, 255).astype(np.uint8)

    # Mild saturation shift in HSV
    sat_scale = float(rng.uniform(0.80, 1.22))
    hsv = cv2.cvtColor(out_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_scale, 0, 255)
    out_u8 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    # Occasional slight underwater turbidity blur
    if rng.random() < 0.25:
        out_u8 = cv2.GaussianBlur(out_u8, (3, 3), float(rng.uniform(0.4, 1.0)))

    # Keep background clean neutral gray
    res = np.full_like(rgb, bg_value)
    res[fg] = out_u8[fg]
    return res


def augment_coral_crop(
    rgb: np.ndarray,
    mask_u8: np.ndarray,
    rng: np.random.Generator,
    max_rot_deg: float = 180.0,
    perspective_strength: float = 0.22,
    aspect_jitter: float = 0.10,
    pad_range: tuple[float, float] = (0.06, 0.18),
    color_jitter: bool = True,
    allow_flips: bool = False,
    bg_value: int = 128,
) -> np.ndarray:
    """Full stochastic underwater coral augmentation simulating multi-month growth & dive camera variation."""
    img = rgb.copy()
    m = mask_u8.copy()
    size = img.shape[0]

    # 1. Optional chirality-breaking flips (ablated explicitly!)
    if allow_flips:
        if rng.random() < 0.5:
            img = cv2.flip(img, 1)
            m = cv2.flip(m, 1)
        if rng.random() < 0.5:
            img = cv2.flip(img, 0)
            m = cv2.flip(m, 0)

    # 2. Random rotation (diver slate orientation changes across dives)
    angle = float(rng.uniform(-max_rot_deg, max_rot_deg))
    pad_frac = float(rng.uniform(pad_range[0], pad_range[1]))
    img, m = rotate_crop_and_mask(img, m, angle_deg=angle, pad_frac=pad_frac, bg_value=bg_value)

    # 3. Perspective camera tilt warp
    if perspective_strength > 0 and rng.random() < 0.85:
        tx = float(rng.uniform(-perspective_strength, perspective_strength))
        ty = float(rng.uniform(-perspective_strength, perspective_strength))
        img, m = perspective_warp_crop(img, m, tilt_x=tx, tilt_y=ty, pad_frac=pad_frac, bg_value=bg_value)

    # 4. Anisotropic scale jitter (simulates asymmetric branch tip growth over months)
    if aspect_jitter > 0 and rng.random() < 0.80:
        sx = float(rng.uniform(1.0 - aspect_jitter, 1.0 + aspect_jitter))
        sy = float(rng.uniform(1.0 - aspect_jitter, 1.0 + aspect_jitter))
        nw = max(16, int(round(size * sx)))
        nh = max(16, int(round(size * sy)))
        img_s = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        m_s = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_NEAREST)
        img, m = _tight_square_crop_from_masked(img_s, m_s, size=size, pad_frac=pad_frac, bg_value=bg_value)

    # 5. Underwater illumination / color shift on coral foreground
    if color_jitter:
        img = apply_underwater_color_jitter(img, m, rng=rng, bg_value=bg_value)

    return img


def generate_tta_views(
    rgb: np.ndarray,
    mask_u8: np.ndarray,
    mode: str = "rot12",
    bg_value: int = 128,
) -> list[np.ndarray]:
    """Generate deterministic multi-angle and/or perspective TTA views for a masked coral crop."""
    if mode == "none":
        return [rgb]
    if mode == "small_rot5":
        angles = [-30.0, -15.0, 0.0, 15.0, 30.0]
        return [rgb if a == 0 else rotate_crop_and_mask(rgb, mask_u8, a, bg_value=bg_value)[0] for a in angles]
    if mode == "small_rot5_persp":
        angles = [-30.0, -15.0, 0.0, 15.0, 30.0]
        views = [rgb if a == 0 else rotate_crop_and_mask(rgb, mask_u8, a, bg_value=bg_value)[0] for a in angles]
        for tx, ty in [(0.16, 0.0), (-0.16, 0.0), (0.0, 0.16), (0.0, -0.16)]:
            views.append(perspective_warp_crop(rgb, mask_u8, tilt_x=tx, tilt_y=ty, bg_value=bg_value)[0])
        return views
    if mode == "rot2_180":
        r180, _ = rotate_crop_and_mask(rgb, mask_u8, 180.0, bg_value=bg_value)
        return [rgb, r180]
    if mode == "rot4":
        angles = [0.0, 90.0, 180.0, 270.0]
        return [rgb if a == 0 else rotate_crop_and_mask(rgb, mask_u8, a, bg_value=bg_value)[0] for a in angles]
    if mode == "rot8":
        angles = [i * 45.0 for i in range(8)]
        return [rgb if a == 0 else rotate_crop_and_mask(rgb, mask_u8, a, bg_value=bg_value)[0] for a in angles]
    if mode == "rot12":
        angles = [i * 30.0 for i in range(12)]
        return [rgb if a == 0 else rotate_crop_and_mask(rgb, mask_u8, a, bg_value=bg_value)[0] for a in angles]
    if mode == "rot12_persp":
        angles = [i * 30.0 for i in range(12)]
        views = [rgb if a == 0 else rotate_crop_and_mask(rgb, mask_u8, a, bg_value=bg_value)[0] for a in angles]
        for tx, ty in [(0.18, 0.0), (-0.18, 0.0), (0.0, 0.18), (0.0, -0.18)]:
            views.append(perspective_warp_crop(rgb, mask_u8, tilt_x=tx, tilt_y=ty, bg_value=bg_value)[0])
        return views
    if mode == "rot24":
        angles = [i * 15.0 for i in range(24)]
        return [rgb if a == 0 else rotate_crop_and_mask(rgb, mask_u8, a, bg_value=bg_value)[0] for a in angles]
    raise ValueError(f"Unknown TTA mode: {mode}")


# ---------------------------------------------------------------------------
# 3. Feature Extractors (Classical CV + Local Offline Timm Deep Backbones)
# ---------------------------------------------------------------------------


class ClassicalCoralExtractor:
    """Zero-ML classical CV descriptor (<5 ms CPU): Lab/HSV histograms + Hu moments + Fourier shape."""

    name = "classical_cv_color_shape"

    def extract_one(self, rgb: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
        fg = mask_u8 > 127
        if fg.sum() < 20:
            fg = np.ones(mask_u8.shape, dtype=bool)

        # 1. Foreground Lab + HSV color histograms (captures coral pigmentation & polyp tint)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        h_l = np.histogram(lab[:, :, 0][fg], bins=16, range=(0, 256))[0].astype(np.float32)
        h_a = np.histogram(lab[:, :, 1][fg], bins=16, range=(90, 170))[0].astype(np.float32)
        h_b = np.histogram(lab[:, :, 2][fg], bins=16, range=(90, 185))[0].astype(np.float32)
        h_h = np.histogram(hsv[:, :, 0][fg], bins=18, range=(0, 180))[0].astype(np.float32)
        h_s = np.histogram(hsv[:, :, 1][fg], bins=12, range=(0, 256))[0].astype(np.float32)
        color_vec = np.concatenate([h_l, h_a, h_b, h_h, h_s])
        color_vec = color_vec / (np.linalg.norm(color_vec) + 1e-8)

        # 2. Rotation-invariant Hu moments + geometric morphology descriptors
        m_bin = (fg.astype(np.uint8)) * 255
        moments = cv2.moments(m_bin, binaryImage=True)
        hu = cv2.HuMoments(moments).flatten()
        hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
        hu_log = np.clip(hu_log, -15.0, 15.0) / 15.0

        contours, _ = cv2.findContours(m_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if contours:
            cnt = max(contours, key=cv2.contourArea)
            area = float(cv2.contourArea(cnt)) + 1e-6
            perim = float(cv2.arcLength(cnt, True)) + 1e-6
            hull = cv2.convexHull(cnt)
            hull_area = float(cv2.contourArea(hull)) + 1e-6
            solidity = area / hull_area
            circularity = 4.0 * math.pi * area / (perim**2)
            # Radial signature Fourier magnitudes (rotation & scale invariant branch-count signature!)
            pts = cnt[:, 0, :].astype(np.float32)
            cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
            dists = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
            # Resample contour radii to 64 evenly spaced points
            idx = np.linspace(0, len(dists) - 1, 64).astype(int)
            r_sig = dists[idx] / (dists.mean() + 1e-6)
            fft_mag = np.abs(np.fft.rfft(r_sig))[1:17]  # harmonics 1..16
            fft_mag = fft_mag / (np.linalg.norm(fft_mag) + 1e-8)
            # Aspect ratio of minAreaRect
            (_, (rw, rh), _) = cv2.minAreaRect(cnt)
            aspect = min(rw, rh) / (max(rw, rh) + 1e-6)
        else:
            solidity, circularity, aspect = 0.0, 0.0, 1.0
            fft_mag = np.zeros(16, dtype=np.float32)

        # 3. Radial ring color/fill profile (rotation invariant!)
        ys, xs = np.where(fg)
        cy0, cx0 = ys.mean(), xs.mean()
        rad = np.hypot(xs - cx0, ys - cy0)
        rmax = float(np.percentile(rad, 98)) + 1e-6
        ring_means = []
        for r0, r1 in [(0.0, 0.35), (0.35, 0.70), (0.70, 1.05)]:
            sel = (rad >= r0 * rmax) & (rad < r1 * rmax)
            if sel.sum() > 5:
                ring_means.extend(
                    [
                        float(lab[ys[sel], xs[sel], 0].mean()) / 255.0,
                        float(lab[ys[sel], xs[sel], 1].mean()) / 255.0,
                        float(lab[ys[sel], xs[sel], 2].mean()) / 255.0,
                    ]
                )
            else:
                ring_means.extend([0.5, 0.5, 0.5])

        shape_vec = np.concatenate(
            [
                hu_log.astype(np.float32),
                np.array([solidity, circularity, aspect], dtype=np.float32),
                fft_mag.astype(np.float32),
                np.array(ring_means, dtype=np.float32),
            ]
        )
        shape_vec = shape_vec / (np.linalg.norm(shape_vec) + 1e-8)

        # Equal weight between morphology/shape and color pigmentation
        feat = np.concatenate([shape_vec * 0.65, color_vec * 0.35]).astype(np.float32)
        return feat / (np.linalg.norm(feat) + 1e-8)

    def extract_batch(self, crops: np.ndarray, masks: np.ndarray) -> np.ndarray:
        feats = [self.extract_one(crops[i], masks[i]) for i in range(len(crops))]
        return np.stack(feats, axis=0)

    def benchmark_cpu_latency(self, sample_rgb: np.ndarray, sample_mask: np.ndarray, n_runs: int = 50) -> float:
        for _ in range(5):
            self.extract_one(sample_rgb, sample_mask)
        t0 = time.perf_counter()
        for _ in range(n_runs):
            self.extract_one(sample_rgb, sample_mask)
        return (time.perf_counter() - t0) * 1000.0 / n_runs


class TimmFeatureExtractor:
    """Offline local feature extractor wrapping any timm vision backbone (DINOv2, MegaDescriptor, ConvNeXt)."""

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        batch_size: int = 32,
        input_size_override: int | None = None,
    ):
        import timm

        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size

        create_kwargs: dict[str, Any] = {"pretrained": True, "num_classes": 0}
        if input_size_override is not None and "vit_" in model_name:
            create_kwargs["img_size"] = input_size_override
            create_kwargs["dynamic_img_size"] = True

        self.model = timm.create_model(model_name, **create_kwargs).to(self.device).eval()
        self.data_cfg = timm.data.resolve_model_data_config(self.model)
        if input_size_override is not None:
            self.data_cfg["input_size"] = (3, input_size_override, input_size_override)
        self.img_size = int(self.data_cfg["input_size"][1])
        self.mean = torch.tensor(self.data_cfg["mean"], dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(self.data_cfg["std"], dtype=torch.float32).view(1, 3, 1, 1)
        self.embed_dim = int(self.model.num_features)
        self.n_params_m = float(sum(p.numel() for p in self.model.parameters()) / 1e6)

    def _preprocess_batch(self, images_rgb: list[np.ndarray] | np.ndarray) -> torch.Tensor:
        tensors = []
        for img in images_rgb:
            if img.shape[0] != self.img_size or img.shape[1] != self.img_size:
                img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
            t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            tensors.append(t)
        batch = torch.stack(tensors, dim=0)
        return (batch - self.mean) / self.std

    @torch.inference_mode()
    def extract_images(self, images_rgb: list[np.ndarray] | np.ndarray) -> np.ndarray:
        """Extract L2-normalized float32 embeddings for a list/array of RGB images."""
        n = len(images_rgb)
        out = []
        for i in range(0, n, self.batch_size):
            chunk = images_rgb[i : i + self.batch_size]
            x = self._preprocess_batch(chunk).to(self.device)
            feats = self.model(x)
            feats = F.normalize(feats.float(), p=2, dim=-1)
            out.append(feats.cpu().numpy())
        return np.concatenate(out, axis=0)

    def extract_multiview(
        self,
        crops: np.ndarray,
        masks: np.ndarray,
        tta_mode: str = "rot12",
    ) -> np.ndarray:
        """Extract L2-normalized embeddings of shape (N, V, D) across TTA views for all images."""
        all_views: list[np.ndarray] = []
        n_views = 0
        for i in range(len(crops)):
            vs = generate_tta_views(crops[i], masks[i], mode=tta_mode)
            n_views = len(vs)
            all_views.extend(vs)
        embs = self.extract_images(all_views)
        return embs.reshape(len(crops), n_views, -1)

    @torch.inference_mode()
    def extract_foreground_patch_tokens(
        self,
        crops: np.ndarray,
        masks: np.ndarray,
        fg_threshold: float = 0.20,
    ) -> list[np.ndarray]:
        """Extract L2-normalized DINOv2 foreground patch tokens masked to the coral silhouette.

        Zero extra weights: reuses forward_features() on the ViT backbone to capture fine-grained
        part-level branch & skeletal-junction similarity invariant to 2x-8x growth and partial framing.
        """
        patch_size = 14
        if hasattr(self.model, "patch_embed") and hasattr(self.model.patch_embed, "patch_size"):
            ps = self.model.patch_embed.patch_size
            patch_size = int(ps[0]) if isinstance(ps, (tuple, list)) else int(ps)
        grid = self.img_size // patch_size
        n_prefix = int(getattr(self.model, "num_prefix_tokens", 1))

        tokens_list: list[np.ndarray] = []
        for i in range(0, len(crops), self.batch_size):
            chunk_imgs = crops[i : i + self.batch_size]
            chunk_masks = masks[i : i + self.batch_size]
            x = self._preprocess_batch(chunk_imgs).to(self.device)
            feats = self.model.forward_features(x)  # (B, n_prefix + grid*grid, D)
            patch_feats = feats[:, n_prefix:, :]
            patch_feats = F.normalize(patch_feats.float(), p=2, dim=-1).cpu().numpy()

            for b in range(len(chunk_imgs)):
                # Downsample coral mask to patch grid fraction
                m_f = (chunk_masks[b] > 127).astype(np.float32)
                m_grid = cv2.resize(m_f, (grid, grid), interpolation=cv2.INTER_AREA).reshape(-1)
                sel = m_grid >= fg_threshold
                if sel.sum() < 8:
                    sel = np.argsort(-m_grid)[:16]
                tokens_list.append(patch_feats[b, sel].astype(np.float32))
        return tokens_list

    @torch.inference_mode()
    def benchmark_cpu_latency(self, sample_rgb: np.ndarray, n_warmup: int = 3, n_runs: int = 15) -> float:
        """Measure authentic single-image CPU inference latency in milliseconds (Windows laptop proxy)."""
        prev_dev = self.device
        model_cpu = self.model.to("cpu").eval()
        x = self._preprocess_batch([sample_rgb])
        for _ in range(n_warmup):
            _ = model_cpu(x)
        t0 = time.perf_counter()
        for _ in range(n_runs):
            _ = model_cpu(x)
        ms = (time.perf_counter() - t0) * 1000.0 / n_runs
        self.model.to(prev_dev)
        return ms

    def benchmark_onnx_cpu_latency(
        self,
        sample_rgb: np.ndarray,
        onnx_path: Path | str,
        n_warmup: int = 5,
        n_runs: int = 25,
    ) -> tuple[float, float]:
        """Export backbone to ONNX and benchmark CPUExecutionProvider latency + file size (MB)."""
        import onnxruntime as ort

        onnx_file = Path(onnx_path)
        onnx_file.parent.mkdir(parents=True, exist_ok=True)
        prev_dev = self.device
        model_cpu = self.model.to("cpu").eval()
        dummy = self._preprocess_batch([sample_rgb])

        torch.onnx.export(
            model_cpu,
            dummy,
            str(onnx_file),
            input_names=["image"],
            output_names=["embedding"],
            dynamic_axes={"image": {0: "batch"}, "embedding": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        self.model.to(prev_dev)

        sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
        inp = dummy.numpy()
        for _ in range(n_warmup):
            _ = sess.run(None, {"image": inp})
        t0 = time.perf_counter()
        for _ in range(n_runs):
            _ = sess.run(None, {"image": inp})
        ms = (time.perf_counter() - t0) * 1000.0 / n_runs
        size_mb = onnx_file.stat().st_size / 1e6
        return ms, size_mb

    def release(self) -> None:
        del self.model
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


# ---------------------------------------------------------------------------
# 4. Similarity Scoring, Recency Weighting, Biological Area Prior & Hungarian
# ---------------------------------------------------------------------------


def pairwise_view_similarity(
    q_embs: np.ndarray,
    g_embs: np.ndarray,
    view_mode: Literal["max", "mean", "top2_mean"] = "max",
) -> np.ndarray:
    """Compute (Nq, Ng) cosine similarity between single-view or multi-view (N, V, D) embeddings."""
    if q_embs.ndim == 2 and g_embs.ndim == 2:
        return q_embs @ g_embs.T

    q = q_embs if q_embs.ndim == 3 else q_embs[:, None, :]
    g = g_embs if g_embs.ndim == 3 else g_embs[:, None, :]

    if view_mode == "mean":
        qm = q.mean(axis=1)
        qm = qm / (np.linalg.norm(qm, axis=1, keepdims=True) + 1e-8)
        gm = g.mean(axis=1)
        gm = gm / (np.linalg.norm(gm, axis=1, keepdims=True) + 1e-8)
        return qm @ gm.T

    # All-pairs view cosine similarity: (Nq, Vq, Ng, Vg)
    sim4 = np.einsum("qvd,gwd->qgvw", q, g)
    flat = sim4.reshape(q.shape[0], g.shape[0], -1)
    if view_mode == "max":
        return flat.max(axis=-1)
    if view_mode == "top2_mean":
        k = min(2, flat.shape[-1])
        part = np.partition(flat, -k, axis=-1)[..., -k:]
        return part.mean(axis=-1)
    raise ValueError(f"Unknown view_mode: {view_mode}")


def estimate_monthly_log_growth(
    gallery_ids: list[str],
    gallery_months: np.ndarray,
    gallery_areas: np.ndarray,
    fallback_monthly_rate: float = 0.22,
) -> float:
    """Estimate expected monthly log-area growth purely from past gallery rounds (zero leakage)."""
    rates = []
    unique_ids = sorted(set(gallery_ids))
    ids_arr = np.array(gallery_ids)
    for cid in unique_ids:
        idx = np.where(ids_arr == cid)[0]
        if len(idx) < 2:
            continue
        order = idx[np.argsort(gallery_months[idx])]
        for a, b in zip(order[:-1], order[1:]):
            dm = float(gallery_months[b] - gallery_months[a])
            aa, ab = float(gallery_areas[a]), float(gallery_areas[b])
            if dm > 0 and aa > 0 and ab > 0 and np.isfinite(aa) and np.isfinite(ab):
                rates.append(math.log(ab / aa) / dm)
    if len(rates) >= 5:
        return float(np.clip(np.median(rates), 0.05, 0.45))
    return fallback_monthly_rate


def compute_area_prior_matrix(
    query_areas: np.ndarray,
    query_month: float,
    gallery_ids: list[str],
    gallery_months: np.ndarray,
    gallery_areas: np.ndarray,
    unique_corals: list[str],
    sigma_log: float = 0.48,
) -> np.ndarray:
    """Compute bounded [-1, +1] biological area-growth compatibility prior (uses ONLY offline ISNet areas)."""
    monthly_rate = estimate_monthly_log_growth(gallery_ids, gallery_months, gallery_areas)
    ids_arr = np.array(gallery_ids)
    prior = np.zeros((len(query_areas), len(unique_corals)), dtype=np.float32)

    for j, cid in enumerate(unique_corals):
        idx = np.where(ids_arr == cid)[0]
        # Most recent observation for this coral in the gallery
        latest = idx[int(np.argmax(gallery_months[idx]))]
        g_area = float(gallery_areas[latest])
        dm = max(0.5, float(query_month - gallery_months[latest]))
        if not np.isfinite(g_area) or g_area <= 0:
            continue
        expected_log_ratio = monthly_rate * dm
        # Scale uncertainty gently with elapsed time
        eff_sigma = sigma_log * math.sqrt(dm / 2.0)
        for i, q_area in enumerate(query_areas):
            if not np.isfinite(q_area) or q_area <= 0:
                continue
            obs_log_ratio = math.log(float(q_area) / g_area)
            z = (obs_log_ratio - expected_log_ratio) / eff_sigma
            # Smooth Gaussian compatibility mapped to [-1, +1]
            prior[i, j] = float(2.0 * math.exp(-0.5 * z * z) - 1.0)
    return prior


def score_gallery_query(
    q_embs: np.ndarray,
    g_embs: np.ndarray,
    gallery_ids: list[str],
    gallery_months: np.ndarray,
    query_month: float,
    unique_corals: list[str] | None = None,
    view_mode: Literal["max", "mean", "top2_mean"] = "max",
    agg: Literal["mean", "max", "latest", "recency_weighted", "recency_blend"] = "recency_blend",
    recency_decay: float = 0.20,
    query_areas: np.ndarray | None = None,
    gallery_areas: np.ndarray | None = None,
    area_weight: float = 0.0,
) -> tuple[np.ndarray, list[str]]:
    """Score query batch against historical gallery corals with optional recency & area prior."""
    corals = unique_corals or sorted(set(gallery_ids))
    sim_qg = pairwise_view_similarity(q_embs, g_embs, view_mode=view_mode)
    ids_arr = np.array(gallery_ids)

    scores = np.zeros((sim_qg.shape[0], len(corals)), dtype=np.float32)
    for j, cid in enumerate(corals):
        idx = np.where(ids_arr == cid)[0]
        sub = sim_qg[:, idx]  # (Nq, K_rounds)
        months = gallery_months[idx]
        latest_col = int(np.argmax(months))

        if agg == "mean":
            scores[:, j] = sub.mean(axis=1)
        elif agg == "max":
            scores[:, j] = sub.max(axis=1)
        elif agg == "latest":
            scores[:, j] = sub[:, latest_col]
        elif agg == "recency_weighted":
            dt = np.maximum(0.0, query_month - months)
            w = np.exp(-recency_decay * dt)
            w = w / (w.sum() + 1e-8)
            scores[:, j] = sub @ w
        elif agg == "recency_blend":
            dt = np.maximum(0.0, query_month - months)
            w = np.exp(-recency_decay * dt)
            w = w / (w.sum() + 1e-8)
            rec_avg = sub @ w
            max_s = sub.max(axis=1)
            latest_s = sub[:, latest_col]
            scores[:, j] = 0.45 * latest_s + 0.35 * max_s + 0.20 * rec_avg
        else:
            raise ValueError(f"Unknown agg mode: {agg}")

    if area_weight > 0.0 and query_areas is not None and gallery_areas is not None:
        prior = compute_area_prior_matrix(
            query_areas=query_areas,
            query_month=query_month,
            gallery_ids=gallery_ids,
            gallery_months=gallery_months,
            gallery_areas=gallery_areas,
            unique_corals=corals,
        )
        scores = scores + float(area_weight) * prior

    return scores, corals


def apply_csls(sim: np.ndarray, k: int = 3) -> np.ndarray:
    """Cross-Domain Similarity Local Scaling (CSLS) for unsupervised hubness reduction.

    Penalizes 'hub' corals (e.g. generic dense bushes) that have uniformly high cosine similarity
    to every query, sharpening true individual matches with zero ground-truth leakage.
    """
    kq = min(k, sim.shape[1])
    kg = min(k, sim.shape[0])
    rq = np.sort(sim, axis=1)[:, -kq:].mean(axis=1, keepdims=True)
    rg = np.sort(sim, axis=0)[-kg:, :].mean(axis=0, keepdims=True)
    return (2.0 * sim - rq - rg).astype(np.float32)


def compute_batch_centered_area_prior(
    df: pd.DataFrame,
    r_date: str,
    unique_corals: list[str],
    sigma_log: float = 0.34,
) -> np.ndarray:
    """Batch-centered biological area prior using ONLY offline ISNet predicted areas (zero GT leakage).

    Centers each dive round's log-areas by that unlabeled round's median log-area, automatically
    canceling batch-wide seasonal growth spurts and camera/slate scale drift while preserving
    each coral's relative size trajectory across monitoring rounds.
    """
    tr_idx = np.where(df["date"].values < r_date)[0]
    te_idx = np.where(df["date"].values == r_date)[0]

    # Round median log-area computed strictly per round (no labels used!)
    round_med: dict[str, float] = {}
    for dt in df["date"].unique():
        if dt > r_date:
            continue
        sub_a = df.loc[df["date"] == dt, "pred_area_cm2"].values.astype(np.float64)
        valid = sub_a[np.isfinite(sub_a) & (sub_a > 0)]
        round_med[str(dt)] = float(np.median(np.log(valid))) if len(valid) > 0 else 0.0

    q_areas = df.iloc[te_idx]["pred_area_cm2"].values.astype(np.float64)
    q_rel = np.log(np.maximum(q_areas, 0.1)) - round_med[r_date]

    tr_df = df.iloc[tr_idx]
    prior = np.zeros((len(te_idx), len(unique_corals)), dtype=np.float32)
    for j, cid in enumerate(unique_corals):
        sub = tr_df[tr_df["coral_id"] == cid].sort_values("month_idx")
        rels = [
            math.log(max(float(r.pred_area_cm2), 0.1)) - round_med[str(r.date)]
            for r in sub.itertuples()
            if np.isfinite(r.pred_area_cm2) and r.pred_area_cm2 > 0
        ]
        if not rels:
            continue
        # Latest round carries highest weight, stabilized by historical average
        g_rel = 0.65 * rels[-1] + 0.35 * float(np.mean(rels))
        for i in range(len(te_idx)):
            if not np.isfinite(q_areas[i]) or q_areas[i] <= 0:
                continue
            z = (q_rel[i] - g_rel) / sigma_log
            prior[i, j] = float(2.0 * math.exp(-0.5 * z * z) - 1.0)
    return prior


def apply_domain_postprocessing(
    round_results: dict[str, tuple[np.ndarray, list[str], list[str]]],
    df: pd.DataFrame,
    use_csls: bool = True,
    csls_k: int = 3,
    area_weight: float = 0.12,
    area_mode: Literal["batch_centered", "growth_ratio"] = "batch_centered",
    sigma_log: float = 0.34,
) -> dict[str, tuple[np.ndarray, list[str], list[str]]]:
    """Apply unsupervised hubness reduction (CSLS) and offline biological area prior to round similarity matrices."""
    out: dict[str, tuple[np.ndarray, list[str], list[str]]] = {}
    for r_date, (sim, q_ids, corals) in round_results.items():
        m = apply_csls(sim, k=csls_k) if use_csls else sim.copy()
        if area_weight > 0.0:
            if area_mode == "batch_centered":
                prior = compute_batch_centered_area_prior(df, r_date, corals, sigma_log=sigma_log)
            else:
                tr_idx = np.where(df["date"].values < r_date)[0]
                te_idx = np.where(df["date"].values == r_date)[0]
                prior = compute_area_prior_matrix(
                    query_areas=df.iloc[te_idx]["pred_area_cm2"].values.astype(np.float32),
                    query_month=DATE_TO_MONTHS[r_date],
                    gallery_ids=df.iloc[tr_idx]["coral_id"].tolist(),
                    gallery_months=df.iloc[tr_idx]["month_idx"].values.astype(np.float32),
                    gallery_areas=df.iloc[tr_idx]["pred_area_cm2"].values.astype(np.float32),
                    unique_corals=corals,
                )
            m = m + float(area_weight) * prior
        out[r_date] = (m.astype(np.float32), q_ids, corals)
    return out


def hungarian_batch_match(sim_matrix: np.ndarray, gallery_corals: list[str]) -> list[str]:
    """Solve globally optimal 1-to-1 dive-batch assignment via Hungarian algorithm."""
    row_ind, col_ind = linear_sum_assignment(-sim_matrix)
    preds = [""] * sim_matrix.shape[0]
    for r, c in zip(row_ind, col_ind):
        preds[int(r)] = gallery_corals[int(c)]
    return preds


# ---------------------------------------------------------------------------
# 5. Evaluation Metrics & Open-Set Rejection
# ---------------------------------------------------------------------------


def evaluate_round_predictions(
    sim_matrix: np.ndarray,
    query_ids: list[str],
    gallery_corals: list[str],
) -> dict[str, Any]:
    """Compute Top-1, Top-3, MRR, Hungarian 1-to-1 accuracy, and confidence margins for one round."""
    n_q = len(query_ids)
    hungarian_preds = hungarian_batch_match(sim_matrix, gallery_corals)

    top1_hits = 0
    top3_hits = 0
    hung_hits = 0
    rr_sum = 0.0
    rows = []

    for i, gt_id in enumerate(query_ids):
        scores = sim_matrix[i]
        order = np.argsort(-scores)
        ranked_ids = [gallery_corals[int(c)] for c in order]
        rank = ranked_ids.index(gt_id) + 1 if gt_id in ranked_ids else len(gallery_corals) + 1

        pred_top1 = ranked_ids[0]
        pred_hung = hungarian_preds[i]
        s1 = float(scores[order[0]])
        s2 = float(scores[order[1]]) if len(order) > 1 else 0.0
        margin = s1 - s2

        top1_ok = pred_top1 == gt_id
        top3_ok = rank <= 3
        hung_ok = pred_hung == gt_id
        top1_hits += int(top1_ok)
        top3_hits += int(top3_ok)
        hung_hits += int(hung_ok)
        rr_sum += 1.0 / rank

        rows.append(
            {
                "gt_coral_id": gt_id,
                "pred_top1": pred_top1,
                "pred_hungarian": pred_hung,
                "top1_correct": top1_ok,
                "top3_correct": top3_ok,
                "hungarian_correct": hung_ok,
                "rank": rank,
                "top1_score": s1,
                "margin": margin,
            }
        )

    return {
        "n_queries": n_q,
        "top1_acc": top1_hits / n_q,
        "top3_acc": top3_hits / n_q,
        "mrr": rr_sum / n_q,
        "hungarian_acc": hung_hits / n_q,
        "top1_hits": top1_hits,
        "hungarian_hits": hung_hits,
        "details": rows,
    }


def evaluate_chronological_scores(
    round_results: dict[str, tuple[np.ndarray, list[str], list[str]]],
    method_name: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Aggregate chronological forward metrics across all evaluation rounds (Micro + Macro)."""
    per_round: dict[str, dict[str, Any]] = {}
    all_details = []

    total_q = 0
    total_top1 = 0
    total_top3 = 0
    total_hung = 0
    total_rr = 0.0

    for r_date in EVAL_ROUNDS:
        if r_date not in round_results:
            continue
        sim_mat, q_ids, g_corals = round_results[r_date]
        res = evaluate_round_predictions(sim_mat, q_ids, g_corals)
        per_round[r_date] = res
        total_q += res["n_queries"]
        total_top1 += res["top1_hits"]
        total_top3 += sum(1 for d in res["details"] if d["top3_correct"])
        total_hung += res["hungarian_hits"]
        total_rr += res["mrr"] * res["n_queries"]
        for d in res["details"]:
            all_details.append({"method": method_name, "date": r_date, **d})

    n_rounds = max(1, len(per_round))
    summary: dict[str, Any] = {
        "method": method_name,
        "n_queries": total_q,
        "micro_top1": total_top1 / max(1, total_q),
        "micro_top3": total_top3 / max(1, total_q),
        "micro_mrr": total_rr / max(1, total_q),
        "micro_hungarian": total_hung / max(1, total_q),
        "macro_top1": float(np.mean([r["top1_acc"] for r in per_round.values()])),
        "macro_hungarian": float(np.mean([r["hungarian_acc"] for r in per_round.values()])),
    }
    for r_date in EVAL_ROUNDS:
        short = DATE_SHORT_LABEL[r_date].replace(" ", "_").lower()
        if r_date in per_round:
            summary[f"{short}_top1"] = per_round[r_date]["top1_acc"]
            summary[f"{short}_hung"] = per_round[r_date]["hungarian_acc"]
        else:
            summary[f"{short}_top1"] = np.nan
            summary[f"{short}_hung"] = np.nan

    return summary, pd.DataFrame(all_details)


def _compute_auroc_and_f1(y_true_known: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Pure-NumPy ROC AUROC, Best F1 (for detecting NEW/unknown corals), and TPR@10%FPR."""
    # Positive class = KNOWN coral (1); Negative class = NEW / UNMATCHED coral (0)
    # Also compute F1 for flagging NEW corals (score < thresh)
    y = y_true_known.astype(np.int32)
    s = scores.astype(np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return {"auroc": float("nan"), "best_new_f1": float("nan"), "opt_threshold": float("nan"), "tpr_at_10fpr": float("nan")}

    # Exact Mann-Whitney U AUROC (handles ties properly)
    diff = pos[:, None] - neg[None, :]
    auroc = float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))

    # Sweep thresholds for detecting NEW/unmatched corals (predict NEW if score < thresh)
    thresholds = np.unique(np.concatenate([s - 1e-6, s + 1e-6]))
    best_f1 = 0.0
    best_th = float(np.median(s))
    y_new = 1 - y  # 1 = genuinely new coral
    for th in thresholds:
        pred_new = (s < th).astype(np.int32)
        tp = int(np.sum((pred_new == 1) & (y_new == 1)))
        fp = int(np.sum((pred_new == 1) & (y_new == 0)))
        fn = int(np.sum((pred_new == 0) & (y_new == 1)))
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)

    # TPR of detecting NEW corals at <=10% false rejection of KNOWN corals
    # False rejection of known coral = known coral with score < th
    th_10fpr = float(np.percentile(pos, 10))
    tpr_10fpr = float(np.mean(neg < th_10fpr))

    return {
        "auroc": auroc,
        "best_new_f1": best_f1,
        "opt_threshold": best_th,
        "tpr_at_10fpr": tpr_10fpr,
    }


def evaluate_open_set_rejection(
    round_results: dict[str, tuple[np.ndarray, list[str], list[str]]],
    n_splits: int = 13,
    n_holdout: int = 2,
) -> dict[str, Any]:
    """Evaluate open-set / new-coral rejection by systematically holding out 2 corals from gallery.

    Across 13 cyclic leave-2-out gallery splits (every coral held out equally across all rounds),
    measures how accurately confidence thresholding flags unseen corals as 'New / Unmatched'.
    """
    y_known_all: list[int] = []
    top1_scores_all: list[float] = []
    combined_scores_all: list[float] = []

    for r_date in EVAL_ROUNDS:
        if r_date not in round_results:
            continue
        sim_mat, q_ids, g_corals = round_results[r_date]
        n_g = len(g_corals)
        for split in range(min(n_splits, n_g)):
            held_cols = {(split + k) % n_g for k in range(n_holdout)}
            keep_cols = [c for c in range(n_g) if c not in held_cols]
            kept_corals = {g_corals[c] for c in keep_cols}
            sub_sim = sim_mat[:, keep_cols]

            for i, gt_id in enumerate(q_ids):
                row_s = sub_sim[i]
                order = np.argsort(-row_s)
                s1 = float(row_s[order[0]])
                s2 = float(row_s[order[1]]) if len(order) > 1 else 0.0
                margin = s1 - s2
                is_known = 1 if gt_id in kept_corals else 0
                y_known_all.append(is_known)
                top1_scores_all.append(s1)
                combined_scores_all.append(s1 + 0.5 * margin)

    y_arr = np.array(y_known_all, dtype=np.int32)
    s_top1 = np.array(top1_scores_all, dtype=np.float64)
    s_comb = np.array(combined_scores_all, dtype=np.float64)

    res_top1 = _compute_auroc_and_f1(y_arr, s_top1)
    res_comb = _compute_auroc_and_f1(y_arr, s_comb)
    return {
        "n_trials": int(len(y_arr)),
        "n_new_trials": int(np.sum(y_arr == 0)),
        "n_known_trials": int(np.sum(y_arr == 1)),
        "top1_auroc": res_top1["auroc"],
        "top1_best_new_f1": res_top1["best_new_f1"],
        "top1_opt_threshold": res_top1["opt_threshold"],
        "top1_tpr_at_10fpr": res_top1["tpr_at_10fpr"],
        "comb_auroc": res_comb["auroc"],
        "comb_best_new_f1": res_comb["best_new_f1"],
        "comb_opt_threshold": res_comb["opt_threshold"],
        "comb_tpr_at_10fpr": res_comb["tpr_at_10fpr"],
        "known_scores": s_top1[y_arr == 1],
        "new_scores": s_top1[y_arr == 0],
    }


# ---------------------------------------------------------------------------
# 6. Custom Trained Coral-ID Classifier & Metric Learning Models
# ---------------------------------------------------------------------------


def _supcon_loss(embeddings: torch.Tensor, labels: torch.Tensor, temperature: float = 0.12) -> torch.Tensor:
    """Supervised Contrastive Loss (Khosla et al., 2020) on L2-normalized embeddings."""
    device = embeddings.device
    n = embeddings.shape[0]
    sim = (embeddings @ embeddings.T) / temperature
    # Mask self-contrast
    eye = torch.eye(n, dtype=torch.bool, device=device)
    sim = sim.masked_fill(eye, -1e9)
    pos_mask = (labels[:, None] == labels[None, :]) & (~eye)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos_count = pos_mask.sum(dim=1)
    valid = pos_count > 0
    if not valid.any():
        return torch.tensor(0.0, device=device)
    mean_log_pos = (log_prob * pos_mask.float()).sum(dim=1)[valid] / pos_count[valid].float()
    return -mean_log_pos.mean()


class CosineMetricHead(nn.Module):
    """Residual projection + CosFace/ArcFace-style cosine-margin classifier on frozen backbone features."""

    def __init__(self, in_dim: int, num_classes: int, hidden_dim: int = 256, scale: float = 16.0, margin: float = 0.18):
        super().__init__()
        self.scale = scale
        self.margin = margin
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(0.20),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, in_dim),
        )
        # Residual gate initialized small so model starts close to strong pretrained geometry
        self.res_alpha = nn.Parameter(torch.tensor(0.25))
        self.class_weight = nn.Parameter(torch.empty(num_classes, in_dim))
        nn.init.xavier_uniform_(self.class_weight)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x, p=2, dim=-1)
        delta = self.proj(x_norm)
        out = x_norm + self.res_alpha * delta
        return F.normalize(out, p=2, dim=-1)

    def forward(self, x: torch.Tensor, labels: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.embed(x)
        w = F.normalize(self.class_weight, p=2, dim=-1)
        cos = emb @ w.T
        if labels is not None:
            one_hot = F.one_hot(labels, num_classes=w.shape[0]).float()
            logits = self.scale * (cos - one_hot * self.margin)
        else:
            logits = self.scale * cos
        return logits, emb


def _seed_everything(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_and_eval_metric_head(
    df: pd.DataFrame,
    crops: np.ndarray,
    masks: np.ndarray,
    extractor: TimmFeatureExtractor,
    n_aug_per_image: int = 40,
    max_rot_deg: float = 55.0,
    allow_flips: bool = False,
    epochs: int = 45,
    lr: float = 2e-3,
    query_tta_mode: str = "small_rot5_persp",
    eval_rounds: list[str] | None = None,
    seed: int = 42,
    recency_weight_boost: bool = True,
) -> dict[str, dict[str, tuple[np.ndarray, list[str], list[str]]]]:
    """Rolling chronological training of custom CosineMetricHead on heavily augmented past rounds.

    Strictly zero leakage: for each test round `r_date`, trains ONLY on `date < r_date`.
    Returns three score dicts keyed by round date:
      - 'classifier': cosine class-prototype score from trained head
      - 'metric_emb': refined embedding cosine similarity against gallery
      - 'hybrid': 0.55 * metric_emb + 0.45 * classifier
    """
    _seed_everything(seed)
    rng = np.random.default_rng(seed)
    device = extractor.device
    rounds = eval_rounds or EVAL_ROUNDS

    # Pre-extract query/gallery multi-view embeddings once (no leakage: backbone is frozen)
    mv_embs = extractor.extract_multiview(crops, masks, tta_mode=query_tta_mode)  # (N, V, D)
    in_dim = mv_embs.shape[-1]

    # Pre-generate heavily augmented views & frozen embeddings per image ONCE so rolling folds reuse them cleanly!
    # Each image's augmentations are independent of other images -> strictly zero cross-round leakage.
    aug_embs_by_idx: dict[int, np.ndarray] = {}
    for i in range(len(df)):
        aug_imgs = [crops[i]]
        for _ in range(n_aug_per_image):
            aug_imgs.append(
                augment_coral_crop(
                    crops[i],
                    masks[i],
                    rng=rng,
                    max_rot_deg=max_rot_deg,
                    perspective_strength=0.22,
                    aspect_jitter=0.10,
                    color_jitter=True,
                    allow_flips=allow_flips,
                )
            )
        aug_embs_by_idx[i] = extractor.extract_images(aug_imgs)  # (1 + n_aug, D)

    cls_results: dict[str, tuple[np.ndarray, list[str], list[str]]] = {}
    emb_results: dict[str, tuple[np.ndarray, list[str], list[str]]] = {}
    hyb_results: dict[str, tuple[np.ndarray, list[str], list[str]]] = {}

    for r_date in rounds:
        _seed_everything(seed + int(DATE_TO_MONTHS[r_date] * 10))
        tr_idx = np.where(df["date"].values < r_date)[0]
        te_idx = np.where(df["date"].values == r_date)[0]

        corals = sorted(df.iloc[tr_idx]["coral_id"].unique().tolist())
        cid_to_idx = {c: j for j, c in enumerate(corals)}

        # Build augmented training tensors strictly from tr_idx
        x_list, y_list, w_list = [], [], []
        q_month = DATE_TO_MONTHS[r_date]
        for idx in tr_idx:
            cid = str(df.iloc[idx]["coral_id"])
            m_tr = float(df.iloc[idx]["month_idx"])
            embs_i = aug_embs_by_idx[int(idx)]
            x_list.append(embs_i)
            y_list.append(np.full(len(embs_i), cid_to_idx[cid], dtype=np.int64))
            sample_w = math.exp(-0.12 * max(0.0, q_month - m_tr)) if recency_weight_boost else 1.0
            w_list.append(np.full(len(embs_i), sample_w, dtype=np.float32))

        X_tr = torch.from_numpy(np.concatenate(x_list, axis=0)).float().to(device)
        Y_tr = torch.from_numpy(np.concatenate(y_list, axis=0)).long().to(device)
        W_tr = torch.from_numpy(np.concatenate(w_list, axis=0)).float().to(device)

        head = CosineMetricHead(in_dim=in_dim, num_classes=len(corals), hidden_dim=256, scale=16.0, margin=0.18).to(device)
        # Initialize class weights with normalized mean embeddings of each coral for stable convergence
        with torch.no_grad():
            for j in range(len(corals)):
                cls_mean = X_tr[Y_tr == j].mean(dim=0)
                head.class_weight[j].copy_(F.normalize(cls_mean, p=2, dim=0))

        opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        batch_sz = 128
        n_samples = X_tr.shape[0]
        head.train()
        for _ in range(epochs):
            perm = torch.randperm(n_samples, device=device)
            for b0 in range(0, n_samples, batch_sz):
                b_idx = perm[b0 : b0 + batch_sz]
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

        # Inference on unseen future round r_date
        head.eval()
        with torch.inference_mode():
            # Project all multi-view gallery and query embeddings through the trained metric head
            g_mv = torch.from_numpy(mv_embs[tr_idx]).float().to(device)
            q_mv = torch.from_numpy(mv_embs[te_idx]).float().to(device)

            ng, vg, d = g_mv.shape
            nq, vq, _ = q_mv.shape
            g_proj = head.embed(g_mv.reshape(-1, d)).reshape(ng, vg, d).cpu().numpy()
            q_proj_t = head.embed(q_mv.reshape(-1, d)).reshape(nq, vq, d)
            q_proj = q_proj_t.cpu().numpy()

            # Classifier cosine score across query TTA views (take max over rotation views!)
            w_cls = F.normalize(head.class_weight, p=2, dim=-1)  # (C, D)
            cos_views = torch.einsum("qvd,cd->qvc", q_proj_t, w_cls)  # (Nq, Vq, C)
            cls_scores = cos_views.max(dim=1).values.cpu().numpy()

        # Metric embedding similarity with recency-blended multi-view max matching
        g_ids = df.iloc[tr_idx]["coral_id"].tolist()
        g_months = df.iloc[tr_idx]["month_idx"].values.astype(np.float32)
        q_ids = df.iloc[te_idx]["coral_id"].tolist()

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
        hyb_scores = 0.55 * emb_scores + 0.45 * cls_scores

        cls_results[r_date] = (cls_scores, q_ids, corals)
        emb_results[r_date] = (emb_scores, q_ids, corals)
        hyb_results[r_date] = (hyb_scores, q_ids, corals)

        del head, X_tr, Y_tr, W_tr
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    return {"classifier": cls_results, "metric_emb": emb_results, "hybrid": hyb_results}


def train_and_eval_finetuned_backbone(
    df: pd.DataFrame,
    crops: np.ndarray,
    masks: np.ndarray,
    model_name: str = "vit_small_patch14_reg4_dinov2.lvd142m",
    input_size_override: int | None = 224,
    n_unfreeze_blocks: int = 2,
    n_aug_per_image: int = 16,
    max_rot_deg: float = 55.0,
    epochs: int = 12,
    batch_size: int = 32,
    backbone_lr: float = 3e-5,
    head_lr: float = 1.5e-3,
    allow_flips: bool = False,
    query_tta_mode: str = "rot8",
    eval_rounds: list[str] | None = None,
    device: str = "auto",
    seed: int = 42,
) -> tuple[dict[str, dict[str, tuple[np.ndarray, list[str], list[str]]]], float]:
    """End-to-end rolling chronological fine-tuning of last blocks of a lightweight ViT/CNN backbone.

    Strictly zero leakage: for each test round `r_date`, re-initializes fresh pretrained weights and
    fine-tunes ONLY on `date < r_date` with heavy underwater coral augmentations.
    Returns (results_dict, total_train_seconds).
    """
    import timm

    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    rounds = eval_rounds or EVAL_ROUNDS
    rng = np.random.default_rng(seed)

    create_kwargs: dict[str, Any] = {"pretrained": False, "num_classes": 0}
    if input_size_override is not None and "vit_" in model_name:
        create_kwargs["img_size"] = input_size_override
        create_kwargs["dynamic_img_size"] = True

    # Probe data config once
    probe = timm.create_model(model_name, **create_kwargs)
    data_cfg = timm.data.resolve_model_data_config(probe)
    img_size = int(input_size_override or data_cfg["input_size"][1])
    mean_t = torch.tensor(data_cfg["mean"], dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(data_cfg["std"], dtype=torch.float32).view(1, 3, 1, 1)
    embed_dim = int(probe.num_features)
    del probe

    def _to_tensor_batch(imgs: list[np.ndarray]) -> torch.Tensor:
        arr = [
            cv2.resize(im, (img_size, img_size), interpolation=cv2.INTER_AREA) if im.shape[0] != img_size else im
            for im in imgs
        ]
        t = torch.from_numpy(np.stack(arr, axis=0)).permute(0, 3, 1, 2).float() / 255.0
        return (t - mean_t) / std_t

    # Pre-generate per-image augmented RGB tensors (independent per image -> zero leakage!)
    aug_tensors_by_idx: dict[int, torch.Tensor] = {}
    for i in range(len(df)):
        imgs_i = [crops[i]]
        for _ in range(n_aug_per_image):
            imgs_i.append(
                augment_coral_crop(
                    crops[i],
                    masks[i],
                    rng=rng,
                    max_rot_deg=max_rot_deg,
                    perspective_strength=0.22,
                    aspect_jitter=0.10,
                    color_jitter=True,
                    allow_flips=allow_flips,
                )
            )
        aug_tensors_by_idx[i] = _to_tensor_batch(imgs_i)

    # Pre-generate deterministic TTA view tensors per image
    tta_tensors_by_idx: list[torch.Tensor] = [
        _to_tensor_batch(generate_tta_views(crops[i], masks[i], mode=query_tta_mode)) for i in range(len(df))
    ]

    cls_results: dict[str, tuple[np.ndarray, list[str], list[str]]] = {}
    emb_results: dict[str, tuple[np.ndarray, list[str], list[str]]] = {}
    hyb_results: dict[str, tuple[np.ndarray, list[str], list[str]]] = {}

    t_start = time.perf_counter()
    for r_date in rounds:
        _seed_everything(seed + int(DATE_TO_MONTHS[r_date] * 10))
        tr_idx = np.where(df["date"].values < r_date)[0]
        te_idx = np.where(df["date"].values == r_date)[0]
        corals = sorted(df.iloc[tr_idx]["coral_id"].unique().tolist())
        cid_to_idx = {c: j for j, c in enumerate(corals)}
        q_month = DATE_TO_MONTHS[r_date]

        ft_kwargs = dict(create_kwargs)
        ft_kwargs["pretrained"] = True
        backbone = timm.create_model(model_name, **ft_kwargs).to(device)
        # Freeze everything first, then unfreeze last N blocks + final norm
        for p in backbone.parameters():
            p.requires_grad = False
        if hasattr(backbone, "blocks"):
            for blk in list(backbone.blocks)[-n_unfreeze_blocks:]:
                for p in blk.parameters():
                    p.requires_grad = True
            if hasattr(backbone, "norm"):
                for p in backbone.norm.parameters():
                    p.requires_grad = True
        elif hasattr(backbone, "stages"):
            for stg in list(backbone.stages)[-1:]:
                for p in stg.parameters():
                    p.requires_grad = True
            if hasattr(backbone, "head"):
                for p in backbone.head.parameters():
                    p.requires_grad = True

        head = CosineMetricHead(in_dim=embed_dim, num_classes=len(corals), hidden_dim=256, scale=16.0, margin=0.18).to(device)

        X_tr = torch.cat([aug_tensors_by_idx[int(idx)] for idx in tr_idx], dim=0)
        Y_tr = torch.cat(
            [
                torch.full((aug_tensors_by_idx[int(idx)].shape[0],), cid_to_idx[str(df.iloc[idx]["coral_id"])], dtype=torch.long)
                for idx in tr_idx
            ],
            dim=0,
        )

        # Warm-start class prototypes using initial backbone features
        backbone.eval()
        with torch.inference_mode():
            init_feats = []
            for b0 in range(0, X_tr.shape[0], batch_size):
                fb = F.normalize(backbone(X_tr[b0 : b0 + batch_size].to(device)).float(), p=2, dim=-1)
                init_feats.append(fb.cpu())
            init_all = torch.cat(init_feats, dim=0)
            for j in range(len(corals)):
                cls_m = F.normalize(init_all[Y_tr == j].mean(dim=0), p=2, dim=0)
                head.class_weight[j].copy_(cls_m.to(device))

        opt = torch.optim.AdamW(
            [
                {"params": [p for p in backbone.parameters() if p.requires_grad], "lr": backbone_lr, "weight_decay": 1e-2},
                {"params": head.parameters(), "lr": head_lr, "weight_decay": 2e-2},
            ]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        n_samples = X_tr.shape[0]
        for _ in range(epochs):
            backbone.train()
            head.train()
            perm = torch.randperm(n_samples)
            for b0 in range(0, n_samples, batch_size):
                b_idx = perm[b0 : b0 + batch_size]
                xb = X_tr[b_idx].to(device)
                yb = Y_tr[b_idx].to(device)
                feats = backbone(xb)
                logits, emb = head(feats, labels=yb)
                loss = F.cross_entropy(logits, yb, label_smoothing=0.06) + 0.35 * _supcon_loss(emb, yb, temperature=0.12)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(backbone.parameters(), 2.0)
                opt.step()
            sched.step()

        # Evaluate on unseen future round r_date
        backbone.eval()
        head.eval()

        @torch.inference_mode()
        def _extract_indices(idxs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            embs_out = []
            cls_out = []
            w_cls = F.normalize(head.class_weight, p=2, dim=-1)
            for i in idxs:
                vt = tta_tensors_by_idx[int(i)].to(device)
                fb = backbone(vt)
                eb = head.embed(fb)  # (V, D)
                cs = (eb @ w_cls.T).max(dim=0).values  # (C,)
                embs_out.append(eb.cpu().numpy())
                cls_out.append(cs.cpu().numpy())
            return np.stack(embs_out, axis=0), np.stack(cls_out, axis=0)

        g_proj, _ = _extract_indices(tr_idx)
        q_proj, cls_scores = _extract_indices(te_idx)

        g_ids = df.iloc[tr_idx]["coral_id"].tolist()
        g_months = df.iloc[tr_idx]["month_idx"].values.astype(np.float32)
        q_ids = df.iloc[te_idx]["coral_id"].tolist()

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
        hyb_scores = 0.55 * emb_scores + 0.45 * cls_scores

        cls_results[r_date] = (cls_scores, q_ids, corals)
        emb_results[r_date] = (emb_scores, q_ids, corals)
        hyb_results[r_date] = (hyb_scores, q_ids, corals)

        del backbone, head, opt, X_tr, Y_tr
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    total_sec = time.perf_counter() - t_start
    return {"classifier": cls_results, "metric_emb": emb_results, "hybrid": hyb_results}, total_sec


# ---------------------------------------------------------------------------
# 7. Convenience Runner for Zero-Shot / Multi-View / Post-Processed Pipelines
# ---------------------------------------------------------------------------


def pairwise_patch_chamfer_similarity(
    q_tokens_list: list[np.ndarray],
    g_tokens_list: list[np.ndarray],
    top_frac: float = 0.50,
) -> np.ndarray:
    """Symmetric top-fraction Chamfer similarity on foreground coral patch tokens.

    For each query foreground patch, finds its best matching gallery foreground patch (and vice versa),
    then averages the top `top_frac` strongest part correspondences (ignores newly grown tips!).
    """
    nq, ng = len(q_tokens_list), len(g_tokens_list)
    sim = np.zeros((nq, ng), dtype=np.float32)
    for i in range(nq):
        qt = q_tokens_list[i]
        for j in range(ng):
            gt = g_tokens_list[j]
            m = qt @ gt.T  # (Pq, Pg)
            q2g = m.max(axis=1)
            g2q = m.max(axis=0)
            kq = max(1, int(round(len(q2g) * top_frac)))
            kg = max(1, int(round(len(g2q) * top_frac)))
            s_q2g = float(np.partition(q2g, -kq)[-kq:].mean())
            s_g2q = float(np.partition(g2q, -kg)[-kg:].mean())
            sim[i, j] = 0.5 * (s_q2g + s_g2q)
    return sim


def evaluate_patch_token_pipeline(
    df: pd.DataFrame,
    patch_tokens: list[np.ndarray],
    method_name: str,
    top_frac: float = 0.50,
    agg: Literal["mean", "max", "latest", "recency_weighted", "recency_blend"] = "recency_blend",
    recency_decay: float = 0.20,
    area_weight: float = 0.0,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, tuple[np.ndarray, list[str], list[str]]]]:
    """Run strict chronological evaluation using foreground dense patch-token Chamfer similarity."""
    # Precompute full (N, N) symmetric patch similarity matrix (each entry depends only on pair i, j)
    full_sim = pairwise_patch_chamfer_similarity(patch_tokens, patch_tokens, top_frac=top_frac)
    round_results: dict[str, tuple[np.ndarray, list[str], list[str]]] = {}
    for r_date in EVAL_ROUNDS:
        tr_idx = np.where(df["date"].values < r_date)[0]
        te_idx = np.where(df["date"].values == r_date)[0]
        g_ids = df.iloc[tr_idx]["coral_id"].tolist()
        g_months = df.iloc[tr_idx]["month_idx"].values.astype(np.float32)
        g_areas = df.iloc[tr_idx]["pred_area_cm2"].values.astype(np.float32)
        q_ids = df.iloc[te_idx]["coral_id"].tolist()
        q_areas = df.iloc[te_idx]["pred_area_cm2"].values.astype(np.float32)
        q_month = DATE_TO_MONTHS[r_date]
        corals = sorted(set(g_ids))
        sim_qg = full_sim[np.ix_(te_idx, tr_idx)]

        ids_arr = np.array(g_ids)
        scores = np.zeros((len(te_idx), len(corals)), dtype=np.float32)
        for j, cid in enumerate(corals):
            idx = np.where(ids_arr == cid)[0]
            sub = sim_qg[:, idx]
            months = g_months[idx]
            latest_col = int(np.argmax(months))
            if agg == "mean":
                scores[:, j] = sub.mean(axis=1)
            elif agg == "max":
                scores[:, j] = sub.max(axis=1)
            elif agg == "latest":
                scores[:, j] = sub[:, latest_col]
            elif agg == "recency_weighted":
                dt = np.maximum(0.0, q_month - months)
                w = np.exp(-recency_decay * dt)
                scores[:, j] = sub @ (w / (w.sum() + 1e-8))
            elif agg == "recency_blend":
                dt = np.maximum(0.0, q_month - months)
                w = np.exp(-recency_decay * dt)
                rec_avg = sub @ (w / (w.sum() + 1e-8))
                scores[:, j] = 0.45 * sub[:, latest_col] + 0.35 * sub.max(axis=1) + 0.20 * rec_avg
        if area_weight > 0.0:
            prior = compute_area_prior_matrix(q_areas, q_month, g_ids, g_months, g_areas, corals)
            scores = scores + float(area_weight) * prior
        round_results[r_date] = (scores, q_ids, corals)

    summary, details_df = evaluate_chronological_scores(round_results, method_name=method_name)
    return summary, details_df, round_results


def evaluate_embedding_pipeline(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    method_name: str,
    view_mode: Literal["max", "mean", "top2_mean"] = "max",
    agg: Literal["mean", "max", "latest", "recency_weighted", "recency_blend"] = "mean",
    recency_decay: float = 0.20,
    area_weight: float = 0.0,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, tuple[np.ndarray, list[str], list[str]]]]:
    """Run strict chronological forward evaluation on pre-extracted embeddings."""
    round_results: dict[str, tuple[np.ndarray, list[str], list[str]]] = {}
    for r_date in EVAL_ROUNDS:
        tr_idx = np.where(df["date"].values < r_date)[0]
        te_idx = np.where(df["date"].values == r_date)[0]

        g_ids = df.iloc[tr_idx]["coral_id"].tolist()
        g_months = df.iloc[tr_idx]["month_idx"].values.astype(np.float32)
        g_areas = df.iloc[tr_idx]["pred_area_cm2"].values.astype(np.float32)
        q_ids = df.iloc[te_idx]["coral_id"].tolist()
        q_areas = df.iloc[te_idx]["pred_area_cm2"].values.astype(np.float32)
        q_month = DATE_TO_MONTHS[r_date]

        sim_mat, corals = score_gallery_query(
            q_embs=embeddings[te_idx],
            g_embs=embeddings[tr_idx],
            gallery_ids=g_ids,
            gallery_months=g_months,
            query_month=q_month,
            view_mode=view_mode,
            agg=agg,
            recency_decay=recency_decay,
            query_areas=q_areas,
            gallery_areas=g_areas,
            area_weight=area_weight,
        )
        round_results[r_date] = (sim_mat, q_ids, corals)

    summary, details_df = evaluate_chronological_scores(round_results, method_name=method_name)
    return summary, details_df, round_results


def blend_round_results(
    results_a: dict[str, tuple[np.ndarray, list[str], list[str]]],
    results_b: dict[str, tuple[np.ndarray, list[str], list[str]]],
    weight_a: float = 0.5,
    df: pd.DataFrame | None = None,
    area_weight: float = 0.0,
) -> dict[str, tuple[np.ndarray, list[str], list[str]]]:
    """Blend two round-level similarity dicts (optionally adding the offline biological area prior)."""
    out: dict[str, tuple[np.ndarray, list[str], list[str]]] = {}
    for r_date in EVAL_ROUNDS:
        if r_date not in results_a or r_date not in results_b:
            continue
        sa, q_ids, corals = results_a[r_date]
        sb, _, _ = results_b[r_date]
        blended = float(weight_a) * sa + (1.0 - float(weight_a)) * sb
        if area_weight > 0.0 and df is not None:
            tr_idx = np.where(df["date"].values < r_date)[0]
            te_idx = np.where(df["date"].values == r_date)[0]
            prior = compute_area_prior_matrix(
                query_areas=df.iloc[te_idx]["pred_area_cm2"].values.astype(np.float32),
                query_month=DATE_TO_MONTHS[r_date],
                gallery_ids=df.iloc[tr_idx]["coral_id"].tolist(),
                gallery_months=df.iloc[tr_idx]["month_idx"].values.astype(np.float32),
                gallery_areas=df.iloc[tr_idx]["pred_area_cm2"].values.astype(np.float32),
                unique_corals=corals,
            )
            blended = blended + float(area_weight) * prior
        out[r_date] = (blended, q_ids, corals)
    return out
