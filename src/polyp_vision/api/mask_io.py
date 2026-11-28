"""EXIF-safe image loading, mask PNG persistence, polygon+hole extraction, and crop generation."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from polyp_vision.dataset import load_image_bgr
from polyp_vision.reid import make_masked_crop

# Deep Ocean Navy (#050C16) matching Match Review / Review dark frames (BGR: (22, 12, 5))
UI_NAVY_RGB: tuple[int, int, int] = (5, 12, 22)
UI_NAVY_BGR: tuple[int, int, int] = (22, 12, 5)


def save_binary_mask(mask: np.ndarray, path: Path | str) -> Path:
    """Persist a full-resolution binary boolean/uint8 mask as a lossless 8-bit PNG."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    u8 = (mask.astype(np.uint8) > 0).astype(np.uint8) * 255
    ok = cv2.imwrite(str(out), u8)
    if not ok:
        raise OSError(f"Failed to write mask PNG to {out}")
    return out


def load_binary_mask(path: Path | str) -> np.ndarray:
    """Load a persisted binary mask PNG as a boolean (H, W) array."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read mask PNG: {path}")
    return img > 127


def mask_to_polygons(
    mask: np.ndarray,
    epsilon_frac: float = 0.00055,
    min_area: float = 16.0,
    max_epsilon_px: float = 1.2,
    max_points: int = 580,
) -> dict[str, list[list[list[float]]]]:
    """Extract outer exterior contours and interior branch-gap hole contours via RETR_CCOMP.

    Uses a tight Douglas–Peucker tolerance (``0.00055 * perimeter``, clamped ``<= 1.2px``) so coral
    branch tips render smoothly while capping vertices below 600 pts/contour. Coordinates are
    returned in native image pixel space ``[[x, y], ...]`` matching ``load_image_bgr()`` 1:1.
    """
    u8 = (mask.astype(np.uint8) > 0).astype(np.uint8) * 255
    contours, hierarchy = cv2.findContours(u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    outer: list[list[list[float]]] = []
    holes: list[list[list[float]]] = []

    if hierarchy is None or len(contours) == 0:
        return {"outer": outer, "holes": holes}

    hier = hierarchy[0]
    for idx, cnt in enumerate(contours):
        area = float(cv2.contourArea(cnt))
        if area < min_area:
            continue
        perim = float(cv2.arcLength(cnt, True))
        eps = min(max_epsilon_px, max(0.35, epsilon_frac * perim))
        approx = cv2.approxPolyDP(cnt, eps, True)
        # Keep contour point counts lightweight (<600 pts/contour) on extreme masks
        step = 0
        while len(approx) > max_points and step < 5:
            eps *= 1.4
            approx = cv2.approxPolyDP(cnt, eps, True)
            step += 1
        pts_arr = approx if len(approx) >= 3 else cnt
        if len(pts_arr) < 3:
            continue
        poly = [[round(float(p[0][0]), 1), round(float(p[0][1]), 1)] for p in pts_arr]
        parent_idx = int(hier[idx][3])
        if parent_idx == -1:
            outer.append(poly)
        else:
            holes.append(poly)

    return {"outer": outer, "holes": holes}


def save_masked_crop(
    bgr: np.ndarray,
    mask: np.ndarray,
    path: Path | str,
    size: int = 384,
    jpeg_quality: int = 88,
) -> Path:
    """Generate and persist a 384x384 neutral-gray masked coral crop JPEG (zero EXIF).

    Strictly preserves neutral gray ``(128, 128, 128)`` background for DINOv2-S Re-ID accuracy.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    crop_rgb, _ = make_masked_crop(rgb, mask, size=size, pad_frac=0.10, bg_value=128)
    Image.fromarray(crop_rgb).save(out, format="JPEG", quality=jpeg_quality, optimize=True)
    return out


def make_ui_masked_crop(
    bgr: np.ndarray,
    mask: np.ndarray,
    *,
    size: int = 384,
    pad_frac: float = 0.08,
    bg_rgb: tuple[int, int, int] = UI_NAVY_RGB,
) -> np.ndarray:
    """Composite masked coral onto Deep Ocean Navy (#050C16) with 1px soft anti-aliased edges.

    Returns a ``(size, size, 3)`` uint8 RGB image suitable for seamless dark-mode UI display.
    """
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if mask.shape[:2] != rgb.shape[:2]:
        mask_u8 = (
            cv2.resize(
                (mask.astype(np.uint8) > 0).astype(np.uint8) * 255,
                (rgb.shape[1], rgb.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            > 127
        ).astype(np.uint8) * 255
    else:
        mask_u8 = (mask.astype(np.uint8) > 0).astype(np.uint8) * 255

    bg_arr = np.array(bg_rgb, dtype=np.uint8)
    x1, y1, bw, bh = cv2.boundingRect(mask_u8)
    if bw == 0 or bh == 0:
        h, w = rgb.shape[:2]
        scale = size / float(max(h, w))
        nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.broadcast_to(bg_arr, (size, size, 3)).copy()
        y0 = (size - nh) // 2
        x0 = (size - nw) // 2
        canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
        return canvas

    x2 = x1 + bw
    y2 = y1 + bh
    side = max(bw, bh)
    pad = int(round(side * pad_frac))
    full_side = side + 2 * pad

    roi_rgb = rgb[y1:y2, x1:x2]
    roi_m = mask_u8[y1:y2, x1:x2]

    # Soft 1px anti-aliased edge feathering to blend cleanly into Deep Ocean Navy with zero halo
    alpha = cv2.GaussianBlur(roi_m.astype(np.float32) * (1.0 / 255.0), (3, 3), 0.6)[..., None]
    bg_f = bg_arr.astype(np.float32).reshape(1, 1, 3)
    comp = np.clip(roi_rgb.astype(np.float32) * alpha + bg_f * (1.0 - alpha), 0.0, 255.0).astype(np.uint8)

    canvas = np.broadcast_to(bg_arr, (full_side, full_side, 3)).copy()
    oy = (full_side - bh) // 2
    ox = (full_side - bw) // 2
    canvas[oy : oy + bh, ox : ox + bw] = comp

    interp = cv2.INTER_AREA if full_side > size else cv2.INTER_LINEAR
    return cv2.resize(canvas, (size, size), interpolation=interp)


def save_ui_masked_crop(
    bgr: np.ndarray,
    mask: np.ndarray,
    path: Path | str,
    *,
    size: int = 384,
    pad_frac: float = 0.08,
    bg_rgb: tuple[int, int, int] = UI_NAVY_RGB,
    jpeg_quality: int = 90,
) -> Path:
    """Persist a 384x384 Deep Ocean Navy (#050C16) UI masked coral crop JPEG (zero EXIF)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    crop_rgb = make_ui_masked_crop(bgr, mask, size=size, pad_frac=pad_frac, bg_rgb=bg_rgb)
    Image.fromarray(crop_rgb).save(out, format="JPEG", quality=jpeg_quality, optimize=True)
    return out


def make_ui_masked_crop_rgba(
    bgr: np.ndarray,
    mask: np.ndarray,
    *,
    size: int = 384,
    pad_frac: float = 0.05,
) -> np.ndarray:
    """Create a tight transparent RGBA coral cutout with 1px anti-aliased alpha edges.

    Automatically tight-crops to the foreground segmentation bounding box (eliminating dead
    vertical letterboxing on landscape corals so fragments fill the Match Review well at high
    comparable scale) and uses premultiplied-alpha downsampling + matched Gaussian feathering
    so semi-transparent branch edges have zero white-slate or dark halo artifacts.
    """
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if mask.shape[:2] != rgb.shape[:2]:
        mask_u8 = (
            cv2.resize(
                (mask.astype(np.uint8) > 0).astype(np.uint8) * 255,
                (rgb.shape[1], rgb.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            > 127
        ).astype(np.uint8) * 255
    else:
        mask_u8 = (mask.astype(np.uint8) > 0).astype(np.uint8) * 255

    ys, xs = np.where(mask_u8 > 127)
    if len(xs) == 0 or len(ys) == 0:
        h, w = rgb.shape[:2]
        scale = size / float(max(h, w))
        nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        rgba = np.zeros((size, size, 4), dtype=np.uint8)
        y0 = (size - nh) // 2
        x0 = (size - nw) // 2
        rgba[y0 : y0 + nh, x0 : x0 + nw, :3] = resized
        rgba[y0 : y0 + nh, x0 : x0 + nw, 3] = 255
        return rgba

    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    bw = x2 - x1
    bh = y2 - y1

    # Keep UI margin tight (~5% per side) so coral branches fill ~85-91% of the preview frame
    eff_pad = min(max(float(pad_frac), 0.03), 0.05)
    pad = max(2, int(round(max(bw, bh) * eff_pad)))

    # Landscape corals (bw > 1.10 * bh) keep a tight landscape aspect ratio (zero dead vertical bands
    # when rendered via object-contain in wide Match Review wells); near-square/tall corals stay square.
    if bw > int(round(bh * 1.10)):
        canvas_w = bw + 2 * pad
        canvas_h = bh + 2 * pad
        scale = size / float(max(canvas_w, canvas_h))
        out_w = max(1, int(round(canvas_w * scale)))
        out_h = max(1, int(round(canvas_h * scale)))
    else:
        full_side = max(bw, bh) + 2 * pad
        canvas_w = full_side
        canvas_h = full_side
        out_w = size
        out_h = size

    roi_rgb = rgb[y1:y2, x1:x2].astype(np.float32)
    roi_a = (mask_u8[y1:y2, x1:x2] > 127).astype(np.float32)

    # Premultiply RGB by binary mask so background slate pixels never bleed into edges during resize
    premul_canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    alpha_canvas = np.zeros((canvas_h, canvas_w), dtype=np.float32)
    oy = (canvas_h - bh) // 2
    ox = (canvas_w - bw) // 2
    premul_canvas[oy : oy + bh, ox : ox + bw] = roi_rgb * roi_a[..., None]
    alpha_canvas[oy : oy + bh, ox : ox + bw] = roi_a

    interp = cv2.INTER_AREA if max(canvas_w, canvas_h) > size else cv2.INTER_LINEAR
    premul_s = cv2.resize(premul_canvas, (out_w, out_h), interpolation=interp)
    alpha_s = cv2.resize(alpha_canvas, (out_w, out_h), interpolation=interp)

    # Subtle 1px anti-aliased edge feathering applied identically to premultiplied RGB & alpha
    premul_blur = cv2.GaussianBlur(premul_s, (3, 3), 0.55)
    alpha_blur = cv2.GaussianBlur(alpha_s, (3, 3), 0.55)

    # Keep opaque interior crisp while softening only boundary pixels
    interior = alpha_s >= 0.99
    alpha_out = np.where(interior, 1.0, alpha_blur)
    premul_out = np.where(interior[..., None], premul_s, premul_blur)

    # Suppress negligible fringe so background is strictly alpha == 0
    visible = alpha_out >= 0.03
    safe_a = np.where(visible, np.maximum(alpha_out, 1e-4), 1.0)[..., None]
    rgb_straight = np.where(visible[..., None], np.clip(premul_out / safe_a, 0.0, 255.0), 0.0)
    alpha_u8 = np.where(visible, np.clip(np.round(alpha_out * 255.0), 0.0, 255.0), 0.0).astype(np.uint8)

    rgba = np.empty((out_h, out_w, 4), dtype=np.uint8)
    rgba[:, :, :3] = rgb_straight.astype(np.uint8)
    rgba[:, :, 3] = alpha_u8
    return rgba


def save_ui_masked_crop_rgba(
    bgr: np.ndarray,
    mask: np.ndarray,
    path: Path | str,
    *,
    size: int = 384,
    pad_frac: float = 0.05,
) -> Path:
    """Persist a tight transparent RGBA PNG coral cutout (zero EXIF)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    crop_rgba = make_ui_masked_crop_rgba(bgr, mask, size=size, pad_frac=pad_frac)
    Image.fromarray(crop_rgba, mode="RGBA").save(out, format="PNG", compress_level=3)
    return out


def encode_preview_jpeg(
    source: Path | str | np.ndarray,
    max_side: int = 1440,
    jpeg_quality: int = 86,
) -> tuple[bytes, int, int]:
    """Load raw photo via EXIF-ignoring ``load_image_bgr`` and encode an EXIF-stripped JPEG preview.

    Returns ``(jpeg_bytes, width, height)`` where aspect ratio matches native mask coordinates 1:1.
    """
    bgr = source if isinstance(source, np.ndarray) else load_image_bgr(source)
    h, w = bgr.shape[:2]
    if max_side > 0 and max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        bgr = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    out_h, out_w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    return buf.getvalue(), out_w, out_h


def persist_measurement_artifacts(
    measurement_id: int,
    bgr: np.ndarray,
    mask: np.ndarray,
    masks_dir: Path,
    crops_dir: Path,
    ruler_mask: np.ndarray | None = None,
    save_auto_copy: bool = True,
) -> dict[str, Any]:
    """Persist binary masks, neutral-gray 384x384 crop JPEG, and outer+hole polygons."""
    mask_path = save_binary_mask(mask, masks_dir / f"{measurement_id}_mask.png")
    auto_mask_path: Path | None = None
    if save_auto_copy:
        auto_mask_path = save_binary_mask(mask, masks_dir / f"{measurement_id}_auto_mask.png")

    ruler_mask_path: Path | None = None
    if ruler_mask is not None and np.any(ruler_mask):
        ruler_mask_path = save_binary_mask(ruler_mask, masks_dir / f"{measurement_id}_ruler_mask.png")

    crop_path = save_masked_crop(bgr, mask, crops_dir / f"{measurement_id}_crop.jpg", size=384)
    polygons = mask_to_polygons(mask)

    return {
        "mask_path": str(mask_path),
        "auto_mask_path": str(auto_mask_path) if auto_mask_path is not None else None,
        "ruler_mask_path": str(ruler_mask_path) if ruler_mask_path is not None else None,
        "crop_path": str(crop_path),
        "polygons": polygons,
    }
