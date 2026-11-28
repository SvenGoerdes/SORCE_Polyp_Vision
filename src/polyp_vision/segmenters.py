"""Lightweight local and MPS-accelerated coral segmentation models."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class SegmentationResult:
    model_name: str
    mask: np.ndarray  # bool (H, W)
    bbox: tuple[int, int, int, int] | None  # (x1, y1, x2, y2)
    area_px: int
    inference_ms: float
    device: str
    confidence: float = 1.0
    notes: str = ""


def _keep_primary_coral_component(
    mask: np.ndarray,
    exclude_mask: np.ndarray | None = None,
    min_area_frac: float = 0.004,
) -> np.ndarray:
    """Post-process a candidate foreground mask to isolate the central coral fragment.

    Removes ruler pixels, tiny specks, and border-touching background reef fragments
    while PRESERVING interior holes between coral branches (critical for accurate planar area!).
    """
    H, W = mask.shape
    clean = mask.astype(bool).copy()
    if exclude_mask is not None:
        # Dilate exclusion slightly to avoid black ruler edge halos
        ex = cv2.dilate(exclude_mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        clean[ex] = False

    u8 = clean.astype(np.uint8) * 255
    # Mild morphological open removes thin fishing line / algae threads (3-5 px wide at 1000px)
    k = max(3, int(round(min(H, W) * 0.004)) | 1)
    u8 = cv2.morphologyEx(u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(u8, connectivity=8)
    if num_labels <= 1:
        return np.zeros((H, W), dtype=bool)

    cx0, cy0 = W * 0.5, H * 0.5
    best_lbl = -1
    best_score = -1.0
    img_area = float(H * W)

    for lbl in range(1, num_labels):
        x, y, bw, bh, area = stats[lbl]
        if area < min_area_frac * img_area:
            continue
        cx, cy = centroids[lbl]
        # Penalize components glued tightly to image borders (background reef edges / fingers)
        touches_border = (x <= 2) or (y <= 2) or (x + bw >= W - 2) or (y + bh >= H - 2)
        dist = np.hypot((cx - cx0) / W, (cy - cy0) / H)
        border_pen = 0.35 if (touches_border and dist > 0.22) else 1.0
        # Prefer large, centrally located component
        score = (area / img_area) * np.exp(-3.5 * dist) * border_pen
        if score > best_score:
            best_score = score
            best_lbl = lbl

    if best_lbl < 0:
        return np.zeros((H, W), dtype=bool)
    return labels == best_lbl


def _mask_to_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def _fill_small_polyp_holes(mask: np.ndarray, max_hole_frac: float = 0.0018) -> np.ndarray:
    """Fill tiny interior bright polyp pinholes while preserving real gaps between coral branches."""
    H, W = mask.shape
    max_hole_px = int(max_hole_frac * H * W)
    inv = (~mask).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    out = mask.copy()
    for lbl in range(1, num_labels):
        x, y, bw, bh, area = stats[lbl]
        touches_border = (x == 0) or (y == 0) or (x + bw == W) or (y + bh == H)
        if not touches_border and area <= max_hole_px:
            out[labels == lbl] = True
    return out


class OpenCVCoralSegmenter:
    """Zero-dependency classical CV baseline (0 MB, <50 ms on basic Windows CPU).

    Exploits the color contrast between live/dead coral tissue and the white underwater
    slate or white gloved hand, while rejecting blue ruler ticks, dark tank bangers,
    and outer background reef edges.
    """

    name = "opencv_lab_baseline"

    def __init__(self, work_width: int = 1000):
        self.work_width = work_width

    def segment(self, bgr: np.ndarray, exclude_mask: np.ndarray | None = None) -> SegmentationResult:
        t0 = time.perf_counter()
        H, W = bgr.shape[:2]
        scale = self.work_width / float(W) if W > self.work_width else 1.0
        img = cv2.resize(bgr, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA) if scale != 1.0 else bgr
        h, w = img.shape[:2]

        ex_small = None
        if exclude_mask is not None:
            ex_small = cv2.resize(exclude_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0

        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        b, g, r = cv2.split(img.astype(np.float32))
        L, A, B_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

        # Restrict blue-tick rejection strictly to the top/bottom ruler strips so blue-grey coral tips aren't erased!
        ruler_zone = np.zeros((h, w), dtype=bool)
        ruler_zone[: int(0.18 * h), :] = True
        ruler_zone[int(0.82 * h) :, :] = True
        is_blue_tick = ruler_zone & (b - r > 22.0) & (b > 65.0) & (r < 175.0)

        # Estimate white background lightness dynamically from bright neutral/cool pixels (slate / glove)
        neutral = (B_ch < 134.0) & (np.abs(A - 128.0) < 14.0) & (L > 110.0)
        bg_L = float(np.percentile(L[neutral], 55)) if np.sum(neutral) > 500 else 185.0

        # Coral criteria: noticeably darker than white slate/glove OR warmer yellow-brown than slate
        warmth = B_ch - 128.0
        is_coral = ((L < bg_L - 30.0) | (warmth > 8.0)) & (~is_blue_tick)

        coral_small = _keep_primary_coral_component(is_coral, exclude_mask=ex_small)
        # Close tiny polyp pinholes while preserving real inter-branch holes!
        coral_small = _fill_small_polyp_holes(coral_small, max_hole_frac=0.0020)

        mask_full = (
            cv2.resize(coral_small.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
            if scale != 1.0
            else coral_small
        )
        ms = (time.perf_counter() - t0) * 1000.0
        return SegmentationResult(
            model_name=self.name,
            mask=mask_full,
            bbox=_mask_to_bbox(mask_full),
            area_px=int(mask_full.sum()),
            inference_ms=ms,
            device="cpu",
        )


class RembgSalientSegmenter:
    """ONNX Runtime salient object matting (birefnet-general-lite / isnet-general-use / u2net).

    Runs cleanly on basic Windows office laptops (CPU ONNX) and preserves crisp coral branch
    boundaries and interior holes.
    """

    def __init__(self, model_name: str = "birefnet-general-lite", work_width: int = 1024):
        import os
        from pathlib import Path
        from rembg import new_session

        rembg_dir = Path("models/rembg").resolve()
        rembg_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("U2NET_HOME", str(rembg_dir))
        self.rembg_model = model_name
        self.name = f"rembg_{model_name.replace('-', '_')}"
        self.work_width = work_width
        self.session = new_session(model_name, providers=["CPUExecutionProvider"])

    def segment(self, bgr: np.ndarray, exclude_mask: np.ndarray | None = None) -> SegmentationResult:
        from PIL import Image
        from rembg import remove

        t0 = time.perf_counter()
        H, W = bgr.shape[:2]
        scale = self.work_width / float(W) if W > self.work_width else 1.0
        img = cv2.resize(bgr, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA) if scale != 1.0 else bgr
        h, w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        alpha = np.array(remove(pil_img, session=self.session, only_mask=True))
        fg = alpha > 127

        ex_small = None
        if exclude_mask is not None:
            ex_small = cv2.resize(exclude_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0

        # Also suppress bright white gloved hand pixels if salient matting accidentally grabs hand + coral
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        b, g, r = cv2.split(img.astype(np.float32))
        white_glove_or_slate = (hsv[:, :, 2] > 175) & (hsv[:, :, 1] < 48) & ((r - b) < 6)
        fg = fg & (~white_glove_or_slate)

        coral_small = _keep_primary_coral_component(fg, exclude_mask=ex_small)
        coral_small = _fill_small_polyp_holes(coral_small, max_hole_frac=0.0015)
        mask_full = (
            cv2.resize(coral_small.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
            if scale != 1.0
            else coral_small
        )
        ms = (time.perf_counter() - t0) * 1000.0
        return SegmentationResult(
            model_name=self.name,
            mask=mask_full,
            bbox=_mask_to_bbox(mask_full),
            area_px=int(mask_full.sum()),
            inference_ms=ms,
            device="cpu_onnx",
        )


class FastSAMCoralSegmenter:
    """Ultralytics FastSAM-s (22.7 MB CNN) — ultra-fast local segmentation on basic Windows CPUs."""

    def __init__(self, weights: str = "models/FastSAM-s.pt", device: str = "cpu", imgsz: int = 640):
        from ultralytics import FastSAM

        self.weights = weights
        self.device = device
        self.imgsz = imgsz
        self.name = f"fastsam_s_{device}"
        self.model = FastSAM(weights)

    def segment(self, bgr: np.ndarray, exclude_mask: np.ndarray | None = None) -> SegmentationResult:
        t0 = time.perf_counter()
        H, W = bgr.shape[:2]
        res = self.model.predict(bgr, imgsz=self.imgsz, conf=0.35, iou=0.85, device=self.device, verbose=False)[0]
        if res.masks is None or len(res.masks.data) == 0:
            ms = (time.perf_counter() - t0) * 1000.0
            return SegmentationResult(self.name, np.zeros((H, W), dtype=bool), None, 0, ms, self.device, 0.0)

        masks_np = res.masks.data.cpu().numpy()
        mh, mw = masks_np.shape[1], masks_np.shape[2]
        img_s = cv2.resize(bgr, (mw, mh), interpolation=cv2.INTER_AREA)
        lab_s = cv2.cvtColor(img_s, cv2.COLOR_BGR2LAB).astype(np.float32)

        best_m = None
        best_score = -1.0
        for m in masks_np:
            mb = m > 0.5
            frac = float(mb.mean())
            if frac < 0.015 or frac > 0.65:
                continue
            ys, xs = np.where(mb)
            # Reject white slate / bright white glove masks (high mean L, cool B)
            mean_L = float(lab_s[:, :, 0][mb].mean())
            mean_B = float(lab_s[:, :, 2][mb].mean())
            if mean_L > 165.0 and mean_B < 132.0:
                continue
            dist = np.hypot(xs.mean() / mw - 0.5, ys.mean() / mh - 0.5)
            # Prefer central, non-white, moderately large coral fragment mask
            coral_color_bonus = 1.0 + max(0.0, (mean_B - 125.0) / 15.0) + max(0.0, (145.0 - mean_L) / 60.0)
            score = frac * np.exp(-3.2 * dist) * coral_color_bonus
            if score > best_score:
                best_score = score
                best_m = mb

        if best_m is None:
            ms = (time.perf_counter() - t0) * 1000.0
            return SegmentationResult(self.name, np.zeros((H, W), dtype=bool), None, 0, ms, self.device, 0.0)

        ex_s = cv2.resize(exclude_mask.astype(np.uint8), (mw, mh), interpolation=cv2.INTER_NEAREST) > 0 if exclude_mask is not None else None
        best_m = _keep_primary_coral_component(best_m, exclude_mask=ex_s)
        mask_full = cv2.resize(best_m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        ms = (time.perf_counter() - t0) * 1000.0
        return SegmentationResult(
            model_name=self.name,
            mask=mask_full,
            bbox=_mask_to_bbox(mask_full),
            area_px=int(mask_full.sum()),
            inference_ms=ms,
            device=self.device,
        )


class YOLOECoralSegmenter:
    """Ultralytics YOLOE open-vocabulary lightweight segmentation (~26.5 MB).

    Text-prompted zero-shot segmentation — runs on CPU or Apple MPS.
    """

    def __init__(
        self,
        weights: str = "models/yoloe-11s-seg.pt",
        prompts: list[str] | None = None,
        device: str = "auto",
        imgsz: int = 640,
    ):
        import torch
        from ultralytics import YOLOE

        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.weights = weights
        self.device = device
        self.imgsz = imgsz
        self.name = f"yoloe_11s_seg_{device}"
        self.prompts = prompts or [
            "coral",
            "coral fragment",
            "sea coral",
            "branching coral",
            "reef",
            "sea sponge",
        ]
        self.model = YOLOE(weights)
        self.model.set_classes(self.prompts, self.model.get_text_pe(self.prompts))

    def segment(self, bgr: np.ndarray, exclude_mask: np.ndarray | None = None) -> SegmentationResult:
        t0 = time.perf_counter()
        H, W = bgr.shape[:2]
        res = self.model.predict(
            bgr,
            imgsz=self.imgsz,
            conf=0.01,
            device=self.device,
            verbose=False,
        )[0]

        if res.masks is None or len(res.masks.data) == 0:
            ms = (time.perf_counter() - t0) * 1000.0
            return SegmentationResult(
                model_name=self.name,
                mask=np.zeros((H, W), dtype=bool),
                bbox=None,
                area_px=0,
                inference_ms=ms,
                device=self.device,
                confidence=0.0,
                notes="No detection",
            )

        # Pick the most central, confident mask that isn't the whole image (>75%)
        masks_np = res.masks.data.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        mh, mw = masks_np.shape[1], masks_np.shape[2]
        best_i = -1
        best_score = -1.0
        for i in range(len(masks_np)):
            m = masks_np[i] > 0.5
            frac = float(m.mean())
            if frac < 0.005 or frac > 0.72:
                continue
            ys, xs = np.where(m)
            dist = np.hypot(xs.mean() / mw - 0.5, ys.mean() / mh - 0.5)
            score = float(confs[i]) * np.exp(-2.5 * dist)
            if score > best_score:
                best_score = score
                best_i = i

        if best_i < 0:
            best_i = int(np.argmax(confs))

        m_small = masks_np[best_i] > 0.5
        mask_full = cv2.resize(m_small.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        if exclude_mask is not None:
            mask_full[exclude_mask] = False
        ms = (time.perf_counter() - t0) * 1000.0
        return SegmentationResult(
            model_name=self.name,
            mask=mask_full,
            bbox=_mask_to_bbox(mask_full),
            area_px=int(mask_full.sum()),
            inference_ms=ms,
            device=self.device,
            confidence=float(confs[best_i]),
        )


class SAM2PromptedSegmenter:
    """Meta SAM 2.1 Tiny (~74.5 MB) prompted automatically by a lightweight box/point detector.

    Demonstrates the production Tauri workflow too: automatic initial mask + instant
    scientist point-click refinement on local hardware!
    """

    def __init__(
        self,
        weights: str = "models/sam2.1_t.pt",
        device: str = "auto",
        work_width: int = 1024,
        proposer: Any | None = None,
    ):
        import torch
        from ultralytics import SAM

        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.weights = weights
        self.device = device
        self.work_width = work_width
        self.name = f"sam21_tiny_{device}"
        self.model = SAM(weights)
        self.proposer = proposer or OpenCVCoralSegmenter(work_width=work_width)

    def segment(
        self,
        bgr: np.ndarray,
        exclude_mask: np.ndarray | None = None,
        prompt_bbox: tuple[int, int, int, int] | None = None,
        prompt_mask: np.ndarray | None = None,
    ) -> SegmentationResult:
        t0 = time.perf_counter()
        H, W = bgr.shape[:2]
        scale = self.work_width / float(W) if W > self.work_width else 1.0
        img = cv2.resize(bgr, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA) if scale != 1.0 else bgr
        h, w = img.shape[:2]

        # Obtain automatic bounding box + interior foreground / exterior background prompt points
        if prompt_bbox is None:
            prop = self.proposer.segment(bgr, exclude_mask=exclude_mask)
            prompt_bbox = prop.bbox
            prompt_mask = prop.mask

        if prompt_bbox is None:
            ms = (time.perf_counter() - t0) * 1000.0
            return SegmentationResult(
                model_name=self.name,
                mask=np.zeros((H, W), dtype=bool),
                bbox=None,
                area_px=0,
                inference_ms=ms,
                device=self.device,
                confidence=0.0,
                notes="No proposal bbox",
            )

        x1, y1, x2, y2 = [int(round(v * scale)) for v in prompt_bbox]
        pad = int(0.03 * max(x2 - x1, y2 - y1))
        box_scaled = [max(0, x1 - pad), max(0, y1 - pad), min(w - 1, x2 + pad), min(h - 1, y2 + pad)]

        # Sample 1 positive anchor (deepest interior coral point via distance transform) + negative border points
        points = []
        labels = []
        if prompt_mask is not None and prompt_mask.any():
            pm_s = cv2.resize(prompt_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            dist_t = cv2.distanceTransform(pm_s, cv2.DIST_L2, 5)
            py, px = np.unravel_index(int(np.argmax(dist_t)), dist_t.shape)
            points.append([int(px), int(py)])
            labels.append(1)

            # Sample negative points in clear background gaps inside the bounding box (preserves branch holes!)
            bg_in_box = np.zeros((h, w), dtype=np.uint8)
            bg_in_box[box_scaled[1] : box_scaled[3], box_scaled[0] : box_scaled[2]] = 1
            bg_in_box[pm_s > 0] = 0
            # Erode so negative points sit squarely inside open white gaps, not on edges
            bg_dist = cv2.distanceTransform(bg_in_box, cv2.DIST_L2, 5)
            for _ in range(3):
                ny, nx = np.unravel_index(int(np.argmax(bg_dist)), bg_dist.shape)
                if bg_dist[ny, nx] < 12.0:
                    break
                points.append([int(nx), int(ny)])
                labels.append(0)
                cv2.circle(bg_dist, (int(nx), int(ny)), 40, 0, -1)

        kwargs: dict[str, Any] = {"bboxes": [box_scaled], "device": self.device, "verbose": False}
        if points:
            kwargs["points"] = [points]
            kwargs["labels"] = [labels]

        res = self.model.predict(img, **kwargs)[0]
        if res.masks is None or len(res.masks.data) == 0:
            ms = (time.perf_counter() - t0) * 1000.0
            return SegmentationResult(
                model_name=self.name,
                mask=np.zeros((H, W), dtype=bool),
                bbox=prompt_bbox,
                area_px=0,
                inference_ms=ms,
                device=self.device,
                confidence=0.0,
                notes="SAM2 returned no mask",
            )

        m_small = res.masks.data[0].cpu().numpy() > 0.5
        ex_small = None
        if exclude_mask is not None:
            ex_small = cv2.resize(exclude_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        coral_small = _keep_primary_coral_component(m_small, exclude_mask=ex_small)
        mask_full = (
            cv2.resize(coral_small.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
            if scale != 1.0
            else coral_small
        )
        ms = (time.perf_counter() - t0) * 1000.0
        return SegmentationResult(
            model_name=self.name,
            mask=mask_full,
            bbox=_mask_to_bbox(mask_full),
            area_px=int(mask_full.sum()),
            inference_ms=ms,
            device=self.device,
            confidence=1.0,
        )

    def segment_from_points(
        self,
        bgr: np.ndarray,
        points: list[tuple[float, float]] | list[list[float]],
        labels: list[int],
        prompt_bbox: tuple[int, int, int, int] | None = None,
        exclude_mask: np.ndarray | None = None,
    ) -> SegmentationResult:
        """Interactive scientist point-click refinement using local SAM 2.1 Tiny.

        Scales native pixel clicks to ``work_width``, keeps ALL connected components containing
        any positive click (``label == 1``), excludes persisted ``ruler_mask`` (``exclude_mask``),
        and preserves interior branch holes for accurate projected planar area.
        """
        t0 = time.perf_counter()
        H, W = bgr.shape[:2]

        if len(points) != len(labels):
            raise ValueError(
                f"points and labels length mismatch: {len(points)} != {len(labels)}"
            )
        if not points:
            ms = (time.perf_counter() - t0) * 1000.0
            return SegmentationResult(
                model_name=self.name,
                mask=np.zeros((H, W), dtype=bool),
                bbox=None,
                area_px=0,
                inference_ms=ms,
                device=self.device,
                confidence=0.0,
                notes="No prompt points provided",
            )

        scale = self.work_width / float(W) if W > self.work_width else 1.0
        img = (
            cv2.resize(bgr, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA)
            if scale != 1.0
            else bgr
        )
        h, w = img.shape[:2]

        scaled_points: list[list[int]] = []
        scaled_labels: list[int] = []
        pos_points_small: list[tuple[int, int]] = []
        for pt, lbl in zip(points, labels):
            sx = int(np.clip(round(float(pt[0]) * scale), 0, w - 1))
            sy = int(np.clip(round(float(pt[1]) * scale), 0, h - 1))
            lbl_int = 1 if int(lbl) == 1 else 0
            scaled_points.append([sx, sy])
            scaled_labels.append(lbl_int)
            if lbl_int == 1:
                pos_points_small.append((sx, sy))

        kwargs: dict[str, Any] = {
            "points": [scaled_points],
            "labels": [scaled_labels],
            "device": self.device,
            "verbose": False,
        }
        if prompt_bbox is not None:
            x1, y1, x2, y2 = [int(round(float(v) * scale)) for v in prompt_bbox]
            box_scaled = [
                int(np.clip(x1, 0, w - 1)),
                int(np.clip(y1, 0, h - 1)),
                int(np.clip(x2, 0, w - 1)),
                int(np.clip(y2, 0, h - 1)),
            ]
            if box_scaled[2] > box_scaled[0] and box_scaled[3] > box_scaled[1]:
                kwargs["bboxes"] = [box_scaled]

        res = self.model.predict(img, **kwargs)[0]
        if res.masks is None or len(res.masks.data) == 0:
            ms = (time.perf_counter() - t0) * 1000.0
            return SegmentationResult(
                model_name=self.name,
                mask=np.zeros((H, W), dtype=bool),
                bbox=prompt_bbox,
                area_px=0,
                inference_ms=ms,
                device=self.device,
                confidence=0.0,
                notes="SAM2 returned no mask",
            )

        m_small = res.masks.data[0].cpu().numpy() > 0.5
        if m_small.shape != (h, w):
            m_small = cv2.resize(m_small.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0

        ex_small: np.ndarray | None = None
        if exclude_mask is not None:
            ex_small = (
                cv2.resize(exclude_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            )
            m_small = m_small & (~ex_small)

        # Keep ALL connected components containing any positive click (preserves interior holes!)
        if pos_points_small:
            num_cc, cc_labels = cv2.connectedComponents(m_small.astype(np.uint8), connectivity=8)
            keep_cc: set[int] = set()
            if num_cc > 1:
                for px, py in pos_points_small:
                    lbl_val = int(cc_labels[py, px])
                    if lbl_val > 0:
                        keep_cc.add(lbl_val)
                        continue
                    # Small fallback search radius (4px) if click landed 1-2px off mask edge after scaling
                    r = 4
                    y0, y1_r = max(0, py - r), min(h, py + r + 1)
                    x0, x1_r = max(0, px - r), min(w, px + r + 1)
                    patch = cc_labels[y0:y1_r, x0:x1_r]
                    nz_ys, nz_xs = np.where(patch > 0)
                    if len(nz_xs) > 0:
                        dists = (nz_xs + x0 - px) ** 2 + (nz_ys + y0 - py) ** 2
                        best_k = int(np.argmin(dists))
                        keep_cc.add(int(patch[nz_ys[best_k], nz_xs[best_k]]))
            if keep_cc:
                coral_small = np.isin(cc_labels, list(keep_cc))
            else:
                coral_small = (
                    _keep_primary_coral_component(m_small, exclude_mask=ex_small)
                    if m_small.any()
                    else np.zeros((h, w), dtype=bool)
                )
        else:
            coral_small = (
                _keep_primary_coral_component(m_small, exclude_mask=ex_small)
                if m_small.any()
                else np.zeros((h, w), dtype=bool)
            )

        mask_full = (
            cv2.resize(coral_small.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
            if scale != 1.0
            else coral_small
        )
        if exclude_mask is not None:
            mask_full = mask_full & (~(exclude_mask.astype(bool)))

        ms = (time.perf_counter() - t0) * 1000.0
        return SegmentationResult(
            model_name=self.name,
            mask=mask_full,
            bbox=_mask_to_bbox(mask_full),
            area_px=int(mask_full.sum()),
            inference_ms=ms,
            device=self.device,
            confidence=1.0,
        )
