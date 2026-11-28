"""High-throughput offline coral measurement & Re-ID pipeline (`FastCoralPipeline`).

Speedclimbs the end-to-end SORCE Polyp Vision pipeline:
    image folder -> EXIF-safe load -> ruler.py -> ISNet segmentation -> area_cm2
    -> masked 384x384 crop -> Single-89MB Winner-Lite DINOv2-S embeddings + patch tokens
    -> CSLS + batch-centered area prior + Hungarian 1:1 matching

Supports two explicit execution modes with zero quality regression:
- ``mps_auto``: Apple Silicon acceleration (CoreML NeuralNetwork x2 concurrent ISNet +
  PyTorch MPS FP16 fused batched DINOv2-S + 3-stage producer-consumer pipelining).
- ``cpu_only``: Strict offline CPU mode (Windows field-laptop proxy; tuned ONNX Runtime
  CPUExecutionProvider + PyTorch CPU FP32 fused batched DINOv2-S + overlapped pipelining).

All runtime caches (CoreML compiled plans, etc.) are stored strictly inside ``models/.cache/``.
"""

from __future__ import annotations

import gc
import math
import os
import queue
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

from polyp_vision.dataset import load_image_bgr
from polyp_vision.reid import (
    CosineMetricHead,
    apply_csls,
    hungarian_batch_match,
    make_square_raw_crop,
    pairwise_patch_chamfer_similarity,
    score_gallery_query,
)
from polyp_vision.ruler import RulerCalibration, calibrate_ruler_auto
from polyp_vision.segmenters import (
    _fill_small_polyp_holes,
    _keep_primary_coral_component,
)

# ---------------------------------------------------------------------------
# Fast zero-redundant crop & TTA helpers (exact equivalence to reid.py)
# ---------------------------------------------------------------------------

_TTA_ANGLES: dict[str, tuple[float, ...]] = {
    "none": (0.0,),
    "rot2_180": (0.0, 180.0),
    "rot4": (0.0, 90.0, 180.0, 270.0),
    "rot8": tuple(i * 45.0 for i in range(8)),
    "rot12": tuple(i * 30.0 for i in range(12)),
    "rot12_persp": tuple(i * 30.0 for i in range(12)),
    "rot24": tuple(i * 15.0 for i in range(24)),
    "small_rot5": (-30.0, -15.0, 0.0, 15.0, 30.0),
    "small_rot5_persp": (-30.0, -15.0, 0.0, 15.0, 30.0),
}


def fast_tight_square_crop(
    rgb: np.ndarray,
    mask_u8: np.ndarray,
    size: int = 384,
    pad_frac: float = 0.10,
    bg_value: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite masked coral onto neutral gray and fit tightly into a square crop.

    Uses ``cv2.boundingRect`` instead of ``np.where`` (~15x faster) while producing
    bit-identical bounding boxes and alpha feathering to ``reid._tight_square_crop_from_masked``.
    """
    x1, y1, bw, bh = cv2.boundingRect(mask_u8)
    if bw == 0 or bh == 0:
        return (
            make_square_raw_crop(rgb, size=size, bg_value=bg_value),
            np.zeros((size, size), dtype=np.uint8),
        )

    x2 = x1 + bw
    y2 = y1 + bh
    side = max(bw, bh)
    pad = int(round(side * pad_frac))
    full_side = side + 2 * pad

    roi_rgb = rgb[y1:y2, x1:x2]
    roi_m = mask_u8[y1:y2, x1:x2]

    alpha = cv2.GaussianBlur(roi_m.astype(np.float32) * (1.0 / 255.0), (3, 3), 0.5)[..., None]
    comp = np.clip(
        roi_rgb.astype(np.float32) * alpha + float(bg_value) * (1.0 - alpha),
        0.0,
        255.0,
    ).astype(np.uint8)

    canvas_rgb = np.full((full_side, full_side, 3), bg_value, dtype=np.uint8)
    canvas_m = np.zeros((full_side, full_side), dtype=np.uint8)
    oy = (full_side - bh) // 2
    ox = (full_side - bw) // 2
    canvas_rgb[oy : oy + bh, ox : ox + bw] = comp
    canvas_m[oy : oy + bh, ox : ox + bw] = roi_m

    interp = cv2.INTER_AREA if full_side > size else cv2.INTER_LINEAR
    out_rgb = cv2.resize(canvas_rgb, (size, size), interpolation=interp)
    out_m = (cv2.resize(canvas_m, (size, size), interpolation=cv2.INTER_NEAREST) > 127).astype(
        np.uint8
    ) * 255
    return out_rgb, out_m


def fast_make_masked_crop(
    rgb: np.ndarray,
    mask: np.ndarray,
    size: int = 384,
    pad_frac: float = 0.10,
    bg_value: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast drop-in equivalent of ``reid.make_masked_crop`` operating directly on work-res arrays."""
    if mask.dtype == np.uint8:
        mask_u8 = np.where(mask > 0, np.uint8(255), np.uint8(0))
    else:
        mask_u8 = mask.astype(np.uint8) * np.uint8(255)
    return fast_tight_square_crop(rgb, mask_u8, size=size, pad_frac=pad_frac, bg_value=bg_value)


def fast_rotate_crop_and_mask(
    rgb: np.ndarray,
    mask_u8: np.ndarray,
    angle_deg: float,
    pad_frac: float = 0.10,
    bg_value: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate a masked coral crop without clipping tips, reusing a single padded buffer."""
    h, w = rgb.shape[:2]
    size = max(h, w)
    big = int(math.ceil(size * 1.45))
    big_rgb = np.full((big, big, 3), bg_value, dtype=np.uint8)
    big_m = np.zeros((big, big), dtype=np.uint8)
    y0 = (big - h) // 2
    x0 = (big - w) // 2
    big_rgb[y0 : y0 + h, x0 : x0 + w] = rgb
    big_m[y0 : y0 + h, x0 : x0 + w] = mask_u8

    mat = cv2.getRotationMatrix2D((big * 0.5, big * 0.5), angle_deg, 1.0)
    rot_rgb = cv2.warpAffine(
        big_rgb,
        mat,
        (big, big),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(bg_value, bg_value, bg_value),
    )
    rot_m = cv2.warpAffine(
        big_m,
        mat,
        (big, big),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return fast_tight_square_crop(rot_rgb, rot_m, size=size, pad_frac=pad_frac, bg_value=bg_value)


def fast_perspective_warp_crop(
    rgb: np.ndarray,
    mask_u8: np.ndarray,
    tilt_x: float = 0.0,
    tilt_y: float = 0.0,
    pad_frac: float = 0.10,
    bg_value: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast drop-in equivalent of ``reid.perspective_warp_crop`` using ``cv2.boundingRect``."""
    h, w = rgb.shape[:2]
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dst = np.array(
        [
            [w * max(0.0, tilt_y) * 0.45, h * max(0.0, tilt_x) * 0.45],
            [w * (1.0 - max(0.0, tilt_y) * 0.45), h * max(0.0, -tilt_x) * 0.45],
            [w * (1.0 - max(0.0, -tilt_y) * 0.45), h * (1.0 - max(0.0, -tilt_x) * 0.45)],
            [w * max(0.0, -tilt_y) * 0.45, h * (1.0 - max(0.0, tilt_x) * 0.45)],
        ],
        dtype=np.float32,
    )
    mat = cv2.getPerspectiveTransform(src, dst)
    warped_rgb = cv2.warpPerspective(
        rgb,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(bg_value, bg_value, bg_value),
    )
    warped_m = cv2.warpPerspective(
        mask_u8,
        mat,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return fast_tight_square_crop(warped_rgb, warped_m, size=w, pad_frac=pad_frac, bg_value=bg_value)


def fast_generate_tta_views(
    rgb: np.ndarray,
    mask_u8: np.ndarray,
    mode: str = "rot12_persp",
    bg_value: int = 128,
) -> list[np.ndarray]:
    """Generate deterministic multi-angle TTA views sharing one expanded canvas across angles."""
    if mode == "none":
        return [rgb]
    if mode not in _TTA_ANGLES:
        raise ValueError(f"Unknown TTA mode: {mode}")

    angles = _TTA_ANGLES[mode]
    h, w = rgb.shape[:2]
    size = max(h, w)
    big = int(math.ceil(size * 1.45))
    big_rgb = np.full((big, big, 3), bg_value, dtype=np.uint8)
    big_m = np.zeros((big, big), dtype=np.uint8)
    y0 = (big - h) // 2
    x0 = (big - w) // 2
    big_rgb[y0 : y0 + h, x0 : x0 + w] = rgb
    big_m[y0 : y0 + h, x0 : x0 + w] = mask_u8
    center = (big * 0.5, big * 0.5)

    views: list[np.ndarray] = []
    for ang in angles:
        if ang == 0.0:
            views.append(rgb)
            continue
        mat = cv2.getRotationMatrix2D(center, ang, 1.0)
        rot_rgb = cv2.warpAffine(
            big_rgb,
            mat,
            (big, big),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(bg_value, bg_value, bg_value),
        )
        rot_m = cv2.warpAffine(
            big_m,
            mat,
            (big, big),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        views.append(fast_tight_square_crop(rot_rgb, rot_m, size=size, bg_value=bg_value)[0])

    if mode == "rot12_persp":
        for tx, ty in ((0.18, 0.0), (-0.18, 0.0), (0.0, 0.18), (0.0, -0.18)):
            views.append(fast_perspective_warp_crop(rgb, mask_u8, tilt_x=tx, tilt_y=ty, bg_value=bg_value)[0])
    elif mode == "small_rot5_persp":
        for tx, ty in ((0.16, 0.0), (-0.16, 0.0), (0.0, 0.16), (0.0, -0.16)):
            views.append(fast_perspective_warp_crop(rgb, mask_u8, tilt_x=tx, tilt_y=ty, bg_value=bg_value)[0])

    return views


# ---------------------------------------------------------------------------
# Structured Output Dataclasses (API-ready for jobs.py & reid_service.py)
# ---------------------------------------------------------------------------


@dataclass
class FastMeasurementItem:
    """Single-photo measurement + Re-ID extraction result."""

    image_path: str
    filename: str
    img_width: int
    img_height: int
    ruler: RulerCalibration
    ruler_type: str
    px_per_cm: float | None
    ruler_confidence: float
    seg_model: str
    mask_small: np.ndarray  # bool (h_work, w_work)
    bbox: tuple[int, int, int, int] | None  # native (x1, y1, x2, y2)
    area_px: int
    area_cm2: float | None
    masked_crop: np.ndarray | None = None  # uint8 (384, 384, 3) RGB
    masked_mask: np.ndarray | None = None  # uint8 (384, 384) 0/255
    reid_multiview_embs: np.ndarray | None = None  # float32 (V, D) L2-norm
    reid_patch_tokens: np.ndarray | None = None  # float32 (P, D) L2-norm FG tokens
    load_ms: float = 0.0
    ruler_ms: float = 0.0
    seg_ms: float = 0.0
    crop_ms: float = 0.0
    reid_ms: float = 0.0
    total_item_ms: float = 0.0

    def expand_mask_full(self) -> np.ndarray:
        """Lazily upsample compact work mask to native ``(img_height, img_width)`` bool mask."""
        sh, sw = self.mask_small.shape[:2]
        if sh == self.img_height and sw == self.img_width:
            return self.mask_small
        return (
            cv2.resize(
                self.mask_small.astype(np.uint8),
                (self.img_width, self.img_height),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )


@dataclass
class FastBatchResult:
    """Batch processing summary and ordered per-image outputs."""

    items: list[FastMeasurementItem]
    mode: str
    device_seg: str
    device_reid: str
    tta_mode: str
    wall_ms: float
    per_image_wall_ms: float
    stage_mean_ms: dict[str, float] = field(default_factory=dict)
    stage_sum_ms: dict[str, float] = field(default_factory=dict)
    hungarian_ms: float = 0.0
    hungarian_assignments: list[dict[str, Any]] | None = None


@dataclass
class _PreparedInput:
    idx: int
    image_path: str
    filename: str
    img_width: int
    img_height: int
    work_width: int
    work_height: int
    ruler: RulerCalibration
    rgb_work: np.ndarray
    isnet_tensor: np.ndarray
    white_glove_mask: np.ndarray
    ex_small: np.ndarray | None
    load_ms: float
    ruler_ms: float
    prep_ms: float


# ---------------------------------------------------------------------------
# Fast ISNet ONNX Runner (Direct ORT, output_image only, CoreML / CPU tuned)
# ---------------------------------------------------------------------------


class _FastISNetPool:
    """Thread-safe pool of direct ONNX Runtime sessions for ``isnet-general-use.onnx``."""

    def __init__(
        self,
        onnx_path: Path,
        mode: Literal["mps_auto", "cpu_only"],
        cache_dir: Path,
        n_sessions: int | None = None,
        intra_threads: int | None = None,
        allow_spinning: bool = False,
    ) -> None:
        if not onnx_path.exists():
            raise FileNotFoundError(f"ISNet ONNX weights not found: {onnx_path}")

        self.onnx_path = onnx_path
        self.mode = mode
        self.cache_dir = cache_dir
        cpu_count = os.cpu_count() or 4
        available_providers = ort.get_available_providers()
        use_coreml = mode == "mps_auto" and "CoreMLExecutionProvider" in available_providers

        if n_sessions is None:
            n_sessions = 2 if use_coreml else 1

        if intra_threads is None:
            if use_coreml:
                intra_threads = min(4, cpu_count)
            else:
                intra_threads = min(4, max(2, cpu_count // max(2, n_sessions + 1)))

        self.n_sessions = max(1, int(n_sessions))
        self.intra_threads = max(1, int(intra_threads))
        self.device_label = "coreml_nn_onnx" if use_coreml else "cpu_onnx"

        providers: list[Any]
        if use_coreml:
            coreml_cache = (cache_dir / "coreml_isnet_nn").resolve()
            coreml_cache.mkdir(parents=True, exist_ok=True)
            providers = [
                (
                    "CoreMLExecutionProvider",
                    {
                        "ModelFormat": "NeuralNetwork",
                        "MLComputeUnits": "ALL",
                        "RequireStaticInputShapes": "1",
                        "ModelCacheDirectory": str(coreml_cache),
                    },
                ),
                "CPUExecutionProvider",
            ]
        else:
            providers = ["CPUExecutionProvider"]

        self._sessions: list[ort.InferenceSession] = []
        self._pool: queue.Queue[ort.InferenceSession] = queue.Queue()
        for _ in range(self.n_sessions):
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            so.intra_op_num_threads = self.intra_threads
            so.inter_op_num_threads = 1
            if not allow_spinning:
                so.add_session_config_entry("session.intra_op.allow_spinning", "0")
            sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=providers)
            self._sessions.append(sess)
            self._pool.put(sess)

        self.input_name = self._sessions[0].get_inputs()[0].name
        self.output_names = ["output_image"]
        self.active_providers = self._sessions[0].get_providers()

    def warmup(self) -> float:
        t0 = time.perf_counter()
        dummy = np.zeros((1, 3, 1024, 1024), dtype=np.float32)

        def _warm_one(sess: ort.InferenceSession) -> None:
            _ = sess.run(self.output_names, {self.input_name: dummy})

        with ThreadPoolExecutor(max_workers=self.n_sessions) as ex:
            list(ex.map(_warm_one, self._sessions))
        return (time.perf_counter() - t0) * 1000.0

    def run_single(self, inp: np.ndarray) -> np.ndarray:
        sess = self._pool.get()
        try:
            out = sess.run(self.output_names, {self.input_name: inp})[0]
            return out[0, 0]
        finally:
            self._pool.put(sess)

    def close(self) -> None:
        self._sessions.clear()


# ---------------------------------------------------------------------------
# Fast Fused DINOv2-S Extractor (MPS FP16 / CPU FP32, Single-Pass Global + Patch)
# ---------------------------------------------------------------------------


class _FastDINOv2Extractor:
    """Fused multi-view + foreground patch-token DINOv2-S extractor.

    Computes ``forward_features(x)`` + ``forward_head(feats)`` in a single batched pass so
    view 0 provides BOTH its global embedding and its dense foreground patch tokens with
    zero redundant backbone inference.
    """

    def __init__(
        self,
        model_name: str = "vit_small_patch14_reg4_dinov2.lvd142m",
        mode: Literal["mps_auto", "cpu_only"] = "mps_auto",
        img_size: int = 336,
        batch_size: int | None = None,
        torch_cpu_threads: int | None = None,
    ) -> None:
        import timm

        use_mps = mode == "mps_auto" and torch.backends.mps.is_available()
        self.device = "mps" if use_mps else "cpu"
        self.dtype = torch.float16 if use_mps else torch.float32
        self.device_label = "mps_fp16" if use_mps else "cpu_fp32"
        self.model_name = model_name
        self.img_size = int(img_size)
        self.batch_size = int(batch_size or (48 if use_mps else 36))
        self._lock = threading.Lock()

        if not use_mps:
            cpu_count = os.cpu_count() or 4
            th = torch_cpu_threads if torch_cpu_threads is not None else max(4, min(12, cpu_count))
            torch.set_num_threads(int(th))

        create_kwargs: dict[str, Any] = {"pretrained": True, "num_classes": 0}
        if "vit_" in model_name:
            create_kwargs["img_size"] = self.img_size
            create_kwargs["dynamic_img_size"] = True

        self.model = timm.create_model(model_name, **create_kwargs).to(
            device=self.device, dtype=self.dtype
        ).eval()

        data_cfg = timm.data.resolve_model_data_config(self.model)
        mean = np.asarray(data_cfg["mean"], dtype=np.float32).reshape(1, 3, 1, 1)
        std = np.asarray(data_cfg["std"], dtype=np.float32).reshape(1, 3, 1, 1)
        self.mean_t = torch.from_numpy(mean).to(device=self.device, dtype=self.dtype)
        self.std_t = torch.from_numpy(std).to(device=self.device, dtype=self.dtype)
        self.inv_255_std = torch.from_numpy((1.0 / (255.0 * std)).astype(np.float32)).to(
            device=self.device, dtype=self.dtype
        )
        self.neg_mean_div_std = torch.from_numpy((-mean / std).astype(np.float32)).to(
            device=self.device, dtype=self.dtype
        )

        patch_size = 14
        if hasattr(self.model, "patch_embed") and hasattr(self.model.patch_embed, "patch_size"):
            ps = self.model.patch_embed.patch_size
            patch_size = int(ps[0]) if isinstance(ps, (tuple, list)) else int(ps)
        self.patch_size = patch_size
        self.grid = self.img_size // patch_size
        self.n_prefix = int(getattr(self.model, "num_prefix_tokens", 1))
        self.embed_dim = int(self.model.num_features)

    def warmup(self) -> float:
        t0 = time.perf_counter()
        with self._lock, torch.inference_mode():
            x = torch.zeros((12, 3, self.img_size, self.img_size), device=self.device, dtype=self.dtype)
            feats = self.model.forward_features(x)
            _ = self.model.forward_head(feats)
            if self.device == "mps":
                torch.mps.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    def views_to_u8_nchw(self, views_rgb: Sequence[np.ndarray]) -> np.ndarray:
        """Resize RGB views to ``self.img_size`` and pack as contiguous ``(V, 3, S, S)`` uint8."""
        sz = self.img_size
        resized = [
            img if (img.shape[0] == sz and img.shape[1] == sz)
            else cv2.resize(img, (sz, sz), interpolation=cv2.INTER_AREA)
            for img in views_rgb
        ]
        stacked = np.stack(resized, axis=0)  # (V, S, S, 3)
        return np.ascontiguousarray(stacked.transpose(0, 3, 1, 2))

    @torch.inference_mode()
    def extract_fused_u8_batches(
        self,
        u8_nchw_per_image: Sequence[np.ndarray],
        masks_u8_per_image: Sequence[np.ndarray],
        fg_threshold: float = 0.20,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Run fused global + foreground patch-token extraction for one or more images.

        Each element of ``u8_nchw_per_image`` has shape ``(V, 3, S, S)`` with view 0 being
        the unrotated 0° coral crop. Returns ``(multiview_embs (N, V, D), patch_tokens_list)``.
        """
        n_imgs = len(u8_nchw_per_image)
        if n_imgs == 0:
            return np.zeros((0, 0, self.embed_dim), dtype=np.float32), []

        n_views = int(u8_nchw_per_image[0].shape[0])
        all_u8 = np.concatenate(u8_nchw_per_image, axis=0)  # (N*V, 3, S, S)
        total_v = all_u8.shape[0]

        global_chunks: list[np.ndarray] = []
        view0_patch_map: dict[int, np.ndarray] = {}

        with self._lock:
            for start in range(0, total_v, self.batch_size):
                end = min(total_v, start + self.batch_size)
                x_u8 = torch.from_numpy(all_u8[start:end]).to(device=self.device)
                x = x_u8.to(dtype=self.dtype) * self.inv_255_std + self.neg_mean_div_std

                feats = self.model.forward_features(x)
                pooled = self.model.forward_head(feats)
                pooled_norm = F.normalize(pooled.float(), p=2, dim=-1).cpu().numpy()
                global_chunks.append(pooled_norm)

                # Extract view-0 patch tokens strictly for images whose view 0 fell in [start, end)
                first_img = (start + n_views - 1) // n_views
                last_img = (end - 1) // n_views
                if first_img <= last_img:
                    local_idxs = [img_i * n_views - start for img_i in range(first_img, last_img + 1)]
                    p_sel = feats[local_idxs, self.n_prefix :, :]
                    p_norm = F.normalize(p_sel.float(), p=2, dim=-1).cpu().numpy()
                    for k, img_i in enumerate(range(first_img, last_img + 1)):
                        view0_patch_map[img_i] = p_norm[k]

        mv_embs = np.concatenate(global_chunks, axis=0).reshape(n_imgs, n_views, self.embed_dim)

        patch_tokens_list: list[np.ndarray] = []
        grid = self.grid
        for img_i in range(n_imgs):
            m_f = (masks_u8_per_image[img_i] > 127).astype(np.float32)
            m_grid = cv2.resize(m_f, (grid, grid), interpolation=cv2.INTER_AREA).reshape(-1)
            sel = m_grid >= fg_threshold
            if int(sel.sum()) < 8:
                sel = np.argsort(-m_grid)[:16]
            patch_tokens_list.append(view0_patch_map[img_i][sel].astype(np.float32))

        return mv_embs.astype(np.float32), patch_tokens_list

    def release(self) -> None:
        del self.model
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


# ---------------------------------------------------------------------------
# FastCoralPipeline — Main End-to-End Orchestrator
# ---------------------------------------------------------------------------


class FastCoralPipeline:
    """Speedclimbed end-to-end offline coral measurement + Re-ID pipeline.

    Designed for direct drop-in use by ``src/polyp_vision/api/jobs.py`` and
    ``src/polyp_vision/api/reid_service.py`` as well as CLI/batch scripts.
    """

    def __init__(
        self,
        mode: Literal["mps_auto", "cpu_only"] = "mps_auto",
        isnet_onnx_path: Path | str = "models/rembg/isnet-general-use.onnx",
        reid_model_name: str = "vit_small_patch14_reg4_dinov2.lvd142m",
        reid_img_size: int = 336,
        crop_size: int = 384,
        tta_mode: str = "rot12_persp",
        work_width: int = 1024,
        cache_dir: Path | str = "models/.cache",
        io_workers: int | None = None,
        isnet_workers: int | None = None,
        isnet_intra_threads: int | None = None,
        torch_cpu_threads: int | None = None,
        reid_batch_size: int | None = None,
        overlap_reid: bool = True,
        enable_reid: bool = True,
    ) -> None:
        if mode not in ("mps_auto", "cpu_only"):
            raise ValueError(f"Unsupported mode: {mode!r} (expected 'mps_auto' or 'cpu_only')")

        self.mode = mode
        self.isnet_onnx_path = Path(isnet_onnx_path)
        self.reid_model_name = reid_model_name
        self.reid_img_size = int(reid_img_size)
        self.crop_size = int(crop_size)
        self.tta_mode = tta_mode
        self.work_width = int(work_width)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.overlap_reid = bool(overlap_reid)
        self.enable_reid = bool(enable_reid)

        cpu_count = os.cpu_count() or 4
        if io_workers is None:
            self.io_workers = 4 if mode == "mps_auto" else min(2, max(1, cpu_count // 4))
        else:
            self.io_workers = max(1, int(io_workers))
        self.post_workers = 4 if mode == "mps_auto" else min(2, max(1, cpu_count // 6))

        # Build ISNet session pool + DINOv2-S extractor
        self._isnet = _FastISNetPool(
            onnx_path=self.isnet_onnx_path,
            mode=mode,
            cache_dir=self.cache_dir,
            n_sessions=isnet_workers,
            intra_threads=isnet_intra_threads,
            allow_spinning=False,
        )
        self._reid: _FastDINOv2Extractor | None = None
        if self.enable_reid:
            # Partition CPU cores cleanly between I/O, ORT ISNet, and PyTorch DINOv2-S
            views_per_img = len(_TTA_ANGLES.get(tta_mode, (0.0,))) + (
                4 if tta_mode in ("rot12_persp", "small_rot5_persp") else 0
            )
            if mode == "cpu_only":
                if overlap_reid:
                    reserved = self._isnet.n_sessions * self._isnet.intra_threads + self.io_workers
                    default_torch_threads = max(2, cpu_count - reserved)
                    default_reid_bs = max(views_per_img, views_per_img * 2)
                else:
                    default_torch_threads = max(4, cpu_count)
                    default_reid_bs = max(views_per_img, views_per_img * 3)
            else:
                default_torch_threads = max(4, min(12, cpu_count))
                default_reid_bs = max(views_per_img, views_per_img * 4)
            self._reid = _FastDINOv2Extractor(
                model_name=reid_model_name,
                mode=mode,
                img_size=self.reid_img_size,
                batch_size=reid_batch_size or default_reid_bs,
                torch_cpu_threads=torch_cpu_threads or default_torch_threads,
            )

        self._warmup_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="polyp-warmup")
        self._warmed_up = False

    @property
    def device_seg(self) -> str:
        return self._isnet.device_label

    @property
    def device_reid(self) -> str:
        return self._reid.device_label if self._reid is not None else "disabled"

    def warmup(self) -> dict[str, float]:
        """Synchronously warm up ISNet ONNX sessions and DINOv2-S backbone."""
        t0 = time.perf_counter()
        isnet_ms = self._isnet.warmup()
        reid_ms = self._reid.warmup() if self._reid is not None else 0.0
        self._warmed_up = True
        return {
            "isnet_warmup_ms": round(isnet_ms, 1),
            "reid_warmup_ms": round(reid_ms, 1),
            "total_warmup_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def warmup_async(self) -> Future[dict[str, float]]:
        """Launch non-blocking background warmup (ideal for FastAPI lifespan startup)."""
        return self._warmup_executor.submit(self.warmup)

    def status(self) -> dict[str, Any]:
        """Return runtime status dictionary suitable for ``GET /api/models/status``."""
        return {
            "mode": self.mode,
            "warmed_up": self._warmed_up,
            "device_seg": self.device_seg,
            "device_reid": self.device_reid,
            "isnet_sessions": self._isnet.n_sessions,
            "isnet_intra_threads": self._isnet.intra_threads,
            "isnet_providers": self._isnet.active_providers,
            "reid_model": self.reid_model_name if self._reid else None,
            "reid_img_size": self.reid_img_size,
            "reid_batch_size": self._reid.batch_size if self._reid else 0,
            "tta_mode": self.tta_mode,
            "overlap_reid": self.overlap_reid,
        }

    # --- Internal stage helpers ---

    def _stage1_load_and_ruler(
        self,
        idx: int,
        image_path: Path | str,
        ruler_hint: str | None = None,
    ) -> _PreparedInput:
        path = Path(image_path)
        t0 = time.perf_counter()
        bgr = load_image_bgr(path)
        t1 = time.perf_counter()
        cal = calibrate_ruler_auto(bgr, hint_ruler_type=ruler_hint)
        t2 = time.perf_counter()

        H, W = bgr.shape[:2]
        scale = self.work_width / float(W) if W > self.work_width else 1.0
        w, h = (int(W * scale), int(H * scale)) if scale != 1.0 else (W, H)
        img_work = (
            cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA) if scale != 1.0 else bgr
        )
        rgb_work = cv2.cvtColor(img_work, cv2.COLOR_BGR2RGB)

        # Direct ISNet 1024x1024 float32 normalization (avoids PIL LANCZOS + float64 double alloc)
        sq = cv2.resize(rgb_work, (1024, 1024), interpolation=cv2.INTER_AREA)
        arr = sq.astype(np.float32)
        mx = float(arr.max())
        arr *= 1.0 / (mx if mx > 1e-6 else 1e-6)
        arr -= 0.5
        isnet_tensor = np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...])

        # Precompute white-glove / slate suppression mask & resized ruler exclusion mask
        hsv = cv2.cvtColor(img_work, cv2.COLOR_BGR2HSV)
        white_glove = (
            (hsv[:, :, 2] > 175)
            & (hsv[:, :, 1] < 48)
            & ((img_work[:, :, 2].astype(np.int16) - img_work[:, :, 0].astype(np.int16)) < 6)
        )
        ex_small = None
        if cal.ruler_mask is not None:
            ex_small = (
                cv2.resize(cal.ruler_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                > 0
            )
        t3 = time.perf_counter()

        return _PreparedInput(
            idx=idx,
            image_path=str(path),
            filename=path.name,
            img_width=W,
            img_height=H,
            work_width=w,
            work_height=h,
            ruler=cal,
            rgb_work=rgb_work,
            isnet_tensor=isnet_tensor,
            white_glove_mask=white_glove,
            ex_small=ex_small,
            load_ms=(t1 - t0) * 1000.0,
            ruler_ms=(t2 - t1) * 1000.0,
            prep_ms=(t3 - t2) * 1000.0,
        )

    def _stage2a_isnet_infer(self, prep: _PreparedInput) -> tuple[np.ndarray, float]:
        """Pure ISNet ONNX inference — zero CPU postprocessing or TTA stall on session threads."""
        t0 = time.perf_counter()
        pred = self._isnet.run_single(prep.isnet_tensor)
        return pred, (time.perf_counter() - t0) * 1000.0

    def _stage2b_post_and_tta(
        self,
        prep: _PreparedInput,
        pred: np.ndarray,
        seg_infer_ms: float,
        extract_reid: bool,
    ) -> tuple[FastMeasurementItem, np.ndarray | None]:
        """Post-process ISNet alpha, compute native-equiv area & 384px crop, and pack TTA views."""
        t0 = time.perf_counter()
        mi, ma = float(pred.min()), float(pred.max())
        inv_range = 255.0 / max(ma - mi, 1e-6)
        pred_u8 = np.clip((pred - mi) * inv_range, 0.0, 255.0).astype(np.uint8)
        alpha = cv2.resize(
            pred_u8, (prep.work_width, prep.work_height), interpolation=cv2.INTER_LINEAR
        )
        fg = (alpha > 127) & (~prep.white_glove_mask)
        coral_small = _keep_primary_coral_component(fg, exclude_mask=prep.ex_small)
        coral_small = _fill_small_polyp_holes(coral_small, max_hole_frac=0.0015)

        # Native-resolution equivalent area & bbox without 4000x3000 mask allocation
        sx_scale = prep.img_width / float(prep.work_width)
        sy_scale = prep.img_height / float(prep.work_height)
        area_px = int(round(float(coral_small.sum()) * sx_scale * sy_scale))
        bx, by, bw, bh = cv2.boundingRect(coral_small.astype(np.uint8))
        bbox = (
            (
                int(round(bx * sx_scale)),
                int(round(by * sy_scale)),
                min(prep.img_width - 1, int(round((bx + bw) * sx_scale))),
                min(prep.img_height - 1, int(round((by + bh) * sy_scale))),
            )
            if (bw > 0 and bh > 0)
            else None
        )
        px_cm = prep.ruler.px_per_cm
        area_cm2 = (
            float(area_px) / float(px_cm * px_cm)
            if (px_cm is not None and px_cm > 0 and area_px > 0)
            else None
        )
        t1 = time.perf_counter()

        # Zero-redundant 384x384 masked crop directly from work-res RGB + mask
        masked_crop, masked_mask = fast_make_masked_crop(
            prep.rgb_work, coral_small, size=self.crop_size
        )
        u8_tta: np.ndarray | None = None
        if extract_reid and self._reid is not None:
            views = fast_generate_tta_views(masked_crop, masked_mask, mode=self.tta_mode)
            u8_tta = self._reid.views_to_u8_nchw(views)
        t2 = time.perf_counter()

        seg_ms = seg_infer_ms + (t1 - t0) * 1000.0 + prep.prep_ms
        crop_ms = (t2 - t1) * 1000.0
        item = FastMeasurementItem(
            image_path=prep.image_path,
            filename=prep.filename,
            img_width=prep.img_width,
            img_height=prep.img_height,
            ruler=prep.ruler,
            ruler_type=prep.ruler.ruler_type,
            px_per_cm=prep.ruler.px_per_cm,
            ruler_confidence=prep.ruler.confidence,
            seg_model="isnet_general_use",
            mask_small=coral_small,
            bbox=bbox,
            area_px=area_px,
            area_cm2=area_cm2,
            masked_crop=masked_crop,
            masked_mask=masked_mask,
            load_ms=prep.load_ms,
            ruler_ms=prep.ruler_ms,
            seg_ms=seg_ms,
            crop_ms=crop_ms,
            reid_ms=0.0,
            total_item_ms=prep.load_ms + prep.ruler_ms + seg_ms + crop_ms,
        )
        return item, u8_tta

    # --- Public processing APIs ---

    def process_image(
        self,
        image_path: Path | str,
        *,
        ruler_hint: str | None = None,
        extract_reid: bool | None = None,
    ) -> FastMeasurementItem:
        """Process a single coral image end-to-end."""
        do_reid = self.enable_reid if extract_reid is None else (extract_reid and self._reid is not None)
        prep = self._stage1_load_and_ruler(0, image_path, ruler_hint=ruler_hint)
        pred, infer_ms = self._stage2a_isnet_infer(prep)
        item, u8_tta = self._stage2b_post_and_tta(prep, pred, infer_ms, extract_reid=do_reid)
        if do_reid and self._reid is not None and u8_tta is not None and item.masked_mask is not None:
            t0 = time.perf_counter()
            mv, pt = self._reid.extract_fused_u8_batches([u8_tta], [item.masked_mask])
            item.reid_ms = (time.perf_counter() - t0) * 1000.0
            item.reid_multiview_embs = mv[0]
            item.reid_patch_tokens = pt[0]
            item.total_item_ms += item.reid_ms
        return item

    def process_batch(
        self,
        image_paths: Sequence[Path | str],
        *,
        ruler_hint: str | None = None,
        extract_reid: bool | None = None,
        on_item_done: Callable[[int, int, FastMeasurementItem], None] | None = None,
    ) -> FastBatchResult:
        """Process a folder/batch of coral images with 4-stage producer-consumer pipelining.

        Overlaps:
        - Stage 1 (I/O threads): EXIF-safe JPEG decode + ``ruler.py`` + ISNet tensor prep
        - Stage 2a (ISNet pool): Pure ONNX Runtime CoreML/CPU segmentation (zero CPU stall!)
        - Stage 2b (Post/TTA threads): Mask cleanup + ``area_cm2`` + 384px crop + TTA views
        - Stage 3 (Re-ID thread): Fused batched DINOv2-S global + foreground patch tokens
        """
        n_total = len(image_paths)
        do_reid = self.enable_reid if extract_reid is None else (extract_reid and self._reid is not None)
        t_wall0 = time.perf_counter()

        if n_total == 0:
            return FastBatchResult(
                items=[],
                mode=self.mode,
                device_seg=self.device_seg,
                device_reid=self.device_reid,
                tta_mode=self.tta_mode,
                wall_ms=0.0,
                per_image_wall_ms=0.0,
            )

        results: list[FastMeasurementItem | None] = [None] * n_total
        errors: list[BaseException] = []
        done_count = 0
        done_lock = threading.Lock()

        def _notify(item: FastMeasurementItem) -> None:
            nonlocal done_count
            if on_item_done is not None:
                with done_lock:
                    done_count += 1
                    cur = done_count
                on_item_done(cur, n_total, item)

        prev_cv_threads = cv2.getNumThreads()
        cv2.setNumThreads(1)
        try:
            # Stage queues
            prep_q: queue.Queue[_PreparedInput | None] = queue.Queue(
                maxsize=max(4, self.io_workers * 2)
            )
            post_q: queue.Queue[tuple[_PreparedInput, np.ndarray, float] | None] = queue.Queue(
                maxsize=max(4, self.post_workers * 2)
            )
            reid_q_maxsize = (
                max(8, self._isnet.n_sessions * 4) if (do_reid and self.overlap_reid) else 0
            )
            reid_q: queue.Queue[tuple[int, FastMeasurementItem, np.ndarray] | None] = queue.Queue(
                maxsize=reid_q_maxsize
            )

            # Stage 1: Producer pool (EXIF-safe load + ruler + tensor prep)
            def _producer_thread() -> None:
                try:
                    with ThreadPoolExecutor(
                        max_workers=self.io_workers, thread_name_prefix="polyp-io"
                    ) as io_pool:
                        futs = [
                            io_pool.submit(self._stage1_load_and_ruler, i, p, ruler_hint)
                            for i, p in enumerate(image_paths)
                        ]
                        for fut in futs:
                            prep_q.put(fut.result())
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    for _ in range(self._isnet.n_sessions):
                        prep_q.put(None)

            # Stage 2a: Pure ISNet ONNX inference workers (zero postproc/TTA stall!)
            seg_done_barrier = threading.Barrier(self._isnet.n_sessions)

            def _seg_worker() -> None:
                try:
                    while True:
                        prep = prep_q.get()
                        if prep is None:
                            break
                        pred, infer_ms = self._stage2a_isnet_infer(prep)
                        post_q.put((prep, pred, infer_ms))
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    try:
                        if seg_done_barrier.wait() == 0:
                            for _ in range(self.post_workers):
                                post_q.put(None)
                    except threading.BrokenBarrierError:
                        for _ in range(self.post_workers):
                            post_q.put(None)

            # Stage 2b: Parallel mask postproc + 384px masked crop + TTA generation
            post_done_barrier = threading.Barrier(self.post_workers)

            def _post_worker() -> None:
                try:
                    while True:
                        pkg = post_q.get()
                        if pkg is None:
                            break
                        prep, pred, infer_ms = pkg
                        item, u8_tta = self._stage2b_post_and_tta(
                            prep, pred, infer_ms, extract_reid=do_reid
                        )
                        if do_reid and u8_tta is not None:
                            reid_q.put((prep.idx, item, u8_tta))
                        else:
                            results[prep.idx] = item
                            _notify(item)
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    try:
                        if post_done_barrier.wait() == 0 and do_reid:
                            reid_q.put(None)
                    except threading.BrokenBarrierError:
                        if do_reid:
                            reid_q.put(None)

            # Stage 3: Overlapped batched DINOv2-S Re-ID consumer
            def _reid_consumer() -> None:
                assert self._reid is not None
                n_views = len(_TTA_ANGLES.get(self.tta_mode, (0.0,))) + (
                    4 if self.tta_mode in ("rot12_persp", "small_rot5_persp") else 0
                )
                max_imgs_per_chunk = max(1, self._reid.batch_size // max(1, n_views))
                pending: list[tuple[int, FastMeasurementItem, np.ndarray]] = []

                def _flush(chunk: list[tuple[int, FastMeasurementItem, np.ndarray]]) -> None:
                    if not chunk:
                        return
                    t0 = time.perf_counter()
                    u8_list = [c[2] for c in chunk]
                    m_list = [c[1].masked_mask for c in chunk]  # type: ignore[misc]
                    mv, pts = self._reid.extract_fused_u8_batches(u8_list, m_list)  # type: ignore[arg-type]
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    per_ms = dt_ms / float(len(chunk))
                    for k, (idx_k, item_k, _) in enumerate(chunk):
                        item_k.reid_multiview_embs = mv[k]
                        item_k.reid_patch_tokens = pts[k]
                        item_k.reid_ms = per_ms
                        item_k.total_item_ms += per_ms
                        results[idx_k] = item_k
                        _notify(item_k)

                try:
                    while True:
                        entry = reid_q.get()
                        if entry is None:
                            _flush(pending)
                            pending.clear()
                            break
                        pending.append(entry)
                        while len(pending) < max_imgs_per_chunk:
                            try:
                                nxt = reid_q.get_nowait()
                            except queue.Empty:
                                break
                            if nxt is None:
                                _flush(pending)
                                pending.clear()
                                return
                            pending.append(nxt)
                        if len(pending) >= max_imgs_per_chunk or self.mode == "cpu_only":
                            _flush(pending)
                            pending.clear()
                except BaseException as exc:
                    errors.append(exc)

            t_prod = threading.Thread(target=_producer_thread, name="polyp-prod", daemon=True)
            seg_threads = [
                threading.Thread(target=_seg_worker, name=f"polyp-seg-{k}", daemon=True)
                for k in range(self._isnet.n_sessions)
            ]
            post_threads = [
                threading.Thread(target=_post_worker, name=f"polyp-post-{k}", daemon=True)
                for k in range(self.post_workers)
            ]
            t_reid = (
                threading.Thread(target=_reid_consumer, name="polyp-reid", daemon=True)
                if (do_reid and self.overlap_reid)
                else None
            )

            t_prod.start()
            for t in seg_threads:
                t.start()
            for t in post_threads:
                t.start()
            if t_reid is not None:
                t_reid.start()

            t_prod.join()
            for t in seg_threads:
                t.join()
            for t in post_threads:
                t.join()
            if t_reid is not None:
                t_reid.join()
            elif do_reid and self._reid is not None and not errors:
                buffered: list[tuple[int, FastMeasurementItem, np.ndarray]] = []
                while True:
                    entry = reid_q.get()
                    if entry is None:
                        break
                    buffered.append(entry)
                buffered.sort(key=lambda x: x[0])
                t0 = time.perf_counter()
                mv, pts = self._reid.extract_fused_u8_batches(
                    [b[2] for b in buffered],
                    [b[1].masked_mask for b in buffered],  # type: ignore[misc]
                )
                dt_ms = (time.perf_counter() - t0) * 1000.0
                per_ms = dt_ms / max(1, len(buffered))
                for k, (idx_k, item_k, _) in enumerate(buffered):
                    item_k.reid_multiview_embs = mv[k]
                    item_k.reid_patch_tokens = pts[k]
                    item_k.reid_ms = per_ms
                    item_k.total_item_ms += per_ms
                    results[idx_k] = item_k
                    _notify(item_k)
        finally:
            cv2.setNumThreads(prev_cv_threads)

        if errors:
            raise errors[0]

        items = [r for r in results if r is not None]
        wall_ms = (time.perf_counter() - t_wall0) * 1000.0
        stage_sum = {
            "load_ms": round(sum(it.load_ms for it in items), 2),
            "ruler_ms": round(sum(it.ruler_ms for it in items), 2),
            "seg_ms": round(sum(it.seg_ms for it in items), 2),
            "crop_ms": round(sum(it.crop_ms for it in items), 2),
            "reid_ms": round(sum(it.reid_ms for it in items), 2),
        }
        stage_mean = {k: round(v / max(1, len(items)), 2) for k, v in stage_sum.items()}

        return FastBatchResult(
            items=items,
            mode=self.mode,
            device_seg=self.device_seg,
            device_reid=self.device_reid,
            tta_mode=self.tta_mode,
            wall_ms=round(wall_ms, 2),
            per_image_wall_ms=round(wall_ms / max(1, len(items)), 2),
            stage_mean_ms=stage_mean,
            stage_sum_ms=stage_sum,
        )

    def extract_reid_batch(
        self,
        crops: np.ndarray | Sequence[np.ndarray],
        masks: np.ndarray | Sequence[np.ndarray],
        *,
        tta_mode: str | None = None,
        fg_threshold: float = 0.20,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Fused single-pass extraction of multi-view embeddings + foreground patch tokens."""
        if self._reid is None:
            raise RuntimeError("Re-ID extractor is disabled on this FastCoralPipeline instance")
        mode_use = tta_mode or self.tta_mode
        n = len(crops)

        def _prep_one(i: int) -> np.ndarray:
            views = fast_generate_tta_views(crops[i], masks[i], mode=mode_use)
            return self._reid.views_to_u8_nchw(views)  # type: ignore[union-attr]

        with ThreadPoolExecutor(max_workers=self.io_workers) as ex:
            u8_list = list(ex.map(_prep_one, range(n)))
        return self._reid.extract_fused_u8_batches(u8_list, list(masks), fg_threshold=fg_threshold)

    def extract_images_fast(self, images_rgb: Sequence[np.ndarray] | np.ndarray) -> np.ndarray:
        """Fast single-view L2-normalized embedding extraction (used for MetricHead augmentations)."""
        if self._reid is None:
            raise RuntimeError("Re-ID extractor is disabled on this FastCoralPipeline instance")
        n = len(images_rgb)
        if n == 0:
            return np.zeros((0, self._reid.embed_dim), dtype=np.float32)
        u8 = self._reid.views_to_u8_nchw(images_rgb)
        chunks: list[np.ndarray] = []
        with self._reid._lock, torch.inference_mode():
            for s in range(0, n, self._reid.batch_size):
                e = min(n, s + self._reid.batch_size)
                x_u8 = torch.from_numpy(u8[s:e]).to(device=self._reid.device)
                x = x_u8.to(dtype=self._reid.dtype) * self._reid.inv_255_std + self._reid.neg_mean_div_std
                feats = self._reid.model(x)
                chunks.append(F.normalize(feats.float(), p=2, dim=-1).cpu().numpy())
        return np.concatenate(chunks, axis=0).astype(np.float32)

    def match_batch_hungarian(
        self,
        batch_result: FastBatchResult,
        gallery_embs: np.ndarray,
        gallery_patch_tokens: list[np.ndarray] | None,
        gallery_ids: list[str],
        gallery_months: np.ndarray,
        gallery_areas: np.ndarray,
        query_month: float,
        metric_head: CosineMetricHead | None = None,
        unique_corals: list[str] | None = None,
        use_csls: bool = True,
        area_weight: float = 0.20,
        sigma_log: float = 0.34,
    ) -> tuple[np.ndarray, list[str], list[str], float]:
        """Run Winner-Lite CSLS + batch-centered area prior + Hungarian 1:1 on a batch result.

        Returns ``(sim_matrix, hungarian_preds, gallery_corals, elapsed_ms)``.
        """
        t0 = time.perf_counter()
        corals = unique_corals or sorted(set(gallery_ids))
        q_embs = np.stack([it.reid_multiview_embs for it in batch_result.items], axis=0)  # type: ignore[arg-type]
        q_areas = np.array(
            [it.area_cm2 if it.area_cm2 is not None else np.nan for it in batch_result.items],
            dtype=np.float64,
        )

        if metric_head is not None:
            dev = next(metric_head.parameters()).device
            metric_head.eval()
            with torch.inference_mode():
                g_t = torch.from_numpy(gallery_embs).float().to(dev)
                q_t = torch.from_numpy(q_embs).float().to(dev)
                ng, vg, d = g_t.shape
                nq, vq, _ = q_t.shape
                g_proj = metric_head.embed(g_t.reshape(-1, d)).reshape(ng, vg, d).cpu().numpy()
                q_proj_t = metric_head.embed(q_t.reshape(-1, d)).reshape(nq, vq, d)
                q_proj = q_proj_t.cpu().numpy()
                w_cls = F.normalize(metric_head.class_weight, p=2, dim=-1)
                cls_scores = torch.einsum("qvd,cd->qvc", q_proj_t, w_cls).max(dim=1).values.cpu().numpy()
            emb_scores, _ = score_gallery_query(
                q_embs=q_proj,
                g_embs=g_proj,
                gallery_ids=gallery_ids,
                gallery_months=gallery_months,
                query_month=query_month,
                unique_corals=corals,
                view_mode="max",
                agg="recency_blend",
            )
            sim = 0.55 * cls_scores + 0.45 * emb_scores
        else:
            sim, _ = score_gallery_query(
                q_embs=q_embs,
                g_embs=gallery_embs,
                gallery_ids=gallery_ids,
                gallery_months=gallery_months,
                query_month=query_month,
                unique_corals=corals,
                view_mode="max",
                agg="recency_blend",
            )

        if gallery_patch_tokens is not None and all(
            it.reid_patch_tokens is not None for it in batch_result.items
        ):
            q_pts = [it.reid_patch_tokens for it in batch_result.items]  # type: ignore[misc]
            p_sim_qg = pairwise_patch_chamfer_similarity(q_pts, gallery_patch_tokens, top_frac=0.50)  # type: ignore[arg-type]
            ids_arr = np.array(gallery_ids)
            p_scores = np.zeros((len(q_pts), len(corals)), dtype=np.float32)
            for j, cid in enumerate(corals):
                idx = np.where(ids_arr == cid)[0]
                sub = p_sim_qg[:, idx]
                months = gallery_months[idx]
                latest_col = int(np.argmax(months))
                dt = np.maximum(0.0, query_month - months)
                w = np.exp(-0.20 * dt)
                rec_avg = sub @ (w / (w.sum() + 1e-8))
                p_scores[:, j] = 0.45 * sub[:, latest_col] + 0.35 * sub.max(axis=1) + 0.20 * rec_avg
            sim = 0.75 * sim + 0.25 * p_scores

        if use_csls:
            sim = apply_csls(sim, k=3)

        if area_weight > 0.0:
            # Batch-centered biological area prior (zero GT leakage)
            valid_q = q_areas[np.isfinite(q_areas) & (q_areas > 0)]
            q_med = float(np.median(np.log(valid_q))) if len(valid_q) > 0 else 0.0
            q_rel = np.log(np.maximum(q_areas, 0.1)) - q_med

            # Compute gallery per-month median log area
            g_months_u = sorted(set(float(m) for m in gallery_months))
            g_med_by_m: dict[float, float] = {}
            for m_val in g_months_u:
                sub_a = gallery_areas[gallery_months == m_val].astype(np.float64)
                val_a = sub_a[np.isfinite(sub_a) & (sub_a > 0)]
                g_med_by_m[m_val] = float(np.median(np.log(val_a))) if len(val_a) > 0 else 0.0

            ids_arr = np.array(gallery_ids)
            prior = np.zeros((len(q_areas), len(corals)), dtype=np.float32)
            for j, cid in enumerate(corals):
                idx = np.where(ids_arr == cid)[0]
                order = idx[np.argsort(gallery_months[idx])]
                rels = [
                    math.log(max(float(gallery_areas[k]), 0.1)) - g_med_by_m[float(gallery_months[k])]
                    for k in order
                    if np.isfinite(gallery_areas[k]) and gallery_areas[k] > 0
                ]
                if not rels:
                    continue
                g_rel = 0.65 * rels[-1] + 0.35 * float(np.mean(rels))
                for i in range(len(q_areas)):
                    if not np.isfinite(q_areas[i]) or q_areas[i] <= 0:
                        continue
                    z = (q_rel[i] - g_rel) / sigma_log
                    prior[i, j] = float(2.0 * math.exp(-0.5 * z * z) - 1.0)
            sim = sim + float(area_weight) * prior

        hung_preds = hungarian_batch_match(sim, corals)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        batch_result.hungarian_ms = round(elapsed_ms, 2)
        return sim.astype(np.float32), hung_preds, corals, elapsed_ms

    def close(self) -> None:
        """Release ONNX sessions, PyTorch weights, and thread pools cleanly."""
        self._warmup_executor.shutdown(wait=False)
        self._isnet.close()
        if self._reid is not None:
            self._reid.release()
            self._reid = None
