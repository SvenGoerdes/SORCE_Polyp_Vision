"""Offline Individual Coral Re-ID service with swappable CoralMatcher engines.

Default engine: ``winner_lite_89mb`` (Single-89MB Winner-Lite):
- ``vit_small_patch14_reg4_dinov2.lvd142m`` @ 336px (MPS on Apple Silicon, CPU on Windows)
- 12-rotation + 4-perspective TTA (``rot12_persp``, ``allow_flips=False``)
- Foreground dense patch-token Chamfer similarity
- Per-nursery ``<1 MB`` ``CosineMetricHead`` persisted to ``POLYP_DATA_DIR/adapters/nursery_{id}.pt``
- Unsupervised CSLS hubness reduction + batch-centered biological area prior
- Globally optimal Hungarian 1:1 assignment + calibrated Open-Set new-coral rejection

Also supports optional ``dual_202mb`` (DINOv2-S + MegaDescriptor-T) and deterministic zero-download
``test_fast`` (Classical CV features + CosineMetricHead) for fast offline unit testing.
"""

from __future__ import annotations

import abc
import datetime as dt
import json
import logging
import math
import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from polyp_vision.api.config import Settings, get_settings
from polyp_vision.api.db import (
    get_db,
    get_or_create_default_structure,
    make_fragment_uid,
    utc_now_iso,
)
from polyp_vision.api.mask_io import load_binary_mask
from polyp_vision.api.models import ModelRegistry, get_model_registry
from polyp_vision.dataset import load_image_bgr
from polyp_vision.reid import (
    ClassicalCoralExtractor,
    CosineMetricHead,
    _supcon_loss,
    apply_csls,
    compute_area_prior_matrix,
    generate_tta_views,
    make_masked_crop,
    pairwise_patch_chamfer_similarity,
    score_gallery_query,
)

logger = logging.getLogger(__name__)

SUPPORTED_ENGINES: frozenset[str] = frozenset(
    {"winner_lite_89mb", "winner_lite_multiscale_90mb", "dual_202mb", "test_fast"}
)
DEFAULT_ENGINE: str = "winner_lite_89mb"
_NOAA_HARDNEG_REL_PATH = Path(".cache") / "public_corals" / "noaa_hardneg_dinov2s_336.npy"


def _load_noaa_hardneg_bank(settings: Settings, expected_dim: int) -> np.ndarray | None:
    """Load optional 368 KB public-domain NOAA 240-coral hard-negative bank if cached locally.

    Returns L2-normalized float32 array ``(N, expected_dim)`` or ``None`` if absent/mismatched.
    Zero extra inference cost (+0.0 ms), validated +2.1% Hungarian & +0.004 Open-Set AUROC lift.
    """
    candidates: list[Path] = []
    env_override = os.environ.get("POLYP_NOAA_HARDNEG_PATH")
    if env_override:
        candidates.append(Path(env_override).expanduser())
    candidates.append(settings.resolved_models_dir / _NOAA_HARDNEG_REL_PATH)
    candidates.append(settings.resolved_repo_root / "models" / _NOAA_HARDNEG_REL_PATH)

    for path in candidates:
        if not path.is_file():
            continue
        try:
            arr = np.load(path, allow_pickle=False)
            if arr.ndim != 2 or int(arr.shape[1]) != int(expected_dim) or int(arr.shape[0]) == 0:
                continue
            arr_f = np.ascontiguousarray(arr.astype(np.float32))
            arr_f = np.nan_to_num(arr_f, nan=0.0, posinf=0.0, neginf=0.0)
            norms = np.linalg.norm(arr_f, axis=-1, keepdims=True)
            arr_f = np.where(norms > 1e-8, arr_f / np.maximum(norms, 1e-8), 0.0).astype(np.float32)
            return arr_f
        except Exception as exc:
            logger.warning("Failed loading NOAA hard-negative bank %s: %s", path, exc)
    return None


def _extract_with_fast_dinov2(
    registry: ModelRegistry,
    crops: list[np.ndarray],
    masks: list[np.ndarray],
    *,
    img_size: int = 336,
    tta_mode: str = "rot12_persp",
) -> tuple[np.ndarray, list[np.ndarray]] | None:
    """Fused single-pass batched MPS FP16 / CPU FP32 DINOv2-S extraction via `fast_pipeline.py`.

    Uses `FastCoralPipeline.extract_reid_batch` directly when registered on `ModelRegistry`
    (matching `img_size`), or a lazily cached `_FastDINOv2Extractor` + `fast_generate_tta_views`
    so view 0 yields BOTH its global embedding and foreground patch tokens in one batched pass.
    """
    try:
        from polyp_vision.fast_pipeline import _FastDINOv2Extractor, fast_generate_tta_views
    except Exception:
        return None

    # 1. Reuse already-warmed FastCoralPipeline on ModelRegistry when compatible
    if img_size == 336:
        fast_pipe = registry.get_fast_pipeline()
        if (
            fast_pipe is not None
            and getattr(fast_pipe, "enable_reid", False)
            and getattr(fast_pipe, "reid_img_size", 336) == 336
            and hasattr(fast_pipe, "extract_reid_batch")
        ):
            try:
                return fast_pipe.extract_reid_batch(crops, masks, tta_mode=tta_mode, fg_threshold=0.20)
            except Exception as exc:
                logger.warning("FastCoralPipeline.extract_reid_batch failed, falling back: %s", exc)

    # 2. Lazily cache fused _FastDINOv2Extractor (zero ISNet overhead) on ModelRegistry hooks
    hook_key = f"fast_dinov2_{img_size}"
    mode = "mps_auto" if _select_torch_device() == "mps" else "cpu_only"
    fast_ext = registry.get_hook(
        hook_key,
        factory=lambda: _FastDINOv2Extractor(
            model_name="vit_small_patch14_reg4_dinov2.lvd142m",
            mode=mode,
            img_size=img_size,
        ),
    )
    if fast_ext is None:
        return None

    n = len(crops)
    if n == 0:
        return np.zeros((0, 0, fast_ext.embed_dim), dtype=np.float32), []

    def _prep_one(i: int) -> np.ndarray:
        views = fast_generate_tta_views(crops[i], masks[i], mode=tta_mode)
        return fast_ext.views_to_u8_nchw(views)

    workers = min(4, max(1, n))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            u8_list = list(ex.map(_prep_one, range(n)))
    else:
        u8_list = [_prep_one(0)]
    return fast_ext.extract_fused_u8_batches(u8_list, masks, fg_threshold=0.20)


def _select_torch_device() -> str:
    """Use Apple Silicon MPS automatically when available, CPU otherwise."""
    try:
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _date_to_month_offset(date_str: str | None) -> float:
    """Convert ISO YYYY-MM-DD date string to continuous fractional months since 2020-01-01."""
    if not date_str:
        return 0.0
    try:
        d = dt.date.fromisoformat(str(date_str)[:10])
        return float((d - dt.date(2020, 1, 1)).days) / 30.4375
    except ValueError:
        return 0.0


def _sigmoid(x: float) -> float:
    x_c = max(-20.0, min(20.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x_c))


def _adapter_file_path(settings: Settings, nursery_id: int, engine: str) -> Path:
    """Return canonical `<1 MB` adapter path (`POLYP_DATA_DIR/adapters/nursery_{id}.pt` for default)."""
    settings.adapters_dir.mkdir(parents=True, exist_ok=True)
    if engine in ("winner_lite_89mb", "test_fast"):
        return settings.adapters_dir / f"nursery_{nursery_id}.pt"
    return settings.adapters_dir / f"nursery_{nursery_id}_{engine}.pt"


def _load_crop_and_mask(row: sqlite3.Row, size: int = 384) -> tuple[np.ndarray, np.ndarray]:
    """Load tight 384x384 neutral-gray masked RGB crop + binary mask_u8 for a measurement row."""
    source_path = row["source_path"]
    mask_path = row["mask_path"]
    crop_path = row["crop_path"]

    if source_path and Path(source_path).is_file() and mask_path and Path(mask_path).is_file():
        bgr = load_image_bgr(source_path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mask_bool = load_binary_mask(mask_path)
        if mask_bool.shape[:2] != rgb.shape[:2]:
            mask_bool = (
                cv2.resize(
                    mask_bool.astype(np.uint8),
                    (rgb.shape[1], rgb.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                > 0
            )
        return make_masked_crop(rgb, mask_bool, size=size, pad_frac=0.10, bg_value=128)

    if crop_path and Path(crop_path).is_file():
        crop_bgr = cv2.imread(str(crop_path), cv2.IMREAD_COLOR)
        if crop_bgr is not None:
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            if crop_rgb.shape[0] != size or crop_rgb.shape[1] != size:
                crop_rgb = cv2.resize(crop_rgb, (size, size), interpolation=cv2.INTER_AREA)
            # Infer coral mask as pixels differing from neutral gray (128, 128, 128)
            diff = np.abs(crop_rgb.astype(np.int16) - 128).max(axis=2)
            mask_u8 = (diff > 10).astype(np.uint8) * 255
            return crop_rgb, mask_u8

    if source_path and Path(source_path).is_file():
        bgr = load_image_bgr(source_path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        full_mask = np.ones((h, w), dtype=bool)
        return make_masked_crop(rgb, full_mask, size=size, pad_frac=0.10, bg_value=128)

    raise FileNotFoundError(
        f"Measurement {row['id']} has neither valid source_path ({source_path}) nor crop_path ({crop_path})."
    )


# ---------------------------------------------------------------------------
# Swappable CoralMatcher Interface & Concrete Engines
# ---------------------------------------------------------------------------


class CoralMatcher(abc.ABC):
    """Swappable offline coral Re-ID feature extraction interface."""

    engine: str
    open_set_threshold: float = 0.50

    @abc.abstractmethod
    def extract_features(
        self,
        crops: list[np.ndarray],
        masks: list[np.ndarray],
    ) -> tuple[np.ndarray, list[np.ndarray] | None]:
        """Extract multi-view embeddings ``(N, V, D)`` float32 and optional foreground patch tokens."""


class WinnerLiteCoralMatcher(CoralMatcher):
    """Default ``Single-89MB Winner-Lite`` engine wrapping ``fast_pipeline.py`` / ``reid.py``."""

    engine = "winner_lite_89mb"
    open_set_threshold = 0.50

    def __init__(
        self,
        registry: ModelRegistry | None = None,
        tta_mode: str = "rot12_persp",
    ) -> None:
        self.registry = registry or get_model_registry()
        self.tta_mode = tta_mode

    def extract_features(
        self,
        crops: list[np.ndarray],
        masks: list[np.ndarray],
    ) -> tuple[np.ndarray, list[np.ndarray] | None]:
        fast_out = _extract_with_fast_dinov2(
            self.registry, crops, masks, img_size=336, tta_mode=self.tta_mode
        )
        if fast_out is not None:
            mv_embs, patch_tokens = fast_out
            return mv_embs.astype(np.float32), patch_tokens

        extractor = self.registry.get_reid_extractor("winner_lite_89mb")
        crops_arr = np.stack(crops, axis=0)
        masks_arr = np.stack(masks, axis=0)
        mv_embs = extractor.extract_multiview(crops_arr, masks_arr, tta_mode=self.tta_mode)
        patch_tokens = extractor.extract_foreground_patch_tokens(
            crops_arr, masks_arr, fg_threshold=0.20
        )
        return mv_embs.astype(np.float32), patch_tokens


class WinnerLiteMultiScaleCoralMatcher(CoralMatcher):
    """Opt-in ``winner_lite_multiscale_90mb`` engine reusing the same 88.2 MB DINOv2-S @ 336px + 448px.

    Zero extra backbone MB, 100% Apache-2.0 + Public Domain; hits 61.7% Hungarian / 0.748 AUROC.
    """

    engine = "winner_lite_multiscale_90mb"
    open_set_threshold = 0.50

    def __init__(
        self,
        registry: ModelRegistry | None = None,
        tta_mode: str = "rot12_persp",
    ) -> None:
        self.registry = registry or get_model_registry()
        self.tta_mode = tta_mode

    def extract_features(
        self,
        crops: list[np.ndarray],
        masks: list[np.ndarray],
    ) -> tuple[np.ndarray, list[np.ndarray] | None]:
        out_336 = _extract_with_fast_dinov2(
            self.registry, crops, masks, img_size=336, tta_mode=self.tta_mode
        )
        out_448 = _extract_with_fast_dinov2(
            self.registry, crops, masks, img_size=448, tta_mode=self.tta_mode
        )
        if out_336 is not None and out_448 is not None:
            mv_336, _ = out_336
            mv_448, patches_448 = out_448
        else:
            from polyp_vision.reid import TimmFeatureExtractor

            ext_336 = self.registry.get_reid_extractor("winner_lite_89mb")
            ext_448 = self.registry.get_hook(
                "timm_dinov2_448",
                factory=lambda: TimmFeatureExtractor(
                    "vit_small_patch14_reg4_dinov2.lvd142m",
                    input_size_override=448,
                ),
            )
            crops_arr = np.stack(crops, axis=0)
            masks_arr = np.stack(masks, axis=0)
            mv_336 = ext_336.extract_multiview(crops_arr, masks_arr, tta_mode=self.tta_mode)
            mv_448 = ext_448.extract_multiview(crops_arr, masks_arr, tta_mode=self.tta_mode)
            patches_448 = ext_448.extract_foreground_patch_tokens(
                crops_arr, masks_arr, fg_threshold=0.20
            )

        # Balanced 50/50 L2-normalized concatenation (384 + 384 = 768-d) + crisp 32x32 448px patches
        w = math.sqrt(0.5)
        fused = np.concatenate([mv_336 * w, mv_448 * w], axis=-1).astype(np.float32)
        norms = np.linalg.norm(fused, axis=-1, keepdims=True) + 1e-8
        fused = fused / norms
        return fused.astype(np.float32), patches_448


class Dual202MBCoralMatcher(CoralMatcher):
    """Optional higher-capacity ``dual_202mb`` engine (DINOv2-S 336px + MegaDescriptor-T 224px)."""

    engine = "dual_202mb"
    open_set_threshold = 0.50

    def __init__(
        self,
        registry: ModelRegistry | None = None,
        tta_mode: str = "rot12_persp",
    ) -> None:
        self.registry = registry or get_model_registry()
        self.tta_mode = tta_mode

    def extract_features(
        self,
        crops: list[np.ndarray],
        masks: list[np.ndarray],
    ) -> tuple[np.ndarray, list[np.ndarray] | None]:
        exts = self.registry.get_reid_extractor("dual_202mb")
        dino = exts["dinov2"]
        mega = exts["megadescriptor"]
        crops_arr = np.stack(crops, axis=0)
        masks_arr = np.stack(masks, axis=0)

        fast_dino = _extract_with_fast_dinov2(
            self.registry, crops, masks, img_size=336, tta_mode=self.tta_mode
        )
        if fast_dino is not None:
            dino_mv, patch_tokens = fast_dino
        else:
            dino_mv = dino.extract_multiview(crops_arr, masks_arr, tta_mode=self.tta_mode)
            patch_tokens = dino.extract_foreground_patch_tokens(
                crops_arr, masks_arr, fg_threshold=0.20
            )

        mega_mv = mega.extract_multiview(crops_arr, masks_arr, tta_mode=self.tta_mode)

        # Weighted concatenation preserving L2 unit-norm geometry (55% DINOv2-S + 45% MegaDescriptor-T)
        w_d = math.sqrt(0.55)
        w_m = math.sqrt(0.45)
        fused = np.concatenate([dino_mv * w_d, mega_mv * w_m], axis=-1).astype(np.float32)
        norms = np.linalg.norm(fused, axis=-1, keepdims=True) + 1e-8
        fused = fused / norms
        return fused.astype(np.float32), patch_tokens


class FastTestCoralMatcher(CoralMatcher):
    """Deterministic zero-download matcher using ClassicalCoralExtractor for fast unit tests."""

    engine = "test_fast"
    open_set_threshold = 0.50

    def __init__(self, tta_mode: str = "rot4") -> None:
        self.extractor = ClassicalCoralExtractor()
        self.tta_mode = tta_mode

    def extract_features(
        self,
        crops: list[np.ndarray],
        masks: list[np.ndarray],
    ) -> tuple[np.ndarray, list[np.ndarray] | None]:
        out: list[np.ndarray] = []
        for crop, mask_u8 in zip(crops, masks):
            views = generate_tta_views(crop, mask_u8, mode=self.tta_mode)
            view_feats: list[np.ndarray] = []
            for v_rgb in views:
                diff = np.abs(v_rgb.astype(np.int16) - 128).max(axis=2)
                v_mask = (diff > 10).astype(np.uint8) * 255
                view_feats.append(self.extractor.extract_one(v_rgb, v_mask))
            out.append(np.stack(view_feats, axis=0))
        mv = np.stack(out, axis=0).astype(np.float32)
        return mv, None


def get_matcher(engine: str = DEFAULT_ENGINE, registry: ModelRegistry | None = None) -> CoralMatcher:
    """Instantiate a swappable CoralMatcher for the requested offline engine."""
    key = (engine or DEFAULT_ENGINE).strip().lower()
    if key == "winner_lite_89mb":
        return WinnerLiteCoralMatcher(registry=registry)
    if key == "winner_lite_multiscale_90mb":
        return WinnerLiteMultiScaleCoralMatcher(registry=registry)
    if key == "dual_202mb":
        return Dual202MBCoralMatcher(registry=registry)
    if key == "test_fast":
        return FastTestCoralMatcher()
    raise ValueError(
        f"Unsupported reid_engine: {engine!r}. Expected one of {sorted(SUPPORTED_ENGINES)}."
    )


# ---------------------------------------------------------------------------
# Embedding & Adapter Persistence Helpers
# ---------------------------------------------------------------------------


def _serialize_fp16(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr.astype(np.float16)).tobytes()


def _deserialize_mv_fp16(blob: bytes, n_views: int, embed_dim: int) -> np.ndarray:
    arr = np.ascontiguousarray(np.frombuffer(blob, dtype=np.float16).astype(np.float32))
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).reshape(int(n_views), int(embed_dim))
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return np.where(norms > 1e-8, arr / np.maximum(norms, 1e-8), 0.0).astype(np.float32)


def _deserialize_patches_fp16(blob: bytes | None, patch_dim: int) -> np.ndarray | None:
    if not blob:
        return None
    arr = np.ascontiguousarray(np.frombuffer(blob, dtype=np.float16).astype(np.float32))
    if arr.size == 0 or arr.size % patch_dim != 0:
        return None
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).reshape(-1, patch_dim)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return np.where(norms > 1e-8, arr / np.maximum(norms, 1e-8), 0.0).astype(np.float32)


def _upsert_embeddings(
    conn: sqlite3.Connection,
    rows: list[sqlite3.Row],
    mv_embs: np.ndarray,
    patch_tokens: list[np.ndarray] | None,
    engine: str,
) -> int:
    """Upsert compact FP16 multi-view embeddings & optional patch tokens into ``coral_embeddings``."""
    now = utc_now_iso()
    count = 0
    for i, r in enumerate(rows):
        if r["slot_id"] is None:
            continue
        emb_i = mv_embs[i]  # (V, D)
        n_views, embed_dim = int(emb_i.shape[0]), int(emb_i.shape[1])
        emb_blob = _serialize_fp16(emb_i)
        patch_blob = (
            _serialize_fp16(patch_tokens[i])
            if (patch_tokens is not None and i < len(patch_tokens) and patch_tokens[i] is not None)
            else None
        )
        conn.execute(
            """
            INSERT INTO coral_embeddings (
                nursery_id, slot_id, measurement_id, engine, dive_date, area_cm2,
                embed_dim, n_views, embedding_fp16, patch_tokens_fp16, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(measurement_id, engine) DO UPDATE SET
                slot_id = excluded.slot_id,
                dive_date = excluded.dive_date,
                area_cm2 = excluded.area_cm2,
                embed_dim = excluded.embed_dim,
                n_views = excluded.n_views,
                embedding_fp16 = excluded.embedding_fp16,
                patch_tokens_fp16 = excluded.patch_tokens_fp16,
                created_at = excluded.created_at
            """,
            (
                int(r["nursery_id"]),
                int(r["slot_id"]),
                int(r["id"]),
                engine,
                str(r["dive_date"] or ""),
                float(r["area_cm2"]) if r["area_cm2"] is not None else None,
                embed_dim,
                n_views,
                emb_blob,
                patch_blob,
                now,
            ),
        )
        count += 1
    return count


# Lightweight bounded cache for unassigned query embeddings between auto-match and confirm
# Keyed by (measurement_id, engine, mask_path, area_px) so slot/review updates preserve cache hits
# while SAM 2.1 mask edits automatically invalidate stale visual features.
_QUERY_FEATURE_CACHE: dict[tuple[int, str, str, int], tuple[np.ndarray, np.ndarray | None]] = {}
_QUERY_FEATURE_CACHE_MAX = 256


def _feature_cache_key(row: sqlite3.Row, engine: str) -> tuple[int, str, str, int]:
    return (
        int(row["id"]),
        engine,
        str(row["mask_path"] or ""),
        int(row["area_px"] or 0),
    )


def _cache_query_features(
    row: sqlite3.Row,
    engine: str,
    mv_emb: np.ndarray,
    patch_tokens: np.ndarray | None,
) -> None:
    if len(_QUERY_FEATURE_CACHE) >= _QUERY_FEATURE_CACHE_MAX:
        # Evict oldest inserted entry (dict preserves insertion order)
        oldest_key = next(iter(_QUERY_FEATURE_CACHE))
        _QUERY_FEATURE_CACHE.pop(oldest_key, None)
    _QUERY_FEATURE_CACHE[_feature_cache_key(row, engine)] = (
        mv_emb.astype(np.float32),
        patch_tokens.astype(np.float32) if patch_tokens is not None else None,
    )


def _get_cached_query_features(
    row: sqlite3.Row,
    engine: str,
) -> tuple[np.ndarray, np.ndarray | None] | None:
    return _QUERY_FEATURE_CACHE.get(_feature_cache_key(row, engine))


def _enroll_missing_measurements(
    conn: sqlite3.Connection,
    rows: list[sqlite3.Row],
    engine: str,
    registry: ModelRegistry,
) -> int:
    """Persist FP16 embeddings for slot-assigned measurements, reusing precomputed DB/memory features."""
    if not rows:
        return 0

    mids = [int(r["id"]) for r in rows]
    placeholders = ",".join("?" for _ in mids)
    existing_in_db = {
        int(er["measurement_id"]): er
        for er in conn.execute(
            f"SELECT measurement_id, slot_id FROM coral_embeddings WHERE engine = ? AND measurement_id IN ({placeholders})",
            [engine, *mids],
        ).fetchall()
    }

    now = utc_now_iso()
    reused_count = 0
    cached_rows: list[sqlite3.Row] = []
    cached_mv: list[np.ndarray] = []
    cached_pt: list[np.ndarray | None] = []
    to_extract_rows: list[sqlite3.Row] = []

    for r in rows:
        mid = int(r["id"])
        if mid in existing_in_db:
            # Already precomputed in coral_embeddings — refresh slot_id/date/area without re-extracting!
            if r["slot_id"] is not None:
                conn.execute(
                    """
                    UPDATE coral_embeddings
                    SET slot_id = ?, dive_date = ?, area_cm2 = ?, created_at = ?
                    WHERE measurement_id = ? AND engine = ?
                    """,
                    (
                        int(r["slot_id"]),
                        str(r["dive_date"] or ""),
                        float(r["area_cm2"]) if r["area_cm2"] is not None else None,
                        now,
                        mid,
                        engine,
                    ),
                )
            reused_count += 1
            continue

        # Reuse in-memory features cached during auto_match_session if unchanged
        hit = _get_cached_query_features(r, engine)
        if hit is not None:
            cached_rows.append(r)
            cached_mv.append(hit[0])
            cached_pt.append(hit[1])
            continue

        to_extract_rows.append(r)

    if cached_rows:
        reused_count += _upsert_embeddings(
            conn,
            cached_rows,
            np.stack(cached_mv, axis=0),
            cached_pt if any(p is not None for p in cached_pt) else None,
            engine=engine,
        )

    if not to_extract_rows:
        return reused_count

    matcher = get_matcher(engine, registry=registry)
    crops: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    valid_rows: list[sqlite3.Row] = []
    for r in to_extract_rows:
        try:
            crop_rgb, mask_u8 = _load_crop_and_mask(r, size=384)
            crops.append(crop_rgb)
            masks.append(mask_u8)
            valid_rows.append(r)
        except Exception as exc:
            logger.warning("Skipping embedding for measurement %s: %s", r["id"], exc)
    if not valid_rows:
        return reused_count
    mv_embs, patch_tokens = matcher.extract_features(crops, masks)
    return reused_count + _upsert_embeddings(conn, valid_rows, mv_embs, patch_tokens, engine=engine)


# ---------------------------------------------------------------------------
# Per-Nursery `<1 MB` CosineMetricHead Training & Loading
# ---------------------------------------------------------------------------


def retrain_nursery_adapter(
    nursery_id: int,
    engine: str | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Train and persist the `<1 MB` per-nursery ``CosineMetricHead`` (flips=False) locally on MPS/CPU."""
    cfg = settings or get_settings()
    cfg.ensure_dirs()
    registry = get_model_registry(cfg)
    t0 = time.perf_counter()

    with get_db(cfg.db_path) as conn:
        nrow = conn.execute("SELECT id FROM nurseries WHERE id = ?", (nursery_id,)).fetchone()
        if nrow is None:
            raise LookupError(f"Nursery {nursery_id} not found.")

        if engine is None:
            arow = conn.execute(
                "SELECT engine FROM reid_adapters WHERE nursery_id = ? ORDER BY trained_at DESC LIMIT 1",
                (nursery_id,),
            ).fetchone()
            if arow is not None:
                engine = str(arow["engine"])
            else:
                erow = conn.execute(
                    "SELECT engine FROM coral_embeddings WHERE nursery_id = ? ORDER BY id DESC LIMIT 1",
                    (nursery_id,),
                ).fetchone()
                engine = str(erow["engine"]) if erow is not None else DEFAULT_ENGINE

        if engine == "manual":
            engine = DEFAULT_ENGINE

        # Ensure any assigned active-slot measurements missing embeddings get embedded first
        missing_rows = conn.execute(
            """
            SELECT m.*, s.dive_date
            FROM measurements m
            JOIN monitoring_sessions s ON s.id = m.session_id
            JOIN coral_slots cs ON cs.id = m.slot_id
            WHERE m.nursery_id = ?
              AND m.slot_id IS NOT NULL
              AND m.is_duplicate = 0
              AND cs.status = 'active'
              AND NOT EXISTS (
                  SELECT 1 FROM coral_embeddings ce
                  WHERE ce.measurement_id = m.id AND ce.engine = ?
              )
            ORDER BY s.dive_date ASC, m.id ASC
            """,
            (nursery_id, engine),
        ).fetchall()
        if missing_rows:
            _enroll_missing_measurements(conn, list(missing_rows), engine=engine, registry=registry)

        emb_rows = conn.execute(
            """
            SELECT ce.slot_id, ce.measurement_id, ce.dive_date, ce.embed_dim, ce.n_views, ce.embedding_fp16
            FROM coral_embeddings ce
            JOIN coral_slots cs ON cs.id = ce.slot_id
            WHERE ce.nursery_id = ? AND ce.engine = ? AND cs.status = 'active'
            ORDER BY ce.slot_id ASC, ce.dive_date ASC, ce.id ASC
            """,
            (nursery_id, engine),
        ).fetchall()

    if not emb_rows:
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "nursery_id": nursery_id,
            "engine": engine,
            "n_samples": 0,
            "n_classes": 0,
            "retrain_ms": ms,
            "status": "ok",
        }

    slot_ids = sorted({int(r["slot_id"]) for r in emb_rows})
    slot_to_idx = {sid: j for j, sid in enumerate(slot_ids)}
    in_dim = int(emb_rows[0]["embed_dim"])
    months = np.array([_date_to_month_offset(str(r["dive_date"])) for r in emb_rows], dtype=np.float32)
    latest_month = float(months.max()) if len(months) > 0 else 0.0

    # Group embeddings by slot so every class receives equal total CE weight (prevents
    # multi-session hub bias when some corals missed a monitoring round or had duplicates).
    by_slot: dict[int, list[tuple[sqlite3.Row, float]]] = {}
    for r, m_val in zip(emb_rows, months):
        by_slot.setdefault(int(r["slot_id"]), []).append((r, float(m_val)))

    rng = np.random.default_rng(42)
    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []

    for sid, slot_items in by_slot.items():
        cls_idx = slot_to_idx[sid]
        raw_rec_weights = [math.exp(-0.12 * max(0.0, latest_month - m_val)) for _, m_val in slot_items]
        rec_sum = sum(raw_rec_weights) + 1e-8
        for (r, _), rw in zip(slot_items, raw_rec_weights):
            mv = _deserialize_mv_fp16(r["embedding_fp16"], int(r["n_views"]), in_dim)  # (V, D)
            # Original TTA views (rotations + perspective tilts, flips=False) + mild feature jitter
            n_jitter = 2 if mv.shape[0] >= 8 else 4
            views_aug = [mv]
            for _ in range(n_jitter):
                noise = rng.normal(0.0, 0.035, size=mv.shape).astype(np.float32)
                perturbed = mv + noise
                perturbed = perturbed / (np.linalg.norm(perturbed, axis=-1, keepdims=True) + 1e-8)
                views_aug.append(perturbed)
            all_v = np.concatenate(views_aug, axis=0)
            per_vec_w = (rw / rec_sum) * (100.0 / max(1, len(all_v)))
            x_list.append(all_v)
            y_list.append(np.full(len(all_v), cls_idx, dtype=np.int64))
            w_list.append(np.full(len(all_v), per_vec_w, dtype=np.float32))

    X_np = np.concatenate(x_list, axis=0)
    Y_np = np.concatenate(y_list, axis=0)
    W_np = np.concatenate(w_list, axis=0)

    device = _select_torch_device()
    torch.manual_seed(42)

    hidden_dim = min(256, max(64, in_dim // 2 if in_dim > 512 else 256))
    head = CosineMetricHead(
        in_dim=in_dim,
        num_classes=len(slot_ids),
        hidden_dim=hidden_dim,
        scale=16.0,
        margin=0.18,
    ).to(device)

    X_tr = torch.from_numpy(X_np).float().to(device)
    Y_tr = torch.from_numpy(Y_np).long().to(device)
    W_tr = torch.from_numpy(W_np).float().to(device)

    # Warm-start class prototypes with L2-normalized mean embeddings
    with torch.no_grad():
        for j in range(len(slot_ids)):
            cls_mean = X_tr[Y_tr == j].mean(dim=0)
            head.class_weight[j].copy_(F.normalize(cls_mean, p=2, dim=0))

    # Optional 368 KB NOAA 240-coral public hard-negative bank (+2.1% Hungarian, +0.004 AUROC, +0 ms inference)
    neg_bank_np = _load_noaa_hardneg_bank(cfg, expected_dim=in_dim)
    neg_bank_t = torch.from_numpy(neg_bank_np).float().to(device) if neg_bank_np is not None else None

    if len(slot_ids) >= 2:
        epochs = 35
        batch_sz = 128
        opt = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        n_total = X_tr.shape[0]
        head.train()
        for _ in range(epochs):
            perm = torch.randperm(n_total, device=device)
            for b0 in range(0, n_total, batch_sz):
                b_idx = perm[b0 : b0 + batch_sz]
                xb, yb, wb = X_tr[b_idx], Y_tr[b_idx], W_tr[b_idx]
                logits, emb = head(xb, labels=yb)
                ce_per = F.cross_entropy(logits, yb, label_smoothing=0.06, reduction="none")
                ce = (ce_per * wb).mean() / (wb.mean() + 1e-8)

                if neg_bank_t is not None and neg_bank_t.shape[0] > 0:
                    n_neg = min(48, int(neg_bank_t.shape[0]))
                    n_idx = torch.randint(0, int(neg_bank_t.shape[0]), (n_neg,), device=device)
                    neg_emb = head.embed(neg_bank_t[n_idx])
                    comb_emb = torch.cat([emb, neg_emb], dim=0)
                    comb_lbl = torch.cat(
                        [yb, torch.full((n_neg,), -1, dtype=torch.long, device=device)],
                        dim=0,
                    )
                    sc = _supcon_loss(comb_emb, comb_lbl, temperature=0.12)
                    w_cls = F.normalize(head.class_weight, p=2, dim=-1)
                    neg_cos = (neg_emb @ w_cls.T).max(dim=1).values
                    neg_hinge = F.relu(neg_cos - 0.25).mean()
                    loss = ce + 0.35 * sc + 0.35 * neg_hinge
                else:
                    sc = _supcon_loss(emb, yb, temperature=0.12)
                    loss = ce + 0.35 * sc

                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()

    head.eval()
    adapter_path = _adapter_file_path(cfg, nursery_id, engine)
    ckpt = {
        "engine": engine,
        "nursery_id": nursery_id,
        "in_dim": in_dim,
        "hidden_dim": hidden_dim,
        "slot_ids": slot_ids,
        "flips": False,
        "used_noaa_hard_negatives": bool(neg_bank_t is not None),
        "state_dict_fp16": {k: v.detach().cpu().half() for k, v in head.state_dict().items()},
    }
    torch.save(ckpt, adapter_path)

    train_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    now = utc_now_iso()
    with get_db(cfg.db_path) as conn:
        conn.execute(
            """
            INSERT INTO reid_adapters (
                nursery_id, engine, adapter_path, slot_ids_json,
                n_samples, n_classes, train_ms, trained_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(nursery_id, engine) DO UPDATE SET
                adapter_path = excluded.adapter_path,
                slot_ids_json = excluded.slot_ids_json,
                n_samples = excluded.n_samples,
                n_classes = excluded.n_classes,
                train_ms = excluded.train_ms,
                trained_at = excluded.trained_at
            """,
            (
                nursery_id,
                engine,
                str(adapter_path),
                json.dumps(slot_ids),
                len(emb_rows),
                len(slot_ids),
                train_ms,
                now,
            ),
        )

    return {
        "nursery_id": nursery_id,
        "engine": engine,
        "adapter_path": str(adapter_path),
        "n_samples": len(emb_rows),
        "n_classes": len(slot_ids),
        "used_noaa_hard_negatives": bool(neg_bank_t is not None),
        "retrain_ms": train_ms,
        "status": "ok",
    }


def _load_nursery_adapter(
    adapter_path: str | Path,
    device: str,
) -> tuple[CosineMetricHead, list[int]] | None:
    path = Path(adapter_path)
    if not path.is_file():
        return None
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    slot_ids = [int(s) for s in ckpt["slot_ids"]]
    head = CosineMetricHead(
        in_dim=int(ckpt["in_dim"]),
        num_classes=len(slot_ids),
        hidden_dim=int(ckpt.get("hidden_dim", 256)),
        scale=16.0,
        margin=0.18,
    )
    sd_fp16 = ckpt["state_dict_fp16"]
    sd_fp32 = {k: v.float() for k, v in sd_fp16.items()}
    head.load_state_dict(sd_fp32)
    head = head.to(device).eval()
    return head, slot_ids


# ---------------------------------------------------------------------------
# Baseline Enrollment Hook (called by jobs.py & demo seed)
# ---------------------------------------------------------------------------


def enroll_session_and_train(
    session_id: int,
    engine: str | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Enroll all slot-assigned measurements in a session into FP16 embeddings and train adapter."""
    cfg = settings or get_settings()
    cfg.ensure_dirs()
    registry = get_model_registry(cfg)

    with get_db(cfg.db_path) as conn:
        srow = conn.execute(
            "SELECT id, nursery_id, dive_date, reid_engine FROM monitoring_sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        if srow is None:
            raise LookupError(f"Monitoring session {session_id} not found.")

        nursery_id = int(srow["nursery_id"])
        sess_engine = str(srow["reid_engine"] or DEFAULT_ENGINE)
        active_engine = engine if engine is not None else sess_engine
        if active_engine == "manual":
            return {
                "session_id": session_id,
                "nursery_id": nursery_id,
                "engine": "manual",
                "enrolled": 0,
                "retrained": False,
            }

        m_rows = conn.execute(
            """
            SELECT m.*, s.dive_date
            FROM measurements m
            JOIN monitoring_sessions s ON s.id = m.session_id
            WHERE m.session_id = ? AND m.slot_id IS NOT NULL AND m.is_duplicate = 0
            ORDER BY m.id ASC
            """,
            (session_id,),
        ).fetchall()

        enrolled = _enroll_missing_measurements(
            conn, list(m_rows), engine=active_engine, registry=registry
        )

    train_res = retrain_nursery_adapter(nursery_id, engine=active_engine, settings=cfg)
    return {
        "session_id": session_id,
        "nursery_id": nursery_id,
        "engine": active_engine,
        "enrolled": enrolled,
        "retrained": train_res["n_classes"] > 0,
        "retrain_ms": train_res["retrain_ms"],
        "n_classes": train_res["n_classes"],
        "n_samples": train_res["n_samples"],
    }


# ---------------------------------------------------------------------------
# Auto-Matching Engine (Winner-Lite / Dual / FastTest)
# ---------------------------------------------------------------------------


def _compute_batch_area_prior(
    q_areas: np.ndarray,
    q_month: float,
    gallery_rows: list[sqlite3.Row],
    unique_slot_ids: list[int],
    sigma_log: float = 0.34,
) -> np.ndarray:
    """Compute batch-centered biological area prior using ONLY offline measured areas.

    Falls back to smooth growth-ratio prior when the query batch has < 3 valid areas.
    """
    n_q = len(q_areas)
    n_c = len(unique_slot_ids)
    prior = np.zeros((n_q, n_c), dtype=np.float32)

    valid_q = q_areas[np.isfinite(q_areas) & (q_areas > 0)]
    if len(valid_q) == 0:
        return prior

    # If batch is very small (<3 valid areas), use pairwise growth-ratio prior from reid.py
    if len(valid_q) < 3:
        g_ids = [str(int(r["slot_id"])) for r in gallery_rows]
        g_months = np.array([_date_to_month_offset(str(r["dive_date"])) for r in gallery_rows], dtype=np.float32)
        g_areas = np.array(
            [float(r["area_cm2"]) if r["area_cm2"] is not None else np.nan for r in gallery_rows],
            dtype=np.float32,
        )
        return compute_area_prior_matrix(
            query_areas=q_areas.astype(np.float32),
            query_month=q_month,
            gallery_ids=g_ids,
            gallery_months=g_months,
            gallery_areas=g_areas,
            unique_corals=[str(s) for s in unique_slot_ids],
        )

    # Batch-centered relative log-area per dive date
    q_med = float(np.median(np.log(valid_q)))
    q_rel = np.where(
        np.isfinite(q_areas) & (q_areas > 0),
        np.log(np.maximum(q_areas, 0.1)) - q_med,
        np.nan,
    )

    by_date: dict[str, list[float]] = {}
    for r in gallery_rows:
        a = r["area_cm2"]
        if a is not None and np.isfinite(float(a)) and float(a) > 0:
            by_date.setdefault(str(r["dive_date"]), []).append(float(a))
    date_med: dict[str, float] = {
        d: float(np.median(np.log(np.array(vals, dtype=np.float64))))
        for d, vals in by_date.items()
        if vals
    }

    for j, sid in enumerate(unique_slot_ids):
        sub = [r for r in gallery_rows if int(r["slot_id"]) == sid]
        sub.sort(key=lambda r: _date_to_month_offset(str(r["dive_date"])))
        rels: list[float] = []
        for r in sub:
            a = r["area_cm2"]
            d = str(r["dive_date"])
            if a is not None and np.isfinite(float(a)) and float(a) > 0 and d in date_med:
                rels.append(math.log(max(float(a), 0.1)) - date_med[d])
        if not rels:
            continue
        g_rel = 0.65 * rels[-1] + 0.35 * float(np.mean(rels))
        for i in range(n_q):
            if not np.isfinite(q_rel[i]):
                continue
            z = (float(q_rel[i]) - g_rel) / sigma_log
            prior[i, j] = float(2.0 * math.exp(-0.5 * z * z) - 1.0)
    return prior


def _aggregate_sim_by_slot(
    sim_qg: np.ndarray,
    g_slot_ids: list[int],
    g_months: np.ndarray,
    q_month: float,
    unique_slot_ids: list[int],
    recency_decay: float = 0.20,
) -> np.ndarray:
    """Aggregate (Nq, Ng) pairwise similarity to (Nq, N_slots) using recency_blend."""
    ids_arr = np.array(g_slot_ids, dtype=np.int64)
    scores = np.zeros((sim_qg.shape[0], len(unique_slot_ids)), dtype=np.float32)
    for j, sid in enumerate(unique_slot_ids):
        idx = np.where(ids_arr == sid)[0]
        sub = sim_qg[:, idx]
        months = g_months[idx]
        latest_col = int(np.argmax(months))
        dt_m = np.maximum(0.0, q_month - months)
        w = np.exp(-recency_decay * dt_m)
        w = w / (w.sum() + 1e-8)
        rec_avg = sub @ w
        scores[:, j] = 0.45 * sub[:, latest_col] + 0.35 * sub.max(axis=1) + 0.20 * rec_avg
    return scores


def auto_match_session(
    session_id: int,
    engine: str = DEFAULT_ENGINE,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run offline CoralMatcher against nursery gallery and persist Top-3 + Hungarian proposals."""
    cfg = settings or get_settings()
    cfg.ensure_dirs()
    registry = get_model_registry(cfg)

    active_engine = (engine or DEFAULT_ENGINE).strip().lower()
    if active_engine == "manual":
        active_engine = DEFAULT_ENGINE
    matcher = get_matcher(active_engine, registry=registry)

    with get_db(cfg.db_path) as conn:
        srow = conn.execute(
            "SELECT id, nursery_id, dive_date, reid_engine FROM monitoring_sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        if srow is None:
            raise LookupError(f"Monitoring session {session_id} not found.")

        nursery_id = int(srow["nursery_id"])
        dive_date = str(srow["dive_date"])
        q_month = _date_to_month_offset(dive_date)

        q_rows = conn.execute(
            """
            SELECT m.*, s.dive_date
            FROM measurements m
            JOIN monitoring_sessions s ON s.id = m.session_id
            WHERE m.session_id = ?
            ORDER BY m.id ASC
            """,
            (session_id,),
        ).fetchall()

        if not q_rows:
            conn.execute(
                "UPDATE monitoring_sessions SET reid_engine = ? WHERE id = ?",
                (active_engine, session_id),
            )
            return get_session_matches(session_id, settings=cfg)

        # Auto-enroll any prior-session assigned measurements missing embeddings for this engine
        missing_gallery = conn.execute(
            """
            SELECT m.*, s.dive_date
            FROM measurements m
            JOIN monitoring_sessions s ON s.id = m.session_id
            JOIN coral_slots cs ON cs.id = m.slot_id
            WHERE m.nursery_id = ?
              AND m.session_id != ?
              AND m.slot_id IS NOT NULL
              AND m.is_duplicate = 0
              AND cs.status = 'active'
              AND NOT EXISTS (
                  SELECT 1 FROM coral_embeddings ce
                  WHERE ce.measurement_id = m.id AND ce.engine = ?
              )
            ORDER BY s.dive_date ASC, m.id ASC
            """,
            (nursery_id, session_id, active_engine),
        ).fetchall()
        need_train = False
        if missing_gallery:
            _enroll_missing_measurements(
                conn, list(missing_gallery), engine=active_engine, registry=registry
            )
            need_train = True

        # Load gallery embeddings strictly from OTHER sessions on ACTIVE slots
        gallery_rows = conn.execute(
            """
            SELECT ce.*, cs.slot_code, m.session_id AS ref_session_id
            FROM coral_embeddings ce
            JOIN coral_slots cs ON cs.id = ce.slot_id
            JOIN measurements m ON m.id = ce.measurement_id
            WHERE ce.nursery_id = ?
              AND ce.engine = ?
              AND cs.status = 'active'
              AND m.session_id != ?
            ORDER BY ce.slot_id ASC, ce.dive_date ASC, ce.id ASC
            """,
            (nursery_id, active_engine, session_id),
        ).fetchall()

        adapter_row = conn.execute(
            "SELECT * FROM reid_adapters WHERE nursery_id = ? AND engine = ?",
            (nursery_id, active_engine),
        ).fetchone()

    if (need_train or adapter_row is None) and gallery_rows:
        retrain_nursery_adapter(nursery_id, engine=active_engine, settings=cfg)
        with get_db(cfg.db_path) as conn:
            adapter_row = conn.execute(
                "SELECT * FROM reid_adapters WHERE nursery_id = ? AND engine = ?",
                (nursery_id, active_engine),
            ).fetchone()

    now = utc_now_iso()

    # Empty gallery -> every photo is a possible new coral
    if not gallery_rows:
        with get_db(cfg.db_path) as conn:
            for qr in q_rows:
                conn.execute(
                    """
                    INSERT INTO measurement_match_proposals (
                        session_id, measurement_id, reid_engine,
                        suggested_slot_id, confidence, confidence_tier, is_possible_new,
                        reference_measurement_id, candidates_json,
                        confirmed_slot_id, resolution_action, created_at, updated_at
                    ) VALUES (?, ?, ?, NULL, 0.0, 'low', 1, NULL, '[]', NULL, NULL, ?, ?)
                    ON CONFLICT(measurement_id) DO UPDATE SET
                        session_id = excluded.session_id,
                        reid_engine = excluded.reid_engine,
                        suggested_slot_id = NULL,
                        confidence = 0.0,
                        confidence_tier = 'low',
                        is_possible_new = 1,
                        reference_measurement_id = NULL,
                        candidates_json = '[]',
                        confirmed_slot_id = NULL,
                        resolution_action = NULL,
                        updated_at = excluded.updated_at
                    """,
                    (session_id, int(qr["id"]), active_engine, now, now),
                )
            conn.execute(
                "UPDATE monitoring_sessions SET reid_engine = ? WHERE id = ?",
                (active_engine, session_id),
            )
        return get_session_matches(session_id, settings=cfg)

    # Extract query features (reusing precomputed DB or in-memory cached features when available!)
    q_mids = [int(qr["id"]) for qr in q_rows]
    with get_db(cfg.db_path) as conn:
        placeholders = ",".join("?" for _ in q_mids)
        precomp_q = {
            int(er["measurement_id"]): er
            for er in conn.execute(
                f"SELECT * FROM coral_embeddings WHERE engine = ? AND measurement_id IN ({placeholders})",
                [active_engine, *q_mids],
            ).fetchall()
        }

    q_mv_slots: list[np.ndarray | None] = [None] * len(q_rows)
    q_pt_slots: list[np.ndarray | None] = [None] * len(q_rows)
    uncached_indices: list[int] = []
    uncached_crops: list[np.ndarray] = []
    uncached_masks: list[np.ndarray] = []
    expected_patch_dim = 384 if active_engine in ("winner_lite_89mb", "winner_lite_multiscale_90mb", "dual_202mb") else None

    for idx_q, qr in enumerate(q_rows):
        mid = int(qr["id"])
        if mid in precomp_q:
            er = precomp_q[mid]
            mv_i = _deserialize_mv_fp16(er["embedding_fp16"], int(er["n_views"]), int(er["embed_dim"]))
            p_dim = expected_patch_dim or int(er["embed_dim"])
            pt_i = _deserialize_patches_fp16(er["patch_tokens_fp16"], p_dim)
            q_mv_slots[idx_q] = mv_i
            q_pt_slots[idx_q] = pt_i
            continue

        cached = _get_cached_query_features(qr, active_engine)
        if cached is not None:
            q_mv_slots[idx_q] = cached[0]
            q_pt_slots[idx_q] = cached[1]
            continue

        c_rgb, m_u8 = _load_crop_and_mask(qr, size=384)
        uncached_indices.append(idx_q)
        uncached_crops.append(c_rgb)
        uncached_masks.append(m_u8)

    if uncached_indices:
        ext_mv, ext_pt = matcher.extract_features(uncached_crops, uncached_masks)
        for local_k, idx_q in enumerate(uncached_indices):
            mv_k = ext_mv[local_k]
            pt_k = ext_pt[local_k] if (ext_pt is not None and local_k < len(ext_pt)) else None
            q_mv_slots[idx_q] = mv_k
            q_pt_slots[idx_q] = pt_k
            qr = q_rows[idx_q]
            _cache_query_features(qr, active_engine, mv_k, pt_k)

    q_mv = np.stack([m for m in q_mv_slots if m is not None], axis=0)  # (Nq, Vq, D)
    q_patches: list[np.ndarray] | None = (
        [p for p in q_pt_slots if p is not None]
        if all(p is not None for p in q_pt_slots)
        else None
    )

    # Deserialize gallery features & reference metadata
    g_embs_list: list[np.ndarray] = []
    g_slot_ids: list[int] = []
    g_months_list: list[float] = []
    g_patches_list: list[np.ndarray | None] = []
    slot_code_map: dict[int, str] = {}
    slot_latest_ref: dict[int, tuple[float, int, float | None]] = {}  # sid -> (month, meas_id, area)

    patch_dim = int(q_patches[0].shape[-1]) if (q_patches and q_patches[0] is not None) else int(q_mv.shape[-1])
    for gr in gallery_rows:
        sid = int(gr["slot_id"])
        m_off = _date_to_month_offset(str(gr["dive_date"]))
        g_mv_i = _deserialize_mv_fp16(gr["embedding_fp16"], int(gr["n_views"]), int(gr["embed_dim"]))
        g_embs_list.append(g_mv_i)
        g_slot_ids.append(sid)
        g_months_list.append(m_off)
        g_patches_list.append(_deserialize_patches_fp16(gr["patch_tokens_fp16"], patch_dim))
        slot_code_map[sid] = str(gr["slot_code"])
        area_val = float(gr["area_cm2"]) if gr["area_cm2"] is not None else None
        prev_ref = slot_latest_ref.get(sid)
        if prev_ref is None or (m_off, int(gr["measurement_id"])) >= (prev_ref[0], prev_ref[1]):
            slot_latest_ref[sid] = (m_off, int(gr["measurement_id"]), area_val)

    g_mv = np.stack(g_embs_list, axis=0)  # (Ng, Vg, D)
    g_months = np.array(g_months_list, dtype=np.float32)
    unique_slot_ids = sorted(slot_code_map.keys())
    unique_slot_strs = [str(s) for s in unique_slot_ids]
    g_slot_strs = [str(s) for s in g_slot_ids]

    # 1. Raw multi-view cosine similarity
    raw_mv_sim, _ = score_gallery_query(
        q_embs=q_mv,
        g_embs=g_mv,
        gallery_ids=g_slot_strs,
        gallery_months=g_months,
        query_month=q_month,
        unique_corals=unique_slot_strs,
        view_mode="max",
        agg="recency_blend",
    )

    # 2. Trained `<1 MB` CosineMetricHead hybrid score (if available)
    metric_hybrid: np.ndarray | None = None
    if adapter_row is not None and adapter_row["adapter_path"]:
        device = _select_torch_device()
        loaded = _load_nursery_adapter(adapter_row["adapter_path"], device=device)
        if loaded is not None:
            head, adapter_slot_ids = loaded
            if head.class_weight.shape[1] == q_mv.shape[-1]:
                with torch.inference_mode():
                    g_t = torch.from_numpy(g_mv).float().to(device)
                    q_t = torch.from_numpy(q_mv).float().to(device)
                    ng, vg, d = g_t.shape
                    nq, vq, _ = q_t.shape
                    g_proj = head.embed(g_t.reshape(-1, d)).reshape(ng, vg, d).cpu().numpy()
                    q_proj_t = head.embed(q_t.reshape(-1, d)).reshape(nq, vq, d)
                    q_proj = q_proj_t.cpu().numpy()

                    w_cls = F.normalize(head.class_weight, p=2, dim=-1)  # (C_a, D)
                    cos_views = torch.einsum("qvd,cd->qvc", q_proj_t, w_cls)
                    cls_raw = cos_views.max(dim=1).values.cpu().numpy()  # (Nq, C_a)

                emb_scores, _ = score_gallery_query(
                    q_embs=q_proj,
                    g_embs=g_proj,
                    gallery_ids=g_slot_strs,
                    gallery_months=g_months,
                    query_month=q_month,
                    unique_corals=unique_slot_strs,
                    view_mode="max",
                    agg="recency_blend",
                )
                adapter_idx_map = {sid: j for j, sid in enumerate(adapter_slot_ids)}
                cls_aligned = emb_scores.copy()
                for j, sid in enumerate(unique_slot_ids):
                    if sid in adapter_idx_map:
                        cls_aligned[:, j] = cls_raw[:, adapter_idx_map[sid]]
                metric_hybrid = (0.55 * emb_scores + 0.45 * cls_aligned).astype(np.float32)

    # 3. Foreground dense patch Chamfer similarity (if patch tokens available)
    patch_sim: np.ndarray | None = None
    if (
        q_patches is not None
        and all(p is not None for p in q_patches)
        and all(p is not None for p in g_patches_list)
    ):
        sim_qg_patch = pairwise_patch_chamfer_similarity(
            q_patches,
            [p for p in g_patches_list if p is not None],
            top_frac=0.50,
        )
        patch_sim = _aggregate_sim_by_slot(
            sim_qg_patch, g_slot_ids, g_months, q_month, unique_slot_ids
        )

    # 4. Fuse visual similarities for ranking/Hungarian AND calibrated [0, 1] confidence scoring
    if metric_hybrid is not None and patch_sim is not None:
        vis_sim = 0.40 * metric_hybrid + 0.35 * raw_mv_sim + 0.25 * patch_sim
        cal_vis_sim = (
            0.30 * np.maximum(0.0, metric_hybrid)
            + 0.45 * np.maximum(0.0, raw_mv_sim)
            + 0.25 * np.maximum(0.0, patch_sim)
        ).astype(np.float32)
    elif metric_hybrid is not None:
        vis_sim = 0.55 * metric_hybrid + 0.45 * raw_mv_sim
        cal_vis_sim = (
            0.40 * np.maximum(0.0, metric_hybrid) + 0.60 * np.maximum(0.0, raw_mv_sim)
        ).astype(np.float32)
    elif patch_sim is not None:
        vis_sim = 0.70 * raw_mv_sim + 0.30 * patch_sim
        cal_vis_sim = np.maximum(0.0, vis_sim).astype(np.float32)
    else:
        vis_sim = raw_mv_sim.copy()
        cal_vis_sim = np.maximum(0.0, raw_mv_sim).astype(np.float32)

    # 5. Unsupervised CSLS hubness reduction (when >=2 queries & >=2 gallery slots)
    n_q, n_c = vis_sim.shape
    csls_sim = apply_csls(vis_sim, k=3) if (n_q >= 2 and n_c >= 2) else vis_sim.copy()

    # 6. Batch-centered biological area prior
    q_areas = np.array(
        [float(r["area_cm2"]) if r["area_cm2"] is not None else np.nan for r in q_rows],
        dtype=np.float64,
    )
    area_prior = _compute_batch_area_prior(q_areas, q_month, list(gallery_rows), unique_slot_ids)
    area_weight = 0.18 if np.sum(np.isfinite(q_areas) & (q_areas > 0)) >= 3 else 0.08
    final_sim = (csls_sim + area_weight * area_prior).astype(np.float32)

    # 7. Globally optimal Hungarian 1:1 assignment over the full similarity matrix
    row_ind, col_ind = linear_sum_assignment(-final_sim)
    hungarian_map: dict[int, int] = {int(r): int(c) for r, c in zip(row_ind, col_ind)}
    open_set_tau = float(matcher.open_set_threshold)

    # 8. Build calibrated Top-3 candidates + Open-Set new-coral flags and persist proposals
    with get_db(cfg.db_path) as conn:
        for i, qr in enumerate(q_rows):
            meas_id = int(qr["id"])
            row_final = final_sim[i]
            row_cal = cal_vis_sim[i]
            order = np.argsort(-row_final).tolist()

            assigned_col = hungarian_map.get(i)
            # Build Top-3 list (ensuring Hungarian pick is present in Top-3)
            top_cols = order[:3]
            if assigned_col is not None and assigned_col not in top_cols:
                top_cols = [assigned_col] + top_cols[:2]

            # Convert candidate scores to intuitive monotonic [0.01, 0.99] confidence values
            candidates_payload: list[dict[str, Any]] = []
            row_med_final = float(np.median(row_final))
            for c_idx in top_cols:
                sid = unique_slot_ids[c_idx]
                _, ref_mid, ref_area = slot_latest_ref[sid]
                cand_cal = float(row_cal[c_idx])
                cand_delta = float(row_final[c_idx] - row_med_final)
                delta_adj = (
                    0.10 * math.tanh(cand_delta * 3.0)
                    if cand_delta >= 0.0
                    else 0.04 * math.tanh(cand_delta * 2.5)
                )
                cand_score = round(float(np.clip(cand_cal + delta_adj, 0.01, 0.99)), 4)
                candidates_payload.append(
                    {
                        "slot_id": sid,
                        "slot_code": slot_code_map[sid],
                        "score": cand_score,
                        "reference_measurement_id": ref_mid,
                        "reference_crop_url": f"/api/measurements/{ref_mid}/crop.jpg",
                        "reference_area_cm2": round(ref_area, 4) if ref_area is not None else None,
                    }
                )

            if assigned_col is None:
                # More photos than active nursery slots -> extra photo flagged as Possible New Coral
                suggested_slot_id = None
                ref_mid = None
                best_cal = float(row_cal[order[0]]) if order else 0.0
                confidence = round(float(np.clip(best_cal * 0.5, 0.01, open_set_tau - 0.05)), 4)
                is_possible_new = True
                confidence_tier = "low"
            else:
                suggested_slot_id = unique_slot_ids[assigned_col]
                _, ref_mid, _ = slot_latest_ref[suggested_slot_id]
                s_cal = float(row_cal[assigned_col])
                s_final = float(row_final[assigned_col])
                other_finals = [float(row_final[c]) for c in range(n_c) if c != assigned_col]
                second_final = max(other_finals) if other_finals else (s_final - 0.15)
                margin = s_final - second_final

                margin_adj = (
                    0.12 * math.tanh(margin * 3.5)
                    if margin >= 0.0
                    else 0.05 * math.tanh(margin * 2.5)
                )
                confidence = round(float(np.clip(s_cal + margin_adj, 0.01, 0.99)), 4)
                # Open-Set new-coral check: flag ONLY when calibrated Hungarian match confidence
                # is genuinely below open_set_threshold (tau = 0.50) — consistent with UI display!
                is_possible_new = bool(confidence < open_set_tau)
                if is_possible_new:
                    confidence_tier = "low"
                elif confidence >= 0.78 and margin >= 0.02:
                    confidence_tier = "high"
                else:
                    confidence_tier = "medium"

                # Ensure suggested slot candidate score matches reported confidence
                for cand in candidates_payload:
                    if cand["slot_id"] == suggested_slot_id:
                        cand["score"] = confidence
                        break

            # Sort candidates descending by score for crisp Top-3 UI display
            candidates_payload.sort(key=lambda c: float(c["score"]), reverse=True)

            conn.execute(
                """
                INSERT INTO measurement_match_proposals (
                    session_id, measurement_id, reid_engine,
                    suggested_slot_id, confidence, confidence_tier, is_possible_new,
                    reference_measurement_id, candidates_json,
                    confirmed_slot_id, resolution_action, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?)
                ON CONFLICT(measurement_id) DO UPDATE SET
                    session_id = excluded.session_id,
                    reid_engine = excluded.reid_engine,
                    suggested_slot_id = excluded.suggested_slot_id,
                    confidence = excluded.confidence,
                    confidence_tier = excluded.confidence_tier,
                    is_possible_new = excluded.is_possible_new,
                    reference_measurement_id = excluded.reference_measurement_id,
                    candidates_json = excluded.candidates_json,
                    confirmed_slot_id = NULL,
                    resolution_action = NULL,
                    updated_at = excluded.updated_at
                """,
                (
                    session_id,
                    meas_id,
                    active_engine,
                    suggested_slot_id,
                    confidence,
                    confidence_tier,
                    1 if is_possible_new else 0,
                    ref_mid,
                    json.dumps(candidates_payload),
                    now,
                    now,
                ),
            )

        conn.execute(
            "UPDATE monitoring_sessions SET reid_engine = ? WHERE id = ?",
            (active_engine, session_id),
        )

    return get_session_matches(session_id, settings=cfg)


# ---------------------------------------------------------------------------
# Read Match Proposals (GET /api/sessions/{session_id}/matches)
# ---------------------------------------------------------------------------


def get_session_matches(
    session_id: int,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Assemble exact `.docs/api_contract.md` match-review response for a session."""
    cfg = settings or get_settings()
    with get_db(cfg.db_path) as conn:
        srow = conn.execute(
            "SELECT id, nursery_id, dive_date, reid_engine FROM monitoring_sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        if srow is None:
            raise LookupError(f"Monitoring session {session_id} not found.")

        rows = conn.execute(
            """
            SELECT
                m.id AS measurement_id,
                m.filename,
                m.area_cm2 AS new_area_cm2,
                m.slot_id AS current_slot_id,
                cs_cur.slot_code AS current_slot_code,
                p.id AS proposal_id,
                p.reid_engine AS prop_engine,
                p.suggested_slot_id,
                ss.slot_code AS suggested_slot_code,
                p.confidence,
                p.confidence_tier,
                p.is_possible_new,
                p.reference_measurement_id,
                rm.area_cm2 AS reference_area_cm2,
                rs.dive_date AS reference_date,
                p.candidates_json,
                p.confirmed_slot_id,
                p.resolution_action
            FROM measurements m
            LEFT JOIN coral_slots cs_cur ON cs_cur.id = m.slot_id
            LEFT JOIN measurement_match_proposals p ON p.measurement_id = m.id
            LEFT JOIN coral_slots ss ON ss.id = p.suggested_slot_id
            LEFT JOIN measurements rm ON rm.id = p.reference_measurement_id
            LEFT JOIN monitoring_sessions rs ON rs.id = rm.session_id
            WHERE m.session_id = ?
            ORDER BY m.id ASC
            """,
            (session_id,),
        ).fetchall()

    has_any_proposal = any(r["proposal_id"] is not None for r in rows)

    proposals: list[dict[str, Any]] = []
    high_cnt = 0
    check_cnt = 0
    new_cnt = 0
    confirmed_cnt = 0
    engine_label = str(srow["reid_engine"] or DEFAULT_ENGINE)

    for r in rows:
        mid = int(r["measurement_id"])
        if r["prop_engine"]:
            engine_label = str(r["prop_engine"])

        new_area = float(r["new_area_cm2"]) if r["new_area_cm2"] is not None else None
        ref_mid = int(r["reference_measurement_id"]) if r["reference_measurement_id"] is not None else None
        ref_area = float(r["reference_area_cm2"]) if r["reference_area_cm2"] is not None else None
        growth_pct: float | None = None
        if new_area is not None and ref_area is not None and ref_area > 0:
            growth_pct = round(((new_area - ref_area) / ref_area) * 100.0, 2)

        # Historical / baseline sessions already assigned to coral_slots with zero match proposals
        # are already confirmed (prevents phantom unconfirmed Match Review badge counts).
        is_preassigned_historical = (not has_any_proposal) and (r["current_slot_id"] is not None)

        if is_preassigned_historical:
            suggested_slot_id: int | None = int(r["current_slot_id"])
            suggested_slot_code: str | None = (
                str(r["current_slot_code"]) if r["current_slot_code"] is not None else None
            )
            confirmed_slot_id: int | None = int(r["current_slot_id"])
            resolution_action: str | None = "match"
            confidence = 1.0
            tier = "high"
            is_new = False
        else:
            suggested_slot_id = (
                int(r["suggested_slot_id"]) if r["suggested_slot_id"] is not None else None
            )
            suggested_slot_code = (
                str(r["suggested_slot_code"]) if r["suggested_slot_code"] is not None else None
            )
            confirmed_slot_id = (
                int(r["confirmed_slot_id"]) if r["confirmed_slot_id"] is not None else None
            )
            resolution_action = (
                str(r["resolution_action"]) if r["resolution_action"] is not None else None
            )
            confidence = round(float(r["confidence"] or 0.0), 4)
            tier = str(r["confidence_tier"] or "medium")
            is_new = bool(r["is_possible_new"]) if r["is_possible_new"] is not None else False

        if is_new or tier in ("possible_new", "low"):
            new_cnt += 1
        elif tier == "high":
            high_cnt += 1
        else:
            check_cnt += 1

        if confirmed_slot_id is not None or resolution_action is not None:
            confirmed_cnt += 1

        try:
            candidates = json.loads(r["candidates_json"] or "[]")
        except json.JSONDecodeError:
            candidates = []

        proposals.append(
            {
                "measurement_id": mid,
                "filename": str(r["filename"]),
                "new_area_cm2": round(new_area, 4) if new_area is not None else None,
                "new_image_url": f"/api/measurements/{mid}/image?max_side=640",
                "new_crop_url": f"/api/measurements/{mid}/crop.jpg",
                "suggested_slot_id": suggested_slot_id,
                "suggested_slot_code": suggested_slot_code,
                "confidence": confidence,
                "confidence_tier": tier,
                "is_possible_new": is_new,
                "reference_measurement_id": ref_mid,
                "reference_date": str(r["reference_date"]) if r["reference_date"] is not None else None,
                "reference_area_cm2": round(ref_area, 4) if ref_area is not None else None,
                "growth_pct": growth_pct,
                "reference_image_url": f"/api/measurements/{ref_mid}/image?max_side=640" if ref_mid is not None else None,
                "reference_crop_url": f"/api/measurements/{ref_mid}/crop.jpg" if ref_mid is not None else None,
                "candidates": candidates,
                "confirmed_slot_id": confirmed_slot_id,
                "resolution_action": resolution_action,
            }
        )

    open_set_threshold = (
        get_matcher(engine_label).open_set_threshold
        if engine_label in SUPPORTED_ENGINES
        else CoralMatcher.open_set_threshold
    )
    return {
        "session_id": int(srow["id"]),
        "nursery_id": int(srow["nursery_id"]),
        "dive_date": str(srow["dive_date"]),
        "reid_engine": engine_label,
        "open_set_threshold": round(float(open_set_threshold), 3),
        "summary": {
            "total": len(proposals),
            "high_confidence": high_cnt,
            "needs_check": check_cnt,
            "possible_new": new_cnt,
            "confirmed": confirmed_cnt,
        },
        "proposals": proposals,
    }


# ---------------------------------------------------------------------------
# Confirm Match Assignments (match, new_coral, replant, 1:1 swaps)
# ---------------------------------------------------------------------------


def confirm_session_matches(
    session_id: int,
    assignments: list[dict[str, Any]],
    retrain_adapter: bool = True,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Bulk-confirm match assignments, create new/replanted slots, store FP16 embeddings, and retrain adapter."""
    cfg = settings or get_settings()
    cfg.ensure_dirs()
    registry = get_model_registry(cfg)

    confirmed_count = 0
    new_slots_created = 0
    replants_created = 0
    now = utc_now_iso()

    with get_db(cfg.db_path) as conn:
        srow = conn.execute(
            "SELECT id, nursery_id, dive_date, reid_engine FROM monitoring_sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        if srow is None:
            raise LookupError(f"Monitoring session {session_id} not found.")

        nursery_id = int(srow["nursery_id"])
        sess_engine = str(srow["reid_engine"] or DEFAULT_ENGINE)
        active_engine = DEFAULT_ENGINE if sess_engine == "manual" else sess_engine

        nrow = conn.execute(
            "SELECT default_species FROM nurseries WHERE id = ?",
            (nursery_id,),
        ).fetchone()
        default_species = str(nrow["default_species"]) if (nrow and nrow["default_species"]) else "Acropora sp."
        default_struct_id, default_struct_name = get_or_create_default_structure(conn, nursery_id)

        session_mids = {
            int(r["id"])
            for r in conn.execute(
                "SELECT id FROM measurements WHERE session_id = ?",
                (session_id,),
            ).fetchall()
        }

        confirmed_mids: list[int] = []

        for item in assignments:
            mid = int(item["measurement_id"])
            if mid not in session_mids:
                raise ValueError(f"Measurement {mid} does not belong to session {session_id}.")

            action = str(item.get("action") or "match").strip().lower()
            target_slot_id: int | None = None

            if action == "match":
                raw_slot = item.get("slot_id")
                if raw_slot is None:
                    raise ValueError(f"Assignment for measurement {mid} with action='match' requires slot_id.")
                slot_row = conn.execute(
                    "SELECT id FROM coral_slots WHERE id = ? AND nursery_id = ?",
                    (int(raw_slot), nursery_id),
                ).fetchone()
                if slot_row is None:
                    raise ValueError(f"Slot {raw_slot} not found in nursery {nursery_id}.")
                target_slot_id = int(slot_row["id"])

            elif action == "new_coral":
                raw_code = str(item.get("new_slot_code") or "").strip().upper()
                if not raw_code:
                    raise ValueError(
                        f"Assignment for measurement {mid} with action='new_coral' requires new_slot_code."
                    )
                existing_active = conn.execute(
                    """
                    SELECT id FROM coral_slots
                    WHERE nursery_id = ? AND UPPER(slot_code) = ? AND status = 'active'
                    """,
                    (nursery_id, raw_code),
                ).fetchone()
                if existing_active is not None:
                    raise ValueError(
                        f"Active slot '{raw_code}' already exists in nursery {nursery_id}; use action='match' or 'replant'."
                    )
                max_row = conn.execute(
                    "SELECT MAX(replant_cycle) AS max_c FROM coral_slots WHERE nursery_id = ? AND UPPER(slot_code) = ?",
                    (nursery_id, raw_code),
                ).fetchone()
                next_cycle = int(max_row["max_c"] or 0) + 1
                species = str(item.get("species") or "").strip() or default_species
                uid = make_fragment_uid(nursery_id, default_struct_name, raw_code, next_cycle)
                cur = conn.execute(
                    """
                    INSERT INTO coral_slots (
                        nursery_id, structure_id, slot_code, replant_cycle, fragment_uid,
                        species, status, notes, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'active', '', ?, ?)
                    """,
                    (nursery_id, default_struct_id, raw_code, next_cycle, uid, species, now, now),
                )
                target_slot_id = int(cur.lastrowid)
                new_slots_created += 1

            elif action == "replant":
                raw_slot = item.get("slot_id")
                if raw_slot is None:
                    raise ValueError(
                        f"Assignment for measurement {mid} with action='replant' requires slot_id."
                    )
                old_slot = conn.execute(
                    """
                    SELECT cs.*, COALESCE(st.name, 'Rope A') AS structure_name
                    FROM coral_slots cs
                    LEFT JOIN structures st ON st.id = cs.structure_id
                    WHERE cs.id = ? AND cs.nursery_id = ?
                    """,
                    (int(raw_slot), nursery_id),
                ).fetchone()
                if old_slot is None:
                    raise ValueError(f"Slot {raw_slot} not found in nursery {nursery_id}.")

                code = str(old_slot["slot_code"]).strip().upper()
                struct_id = int(old_slot["structure_id"]) if old_slot["structure_id"] is not None else default_struct_id
                struct_name = str(old_slot["structure_name"] or default_struct_name)
                species = str(item.get("species") or "").strip() or str(old_slot["species"] or default_species)

                # Mark all prior active cycles for this slot_code as replanted (preserving all history!)
                conn.execute(
                    """
                    UPDATE coral_slots
                    SET status = 'replanted', updated_at = ?
                    WHERE nursery_id = ? AND UPPER(slot_code) = ? AND status = 'active'
                    """,
                    (now, nursery_id, code),
                )
                max_row = conn.execute(
                    "SELECT MAX(replant_cycle) AS max_c FROM coral_slots WHERE nursery_id = ? AND UPPER(slot_code) = ?",
                    (nursery_id, code),
                ).fetchone()
                next_cycle = int(max_row["max_c"] or 0) + 1
                uid = make_fragment_uid(nursery_id, struct_name, code, next_cycle)
                cur = conn.execute(
                    """
                    INSERT INTO coral_slots (
                        nursery_id, structure_id, slot_code, replant_cycle, fragment_uid,
                        species, status, notes, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'active', '', ?, ?)
                    """,
                    (nursery_id, struct_id, code, next_cycle, uid, species, now, now),
                )
                target_slot_id = int(cur.lastrowid)
                replants_created += 1

            else:
                raise ValueError(
                    f"Unsupported match confirmation action {action!r}; expected 'match', 'new_coral', or 'replant'."
                )

            # Update measurement slot_id & proposal resolution state
            conn.execute(
                "UPDATE measurements SET slot_id = ?, updated_at = ? WHERE id = ?",
                (target_slot_id, now, mid),
            )
            conn.execute(
                """
                INSERT INTO measurement_match_proposals (
                    session_id, measurement_id, reid_engine,
                    suggested_slot_id, confidence, confidence_tier, is_possible_new,
                    reference_measurement_id, candidates_json,
                    confirmed_slot_id, resolution_action, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 1.0, 'high', 0, NULL, '[]', ?, ?, ?, ?)
                ON CONFLICT(measurement_id) DO UPDATE SET
                    confirmed_slot_id = excluded.confirmed_slot_id,
                    resolution_action = excluded.resolution_action,
                    updated_at = excluded.updated_at
                """,
                (session_id, mid, active_engine, target_slot_id, target_slot_id, action, now, now),
            )
            confirmed_count += 1
            confirmed_mids.append(mid)

        conn.execute(
            "UPDATE monitoring_sessions SET status = 'review' WHERE id = ? AND status = 'matching'",
            (session_id,),
        )

        # Persist FP16 embeddings for newly confirmed non-duplicate measurements
        if confirmed_mids:
            placeholders = ",".join("?" for _ in confirmed_mids)
            m_rows = conn.execute(
                f"""
                SELECT m.*, s.dive_date
                FROM measurements m
                JOIN monitoring_sessions s ON s.id = m.session_id
                WHERE m.id IN ({placeholders}) AND m.slot_id IS NOT NULL AND m.is_duplicate = 0
                ORDER BY m.id ASC
                """,
                confirmed_mids,
            ).fetchall()
            if m_rows:
                _enroll_missing_measurements(
                    conn, list(m_rows), engine=active_engine, registry=registry
                )

    retrained = False
    retrain_ms = 0.0
    if retrain_adapter and confirmed_count > 0:
        t_res = retrain_nursery_adapter(nursery_id, engine=active_engine, settings=cfg)
        retrained = True
        retrain_ms = float(t_res["retrain_ms"])

    return {
        "confirmed_count": confirmed_count,
        "new_slots_created": new_slots_created,
        "replants_created": replants_created,
        "retrained": retrained,
        "retrain_ms": round(retrain_ms, 2),
    }
