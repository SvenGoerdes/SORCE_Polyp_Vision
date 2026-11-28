"""Thread-safe lazy singleton ModelRegistry for offline & opt-in cloud models."""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from polyp_vision.api.config import Settings, get_settings
from polyp_vision.ruler import RulerCalibration, calibrate_ruler_auto
from polyp_vision.segmenters import OpenCVCoralSegmenter, RembgSalientSegmenter, SAM2PromptedSegmenter

logger = logging.getLogger(__name__)


def _torch_device_label() -> str:
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _file_size_mb(path: Path) -> float:
    try:
        return round(path.stat().st_size / 1_000_000.0, 1)
    except OSError:
        return 0.0


def _dinov2_cached_locally(models_dir: Path) -> bool:
    """Best-effort check whether DINOv2-S weights are cached locally or timm is installed."""
    hf_roots = [
        Path.home() / ".cache" / "huggingface" / "hub",
        models_dir / ".cache" / "huggingface" / "hub",
    ]
    for root in hf_roots:
        if root.exists():
            for _ in root.glob("*dinov2*"):
                return True
    return importlib.util.find_spec("timm") is not None


class _FastDINOv2ReIDAdapter:
    """Drop-in `TimmFeatureExtractor`-compatible wrapper backed by `FastCoralPipeline`."""

    def __init__(self, pipeline: Any) -> None:
        self._pipeline = pipeline
        self._lock = threading.Lock()
        self._last_key: tuple[int, tuple[int, ...], bytes] | None = None
        self._last_patches: list[np.ndarray] | None = None

    @staticmethod
    def _cache_key(crops: np.ndarray, masks: np.ndarray) -> tuple[int, tuple[int, ...], bytes]:
        c_arr = np.asarray(crops)
        m_arr = np.asarray(masks)
        sig = c_arr.ravel()[:2048].tobytes() + m_arr.ravel()[:1024].tobytes()
        return (len(c_arr), tuple(c_arr.shape), sig)

    def extract_multiview(
        self,
        crops: np.ndarray,
        masks: np.ndarray,
        tta_mode: str = "rot12_persp",
    ) -> np.ndarray:
        mv_embs, patch_tokens = self._pipeline.extract_reid_batch(
            crops,
            masks,
            tta_mode=tta_mode,
            fg_threshold=0.20,
        )
        with self._lock:
            self._last_key = self._cache_key(crops, masks)
            self._last_patches = patch_tokens
        return mv_embs

    def extract_foreground_patch_tokens(
        self,
        crops: np.ndarray,
        masks: np.ndarray,
        fg_threshold: float = 0.20,
    ) -> list[np.ndarray]:
        key = self._cache_key(crops, masks)
        with self._lock:
            if fg_threshold == 0.20 and self._last_key == key and self._last_patches is not None:
                return self._last_patches
        _, patch_tokens = self._pipeline.extract_reid_batch(
            crops,
            masks,
            tta_mode="none",
            fg_threshold=fg_threshold,
        )
        return patch_tokens

    def extract_images(self, images_rgb: list[np.ndarray] | np.ndarray) -> np.ndarray:
        return self._pipeline.extract_images_fast(images_rgb)


class ModelRegistry:
    """Thread-safe lazy registry managing all local ONNX/PyTorch models and cloud hooks."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.RLock()
        self._segmenters: dict[str, Any] = {}
        self._sam2: SAM2PromptedSegmenter | None = None
        self._gemini: Any | None = None
        self._reid_extractors: dict[str, Any] = {}
        self._hooks: dict[str, Any] = {}
        self._fast_pipeline: Any | None = None
        self._warmup_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="polyp-reg-warm")
        self._warmup_future: Future[dict[str, float]] | None = None

        # Ensure rembg always resolves local offline weights in models/rembg with zero internet!
        self._ensure_u2net_home()

    def _ensure_u2net_home(self) -> Path:
        rembg_dir = (self.settings.resolved_models_dir / "rembg").resolve()
        rembg_dir.mkdir(parents=True, exist_ok=True)
        os.environ["U2NET_HOME"] = str(rembg_dir)
        return rembg_dir

    def calibrate_ruler(
        self,
        bgr: np.ndarray,
        hint_ruler_type: str | None = None,
    ) -> RulerCalibration:
        """Run automatic 3-type scale bar calibration (blue_slate / tank_banger / grid_slate)."""
        hint = None if hint_ruler_type in (None, "", "auto") else hint_ruler_type
        return calibrate_ruler_auto(bgr, hint_ruler_type=hint)

    def get_segmenter(self, seg_model: str = "isnet") -> Any:
        """Return lazily instantiated offline segmenter (`isnet`, `birefnet`, or `opencv`)."""
        key = (seg_model or "isnet").strip().lower()
        with self._lock:
            if key in self._segmenters:
                return self._segmenters[key]

            if key == "opencv":
                seg: Any = OpenCVCoralSegmenter(work_width=1000)
            elif key == "isnet":
                self._ensure_u2net_home()
                seg = RembgSalientSegmenter(model_name="isnet-general-use", work_width=1024)
            elif key == "birefnet":
                self._ensure_u2net_home()
                seg = RembgSalientSegmenter(model_name="birefnet-general-lite", work_width=1024)
            else:
                raise ValueError(
                    f"Unsupported seg_model: {seg_model!r}. Expected 'isnet', 'birefnet', or 'opencv'."
                )

            self._segmenters[key] = seg
            return seg

    def get_sam2(self) -> SAM2PromptedSegmenter:
        """Return lazily loaded SAM 2.1 Tiny interactive segmenter."""
        with self._lock:
            if self._sam2 is None:
                weights = self.settings.resolved_models_dir / "sam2.1_t.pt"
                if not weights.exists():
                    raise FileNotFoundError(f"SAM 2.1 Tiny weights not found at {weights}")
                self._sam2 = SAM2PromptedSegmenter(weights=str(weights))
            return self._sam2

    def get_gemini(self) -> Any:
        """Return lazily loaded Gemini 4 Carbon analyzer (strictly opt-in)."""
        key = self.settings.effective_gemini_key
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not configured; cloud assist is disabled in offline mode.")
        with self._lock:
            if self._gemini is None:
                from polyp_vision.cloud_and_sam3 import GeminiCoralAnalyzer

                self._gemini = GeminiCoralAnalyzer(api_key=key)
            return self._gemini

    def get_fast_pipeline(self, mode: str | None = None) -> Any:
        """Lazily instantiate `FastCoralPipeline(mode='mps_auto')` (auto-falls back to CPU)."""
        with self._lock:
            hooked = self._hooks.get("fast_pipeline")
            if hooked is not None:
                return hooked
            if self._fast_pipeline is not None:
                return self._fast_pipeline

            from polyp_vision.fast_pipeline import FastCoralPipeline

            isnet_onnx = (self.settings.resolved_models_dir / "rembg" / "isnet-general-use.onnx").resolve()
            if not isnet_onnx.is_file():
                raise FileNotFoundError(f"ISNet ONNX weights not found at {isnet_onnx}")

            cache_dir = (self.settings.resolved_models_dir / ".cache").resolve()
            cache_dir.mkdir(parents=True, exist_ok=True)
            resolved_mode = mode or os.environ.get("POLYP_FAST_MODE", "mps_auto")
            if resolved_mode not in ("mps_auto", "cpu_only"):
                resolved_mode = "mps_auto"

            self._fast_pipeline = FastCoralPipeline(
                mode=resolved_mode,  # type: ignore[arg-type]
                isnet_onnx_path=isnet_onnx,
                cache_dir=cache_dir,
                enable_reid=True,
            )
            return self._fast_pipeline

    def warmup_async(self) -> Future[dict[str, float]] | None:
        """Non-blocking background warmup of `FastCoralPipeline` for FastAPI lifespan startup.

        Skipped automatically during pytest (`PYTEST_CURRENT_TEST` or `pytest` loaded) or when
        `POLYP_DISABLE_WARMUP=1` is set so unit tests remain fast and lightweight.
        """
        if (
            os.environ.get("POLYP_DISABLE_WARMUP") == "1"
            or os.environ.get("PYTEST_CURRENT_TEST")
            or "pytest" in sys.modules
        ):
            return None

        isnet_onnx = self.settings.resolved_models_dir / "rembg" / "isnet-general-use.onnx"
        if not isnet_onnx.is_file():
            return None

        with self._lock:
            if self._warmup_future is not None:
                return self._warmup_future

            def _do_warmup() -> dict[str, float]:
                try:
                    pipe = self.get_fast_pipeline()
                    return pipe.warmup()
                except Exception as exc:
                    logger.warning("FastCoralPipeline background warmup skipped: %s", exc)
                    return {}

            self._warmup_future = self._warmup_executor.submit(_do_warmup)
            return self._warmup_future

    def get_reid_extractor(self, engine: str = "winner_lite_89mb") -> Any:
        """Return lazily loaded local offline Re-ID feature extractor (uses fused FastCoralPipeline)."""
        key = (engine or "winner_lite_89mb").strip().lower()
        with self._lock:
            if key in self._reid_extractors:
                return self._reid_extractors[key]

            if key in ("winner_lite_89mb", "dinov2"):
                try:
                    pipe = self.get_fast_pipeline()
                    ext: Any = _FastDINOv2ReIDAdapter(pipe)
                except Exception as exc:
                    logger.debug("FastCoralPipeline unavailable for Re-ID (%s); falling back to TimmFeatureExtractor", exc)
                    from polyp_vision.reid import TimmFeatureExtractor

                    ext = TimmFeatureExtractor(
                        "vit_small_patch14_reg4_dinov2.lvd142m",
                        input_size_override=336,
                    )
            elif key == "dual_202mb":
                from polyp_vision.reid import TimmFeatureExtractor

                dino = self.get_reid_extractor("winner_lite_89mb")
                mega = TimmFeatureExtractor("hf-hub:BVRA/MegaDescriptor-T-224")
                ext = {"dinov2": dino, "megadescriptor": mega}
            else:
                raise ValueError(f"Unsupported reid_engine: {engine!r}")

            self._reid_extractors[key] = ext
            return ext

    def register_hook(self, name: str, value: Any) -> None:
        """Register an optional extension hook (e.g. `reid`, `fast_pipeline`)."""
        with self._lock:
            self._hooks[name] = value

    def get_hook(self, name: str, factory: Callable[[], Any] | None = None) -> Any | None:
        """Retrieve or lazily create an optional extension hook."""
        with self._lock:
            if name not in self._hooks and factory is not None:
                self._hooks[name] = factory()
            return self._hooks.get(name)

    def check_chdb_available(self) -> bool:
        """Check whether embedded ClickHouse `chdb` is installed."""
        return importlib.util.find_spec("chdb") is not None

    def check_slm_online(self, timeout_s: float = 0.5) -> bool:
        """Quick non-blocking local probe to check if Ollama SLM server is reachable."""
        base = self.settings.slm_url.rstrip("/")
        url = f"{base}/models"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return 200 <= int(resp.status) < 300
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return False

    def get_status(self, check_slm: bool = True) -> dict[str, dict[str, Any]]:
        """Return local readiness metadata for all 8 engines per `.docs/api_contract.md`."""
        models_dir = self.settings.resolved_models_dir
        rembg_dir = models_dir / "rembg"
        isnet_path = rembg_dir / "isnet-general-use.onnx"
        birefnet_path = rembg_dir / "birefnet-general-lite.onnx"
        sam2_path = models_dir / "sam2.1_t.pt"

        isnet_ok = isnet_path.is_file()
        birefnet_ok = birefnet_path.is_file()
        sam2_ok = sam2_path.is_file()
        dino_ok = _dinov2_cached_locally(models_dir)
        gemini_ok = bool(self.settings.effective_gemini_key)
        chdb_ok = self.check_chdb_available()
        slm_ok = self.check_slm_online() if check_slm else False
        dev = _torch_device_label()
        fast_seg_dev = self._fast_pipeline.device_seg if self._fast_pipeline is not None else "cpu_onnx"
        fast_reid_dev = self._fast_pipeline.device_reid if self._fast_pipeline is not None else dev

        return {
            "ruler": {
                "available": True,
                "size_mb": 0.0,
                "device": "cpu",
                "note": "3-type automatic scale calibrator (blue_slate, tank_banger, grid_slate)",
            },
            "isnet": {
                "available": isnet_ok,
                "size_mb": _file_size_mb(isnet_path) if isnet_ok else 178.6,
                "device": fast_seg_dev,
                "note": "Default fast offline segmenter (FastCoralPipeline)"
                if isnet_ok
                else f"Missing weight: {isnet_path.name}",
            },
            "birefnet": {
                "available": birefnet_ok,
                "size_mb": _file_size_mb(birefnet_path) if birefnet_ok else 224.0,
                "device": "cpu_onnx",
                "note": "High-accuracy offline segmenter (~4.9s CPU)"
                if birefnet_ok
                else f"Missing weight: {birefnet_path.name}",
            },
            "sam2": {
                "available": sam2_ok,
                "size_mb": _file_size_mb(sam2_path) if sam2_ok else 78.1,
                "device": dev,
                "note": "Interactive 1-click point mask refiner"
                if sam2_ok
                else f"Missing weight: {sam2_path.name}",
            },
            "dinov2_reid": {
                "available": dino_ok,
                "size_mb": 89.0,
                "device": fast_reid_dev,
                "note": "Single-89MB Winner-Lite DINOv2-S Re-ID backbone"
                if dino_ok
                else "timm / DINOv2-S not available",
            },
            "gemini": {
                "available": gemini_ok,
                "size_mb": 0.0,
                "device": "cloud_opt_in",
                "note": "Gemini 4 Carbon (~87 KB/photo, opt-in)"
                if gemini_ok
                else "GEMINI_API_KEY not configured (offline mode)",
            },
            "chdb": {
                "available": chdb_ok,
                "size_mb": 0.0,
                "device": "cpu",
                "note": "Embedded ClickHouse SQL analytics engine"
                if chdb_ok
                else "chDB unavailable — SQLite analytics fallback active",
            },
            "slm": {
                "available": slm_ok,
                "size_mb": 2500.0,
                "device": "local_ollama",
                "note": f"Ollama {self.settings.slm_model} online"
                if slm_ok
                else f"Ollama offline — deterministic local fallback active ({self.settings.slm_model})",
            },
        }


_registry_lock = threading.Lock()
_default_registry: ModelRegistry | None = None


def get_model_registry(settings: Settings | None = None) -> ModelRegistry:
    """Return global lazy singleton ModelRegistry (or construct one for custom settings)."""
    global _default_registry
    with _registry_lock:
        if settings is not None:
            if _default_registry is None or _default_registry.settings is not settings:
                _default_registry = ModelRegistry(settings)
            return _default_registry
        if _default_registry is None:
            _default_registry = ModelRegistry(get_settings())
        return _default_registry
