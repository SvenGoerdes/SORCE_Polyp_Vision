"""Gemini multimodal vision analyzer and Meta SAM 3 MPS segmenter."""

from __future__ import annotations

import base64
import io
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from PIL import Image

from polyp_vision.segmenters import SegmentationResult, _keep_primary_coral_component, _mask_to_bbox


@dataclass
class GeminiAnalysisResult:
    model_name: str
    payload_bytes: int
    latency_ms: float
    coral_bbox: tuple[int, int, int, int] | None  # full-res (x1, y1, x2, y2)
    coral_mask: np.ndarray | None  # full-res bool (H, W)
    ruler_type: str
    ruler_px_per_cm: float | None
    conditions: list[str] = field(default_factory=list)
    needs_manual_review: bool = False
    confidence: float = 0.0
    notes: str = ""
    raw_json: dict[str, Any] = field(default_factory=dict)


def compress_for_field_upload(
    bgr: np.ndarray,
    max_side: int = 1024,
    jpeg_quality: int = 82,
) -> tuple[bytes, float]:
    """Resize and JPEG-compress a coral photo for low-bandwidth Indonesian mobile upload.

    Returns (jpeg_bytes, scale_factor_applied).
    """
    H, W = bgr.shape[:2]
    scale = min(1.0, max_side / float(max(H, W)))
    if scale < 1.0:
        resized = cv2.resize(bgr, (int(round(W * scale)), int(round(H * scale))), interpolation=cv2.INTER_AREA)
    else:
        resized = bgr
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    return buf.getvalue(), scale


class GeminiCoralAnalyzer:
    """Google Gemini multimodal coral detector, scale reader, and health assessor."""

    def __init__(
        self,
        model: str = "gemini-4-carbon",
        api_key: str | None = None,
        thinking_level: str | None = "LOW",
        timeout_ms: int = 45_000,
    ):
        from google import genai
        from google.genai import types

        self.model = model
        self.thinking_level = thinking_level
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise ValueError("Missing GEMINI_API_KEY in environment or .env")
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=timeout_ms))

    def _build_config(self) -> Any:
        from google.genai import types

        kwargs: dict[str, Any] = {
            "temperature": 0.1,
            "response_mime_type": "application/json",
        }
        if "2.5" in self.model:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        elif self.thinking_level and ("4-" in self.model or "3." in self.model or "3-" in self.model):
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=self.thinking_level)
        return types.GenerateContentConfig(**kwargs)

    def analyze(self, bgr: np.ndarray, max_side: int = 1024) -> GeminiAnalysisResult:
        from google.genai import types

        H, W = bgr.shape[:2]
        jpeg_bytes, _ = compress_for_field_upload(bgr, max_side=max_side)

        prompt = (
            "You are a marine biology coral restoration measurement assistant analyzing an underwater "
            "nursery coral fragment photograph with a centimeter ruler/scale bar.\n"
            "Return ONLY a valid JSON object with these exact keys:\n"
            "{\n"
            '  "coral_box_2d": [ymin, xmin, ymax, xmax],  // tight box around ONLY the central foreground coral fragment (0-1000 normalized; exclude background reef, gloved hand, ruler, fishing line)\n'
            '  "ruler_type": "blue_slate" | "tank_banger" | "grid_slate" | "other" | "none",\n'
            '  "ruler_box_2d": [ymin, xmin, ymax, xmax],\n'
            '  "scale_ticks": [\n'
            '    {"cm": <number>, "x": <0-1000>, "y": <0-1000>},\n'
            '    {"cm": <number>, "x": <0-1000>, "y": <0-1000>}\n'
            "  ],  // Pick TWO or more clearly visible, widely separated integer centimeter tick marks on the ruler (e.g. 2 cm and 10 cm, or 1 cm and 5 cm) right on the tick line!\n"
            '  "conditions": [  // one or more of: "alive_healthy", "dead", "missing_or_dislodged", "bleached", "partially_bleached", "diseased", "damaged", "partial_mortality", "uncertain"\n'
            "  ],\n"
            '  "needs_manual_review": true | false,\n'
            '  "confidence": 0.0 to 1.0,\n'
            '  "notes": "brief scientific note on coral health & scale readability"\n'
            "}\n"
        )

        t0 = time.perf_counter()
        response = self.client.models.generate_content(
            model=self.model,
            contents=[
                types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
                prompt,
            ],
            config=self._build_config(),
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        txt = (response.text or "").strip()
        if txt.startswith("```"):
            txt = txt.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        raw = json.loads(txt)

        coral_bbox = None
        if raw.get("coral_box_2d") and len(raw["coral_box_2d"]) == 4:
            ymin, xmin, ymax, xmax = raw["coral_box_2d"]
            coral_bbox = (
                int(round(xmin / 1000.0 * W)),
                int(round(ymin / 1000.0 * H)),
                int(round(xmax / 1000.0 * W)),
                int(round(ymax / 1000.0 * H)),
            )

        px_per_cm = None
        ticks = raw.get("scale_ticks") or []
        valid_ticks = [
            t for t in ticks if isinstance(t, dict) and all(k in t for k in ("cm", "x", "y"))
        ]
        if len(valid_ticks) >= 2:
            # Use widest centimeter span (minimizes quantization error)
            valid_ticks.sort(key=lambda t: float(t["cm"]))
            t1, t2 = valid_ticks[0], valid_ticks[-1]
            dcm = abs(float(t2["cm"]) - float(t1["cm"]))
            if dcm >= 1.0:
                dx = (float(t2["x"]) - float(t1["x"])) / 1000.0 * W
                dy = (float(t2["y"]) - float(t1["y"])) / 1000.0 * H
                dist_px = float(np.hypot(dx, dy))
                if dist_px > 50.0:
                    px_per_cm = dist_px / dcm

        return GeminiAnalysisResult(
            model_name=self.model,
            payload_bytes=len(jpeg_bytes),
            latency_ms=latency_ms,
            coral_bbox=coral_bbox,
            coral_mask=None,
            ruler_type=str(raw.get("ruler_type", "unknown")),
            ruler_px_per_cm=px_per_cm,
            conditions=list(raw.get("conditions", [])),
            needs_manual_review=bool(raw.get("needs_manual_review", False)),
            confidence=float(raw.get("confidence", 0.0)),
            notes=str(raw.get("notes", "")),
            raw_json=raw,
        )

    def segment_mask(self, bgr: np.ndarray, max_side: int = 1024) -> SegmentationResult:
        """Request native Gemini segmentation mask for the central coral fragment."""
        from google.genai import types

        H, W = bgr.shape[:2]
        jpeg_bytes, _ = compress_for_field_upload(bgr, max_side=max_side)
        prompt = (
            "Give the segmentation mask for ONLY the central foreground coral fragment "
            "(exclude the ruler, gloved hand, background reef, and thin fishing line). "
            'Output a JSON list of segmentation masks where each entry contains the 2D bounding box in the key "box_2d", '
            'the segmentation mask in key "mask", and the text label in the key "label".'
        )
        t0 = time.perf_counter()
        response = self.client.models.generate_content(
            model=self.model,
            contents=[
                types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
                prompt,
            ],
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        items = json.loads(response.text)
        if isinstance(items, dict):
            items = [items]

        mask_full = np.zeros((H, W), dtype=bool)
        bbox = None
        for item in items:
            box = item.get("box_2d")
            mask_b64 = item.get("mask")
            if not box or not mask_b64:
                continue
            ymin, xmin, ymax, xmax = box
            x1 = max(0, int(round(xmin / 1000.0 * W)))
            y1 = max(0, int(round(ymin / 1000.0 * H)))
            x2 = min(W, int(round(xmax / 1000.0 * W)))
            y2 = min(H, int(round(ymax / 1000.0 * H)))
            if x2 <= x1 or y2 <= y1:
                continue
            if "," in mask_b64:
                mask_b64 = mask_b64.split(",", 1)[1]
            m_png = Image.open(io.BytesIO(base64.b64decode(mask_b64))).convert("L")
            m_arr = np.array(m_png.resize((x2 - x1, y2 - y1), Image.Resampling.BILINEAR)) > 127
            mask_full[y1:y2, x1:x2] |= m_arr
            bbox = (x1, y1, x2, y2)
            break

        return SegmentationResult(
            model_name=f"gemini_seg_{self.model}",
            mask=mask_full,
            bbox=bbox or _mask_to_bbox(mask_full),
            area_px=int(mask_full.sum()),
            inference_ms=latency_ms,
            device="cloud_gemini",
        )


class SAM3CoralSegmenter:
    """Meta SAM 3 Promptable Concept Segmentation on Apple Silicon MPS.

    Requires gated Hugging Face access to ``facebook/sam3`` (set ``HF_TOKEN`` in ``.env``)
    or a local ``sam3.pt`` checkpoint.
    """

    def __init__(self, weights: str = "sam3.pt", device: str = "mps", conf: float = 0.25):
        from ultralytics.models.sam import SAM3SemanticPredictor

        self.weights = weights
        self.device = device
        self.name = f"sam3_concept_{device}"
        self.predictor = SAM3SemanticPredictor(
            overrides={
                "model": weights,
                "task": "segment",
                "device": device,
                "conf": conf,
                "imgsz": 644,
                "save": False,
                "verbose": False,
            }
        )

    def segment(
        self,
        bgr: np.ndarray,
        prompts: list[str] | None = None,
        exclude_mask: np.ndarray | None = None,
    ) -> SegmentationResult:
        t0 = time.perf_counter()
        H, W = bgr.shape[:2]
        prompts = prompts or ["coral fragment"]
        self.predictor.set_image(bgr)
        results = self.predictor(text=prompts)
        res = results[0] if isinstance(results, list) else results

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
                notes="No SAM3 mask returned",
            )

        masks_np = res.masks.data.cpu().numpy()
        # Pick central foreground mask
        best_m = None
        best_score = -1.0
        for m in masks_np:
            mb = m > 0.5
            frac = float(mb.mean())
            if frac < 0.005 or frac > 0.75:
                continue
            ys, xs = np.where(mb)
            dist = np.hypot(xs.mean() / mb.shape[1] - 0.5, ys.mean() / mb.shape[0] - 0.5)
            score = frac * np.exp(-3.0 * dist)
            if score > best_score:
                best_score = score
                best_m = mb
        if best_m is None:
            best_m = masks_np[0] > 0.5

        mask_full = cv2.resize(best_m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        mask_full = _keep_primary_coral_component(mask_full, exclude_mask=exclude_mask)
        ms = (time.perf_counter() - t0) * 1000.0
        return SegmentationResult(
            model_name=self.name,
            mask=mask_full,
            bbox=_mask_to_bbox(mask_full),
            area_px=int(mask_full.sum()),
            inference_ms=ms,
            device=self.device,
        )
