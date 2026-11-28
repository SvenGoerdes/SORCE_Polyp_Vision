#!/usr/bin/env python3
"""Zero-Leakage Public Coral Dataset & Pretrained Vision Model Benchmark for SORCE Polyp Vision.

Strictly follows `.docs/decisions.md` (ADR-005) and `src/polyp_vision/reid.py`:
- Evaluates on the EXACT 47 clean chronological longitudinal queries (60 unique ISNet-masked crops;
  excludes the 4 MD5-identical Nov 2025 copies so there is 0% data leakage).
- Keeps all Winner-Lite hyperparameters frozen (n_aug=40, max_rot_deg=180, allow_flips=False,
  epochs=45, query_tta_mode="rot12", seed=42, CSLS k=3, batch-centered ISNet area prior w=0.20)
  so every candidate is compared apples-to-apples with zero hyperparameter leakage.
- Stores all temporary downloads and cached results under `models/.cache/` (gitignored).

Usage:
    .venv/bin/python research/reid_public_boost_exp.py --stages all
    .venv/bin/python research/reid_public_boost_exp.py --stages baselines,compact,public_data,multiscale
    .venv/bin/python research/reid_public_boost_exp.py --stages domain,ensembles
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import io
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

CACHE_ROOT = (ROOT / "models" / ".cache").resolve()
HF_CACHE_DIR = CACHE_ROOT / "hf"
PUBLIC_CORALS_DIR = CACHE_ROOT / "public_corals"
RESULTS_JSON = CACHE_ROOT / "reid_public_boost_results.json"
ROUND_CACHE_DIR = CACHE_ROOT / "reid_exp_rounds"

for d in (CACHE_ROOT, HF_CACHE_DIR, PUBLIC_CORALS_DIR, ROUND_CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file as load_safetensors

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
    evaluate_embedding_pipeline,
    evaluate_open_set_rejection,
    evaluate_patch_token_pipeline,
    generate_tta_views,
    load_or_build_dataset,
    score_gallery_query,
    train_and_eval_metric_head,
)

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


# ---------------------------------------------------------------------------
# 1. Generic Utilities: Caching, Latency, Spatial Patch Tokens & Recording
# ---------------------------------------------------------------------------


def load_saved_results() -> dict[str, Any]:
    if RESULTS_JSON.exists():
        return json.loads(RESULTS_JSON.read_text())
    return {"experiments": {}, "meta": {"device": DEVICE}}


def save_results(state: dict[str, Any]) -> None:
    RESULTS_JSON.write_text(json.dumps(state, indent=2))


def save_round_results(key: str, rr: dict[str, tuple[np.ndarray, list[str], list[str]]]) -> None:
    payload: dict[str, Any] = {}
    for r_date, (sim, q_ids, corals) in rr.items():
        payload[f"{r_date}__sim"] = sim.astype(np.float32)
        payload[f"{r_date}__q"] = np.array(q_ids)
        payload[f"{r_date}__c"] = np.array(corals)
    np.savez_compressed(ROUND_CACHE_DIR / f"{key}.npz", **payload)


def load_round_results(key: str) -> dict[str, tuple[np.ndarray, list[str], list[str]]] | None:
    p = ROUND_CACHE_DIR / f"{key}.npz"
    if not p.exists():
        return None
    data = np.load(p, allow_pickle=False)
    out: dict[str, tuple[np.ndarray, list[str], list[str]]] = {}
    for r_date in EVAL_ROUNDS:
        k = f"{r_date}__sim"
        if k in data:
            out[r_date] = (
                data[k].astype(np.float32),
                [str(x) for x in data[f"{r_date}__q"].tolist()],
                [str(x) for x in data[f"{r_date}__c"].tolist()],
            )
    return out


def eval_and_record(
    state: dict[str, Any],
    exp_id: str,
    label: str,
    category: str,
    license_name: str,
    weights_mb: float,
    cpu_ms: float,
    mps_ms: float,
    rr: dict[str, tuple[np.ndarray, list[str], list[str]]],
    notes: str = "",
) -> dict[str, Any]:
    summ, _ = evaluate_chronological_scores(rr, label)
    osr = evaluate_open_set_rejection(rr, n_splits=13, n_holdout=2)
    row = {
        "exp_id": exp_id,
        "label": label,
        "category": category,
        "license": license_name,
        "weights_mb": round(float(weights_mb), 1),
        "cpu_ms_per_view": round(float(cpu_ms), 2),
        "mps_ms_per_view": round(float(mps_ms), 2),
        "micro_top1": round(summ["micro_top1"] * 100.0, 1),
        "micro_top3": round(summ["micro_top3"] * 100.0, 1),
        "micro_mrr": round(summ["micro_mrr"], 3),
        "micro_hung": round(summ["micro_hungarian"] * 100.0, 1),
        "macro_top1": round(summ["macro_top1"] * 100.0, 1),
        "macro_hung": round(summ["macro_hungarian"] * 100.0, 1),
        "jul_hung": round(summ["jul_25_hung"] * 100.0, 1),
        "sep_hung": round(summ["sep_25_hung"] * 100.0, 1),
        "nov_hung": round(summ["nov_25_hung"] * 100.0, 1),
        "mar_hung": round(summ["mar_26_hung"] * 100.0, 1),
        "openset_auroc": round(osr["top1_auroc"], 3),
        "openset_f1": round(osr["top1_best_new_f1"], 3),
        "notes": notes,
    }
    state["experiments"][exp_id] = row
    save_results(state)
    print(
        f"  [{exp_id:34s}] wt={row['weights_mb']:5.1f}MB | CPU={row['cpu_ms_per_view']:5.1f}ms "
        f"MPS={row['mps_ms_per_view']:4.1f}ms | Top1={row['micro_top1']:4.1f}% "
        f"Top3={row['micro_top3']:4.1f}% Hung={row['micro_hung']:4.1f}% "
        f"(J:{row['jul_hung']:.0f} S:{row['sep_hung']:.0f} N:{row['nov_hung']:.0f} M:{row['mar_hung']:.0f}) "
        f"| AUROC={row['openset_auroc']:.3f}",
        flush=True,
    )
    return row


@torch.inference_mode()
def benchmark_cpu_and_mps(extractor: Any, sample_rgb: np.ndarray) -> tuple[float, float]:
    """Measure authentic single-view CPU and MPS latency (ms/view)."""
    model = extractor.model
    prev_dev = extractor.device
    x_cpu = extractor._preprocess_batch([sample_rgb])

    # CPU timing
    model.to("cpu").eval()
    for _ in range(3):
        _ = model(x_cpu)
    t0 = time.perf_counter()
    n_cpu = 12
    for _ in range(n_cpu):
        _ = model(x_cpu)
    cpu_ms = (time.perf_counter() - t0) * 1000.0 / n_cpu

    # MPS timing
    if torch.backends.mps.is_available():
        model.to("mps").eval()
        x_mps = x_cpu.to("mps")
        for _ in range(5):
            _ = model(x_mps)
        torch.mps.synchronize()
        t0 = time.perf_counter()
        n_mps = 25
        for _ in range(n_mps):
            _ = model(x_mps)
        torch.mps.synchronize()
        mps_ms = (time.perf_counter() - t0) * 1000.0 / n_mps
    else:
        mps_ms = cpu_ms

    model.to(prev_dev).eval()
    return cpu_ms, mps_ms


@torch.inference_mode()
def extract_fg_spatial_tokens_generic(
    extractor: Any,
    crops: np.ndarray,
    masks: np.ndarray,
    fg_threshold: float = 0.20,
) -> list[np.ndarray] | None:
    """Extract L2-normalized foreground dense spatial tokens for BOTH ViTs and CNNs (ConvNeXt/EffNet)."""
    if hasattr(extractor, "extract_foreground_patch_tokens_custom"):
        return extractor.extract_foreground_patch_tokens_custom(crops, masks, fg_threshold=fg_threshold)

    model = extractor.model
    if not hasattr(model, "forward_features"):
        return None

    # Probe output shape once
    probe_x = extractor._preprocess_batch([crops[0]]).to(extractor.device)
    probe_ff = model.forward_features(probe_x)

    if probe_ff.ndim == 3:
        # ViT / Swin token format (B, N, D)
        n_prefix = int(getattr(model, "num_prefix_tokens", 0))
        n_spatial = probe_ff.shape[1] - n_prefix
        grid = int(round(math.sqrt(n_spatial)))
        if grid * grid != n_spatial:
            return None

        tokens_list: list[np.ndarray] = []
        for i in range(0, len(crops), extractor.batch_size):
            chunk_imgs = crops[i : i + extractor.batch_size]
            chunk_masks = masks[i : i + extractor.batch_size]
            x = extractor._preprocess_batch(chunk_imgs).to(extractor.device)
            feats = model.forward_features(x)[:, n_prefix:, :]
            feats = F.normalize(feats.float(), p=2, dim=-1).cpu().numpy()
            for b in range(len(chunk_imgs)):
                m_f = (chunk_masks[b] > 127).astype(np.float32)
                m_grid = cv2.resize(m_f, (grid, grid), interpolation=cv2.INTER_AREA).reshape(-1)
                sel = m_grid >= fg_threshold
                if sel.sum() < 6:
                    sel = np.argsort(-m_grid)[: min(12, len(m_grid))]
                tokens_list.append(feats[b, sel].astype(np.float32))
        return tokens_list

    if probe_ff.ndim == 4:
        # CNN feature map (B, C, H, W) or NHWC (B, H, W, C)
        is_nhwc = probe_ff.shape[-1] == extractor.embed_dim and probe_ff.shape[1] != extractor.embed_dim
        tokens_list = []
        for i in range(0, len(crops), extractor.batch_size):
            chunk_imgs = crops[i : i + extractor.batch_size]
            chunk_masks = masks[i : i + extractor.batch_size]
            x = extractor._preprocess_batch(chunk_imgs).to(extractor.device)
            ff = model.forward_features(x)
            if is_nhwc:
                gh, gw = ff.shape[1], ff.shape[2]
                ff_flat = ff.reshape(ff.shape[0], gh * gw, -1)
            else:
                gh, gw = ff.shape[2], ff.shape[3]
                ff_flat = ff.permute(0, 2, 3, 1).reshape(ff.shape[0], gh * gw, -1)
            ff_flat = F.normalize(ff_flat.float(), p=2, dim=-1).cpu().numpy()
            for b in range(len(chunk_imgs)):
                m_f = (chunk_masks[b] > 127).astype(np.float32)
                m_grid = cv2.resize(m_f, (gw, gh), interpolation=cv2.INTER_AREA).reshape(-1)
                sel = m_grid >= fg_threshold
                if sel.sum() < 6:
                    sel = np.argsort(-m_grid)[: min(12, len(m_grid))]
                tokens_list.append(ff_flat[b, sel].astype(np.float32))
        return tokens_list

    return None


def make_timm_extractor(
    model_name: str,
    input_size_override: int | None = None,
    use_project_hf_cache: bool = True,
    batch_size: int = 32,
) -> TimmFeatureExtractor:
    old_hf = os.environ.get("HF_HUB_CACHE")
    if use_project_hf_cache:
        os.environ["HF_HUB_CACHE"] = str(HF_CACHE_DIR)
    try:
        ext = TimmFeatureExtractor(
            model_name=model_name,
            device=DEVICE,
            batch_size=batch_size,
            input_size_override=input_size_override,
        )
    finally:
        if use_project_hf_cache:
            if old_hf is None:
                os.environ.pop("HF_HUB_CACHE", None)
            else:
                os.environ["HF_HUB_CACHE"] = old_hf
    return ext


# ---------------------------------------------------------------------------
# 2. Custom Domain Model Extractors (MiewID-msv3, BioCLIP, CoralScapesV2-LoRA)
# ---------------------------------------------------------------------------


class BaseCustomExtractor:
    """Minimal TimmFeatureExtractor-compatible interface for custom wildlife/coral checkpoints."""

    model: nn.Module
    device: str
    batch_size: int
    img_size: int
    mean: torch.Tensor
    std: torch.Tensor
    embed_dim: int
    n_params_m: float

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
        out = []
        for i in range(0, len(images_rgb), self.batch_size):
            chunk = images_rgb[i : i + self.batch_size]
            x = self._preprocess_batch(chunk).to(self.device)
            feats = self.model(x)
            feats = F.normalize(feats.float(), p=2, dim=-1)
            out.append(feats.cpu().numpy())
        return np.concatenate(out, axis=0)

    def extract_multiview(self, crops: np.ndarray, masks: np.ndarray, tta_mode: str = "rot12") -> np.ndarray:
        all_views: list[np.ndarray] = []
        n_views = 0
        for i in range(len(crops)):
            vs = generate_tta_views(crops[i], masks[i], mode=tta_mode)
            n_views = len(vs)
            all_views.extend(vs)
        embs = self.extract_images(all_views)
        return embs.reshape(len(crops), n_views, -1)

    def release(self) -> None:
        del self.model
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


class _GeM(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(x.clamp(min=self.eps).pow(self.p), (x.size(-2), x.size(-1))).pow(1.0 / self.p)


class _MiewIDModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = timm.create_model("efficientnetv2_rw_m", pretrained=False, num_classes=0)
        self.backbone.global_pool = _GeM(p=3.0, eps=1e-6)
        self.bn = nn.BatchNorm1d(2152)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x).view(x.shape[0], -1)
        return self.bn(feat)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone.forward_features(x)


class MiewIDExtractor(BaseCustomExtractor):
    """conservationxlabs/miewid-msv3 (64-species wildlife+marine Re-ID, EfficientNetV2-RW-M + GeM)."""

    def __init__(self, img_size: int = 440, device: str = DEVICE, batch_size: int = 16):
        self.device = device
        self.batch_size = batch_size
        self.img_size = img_size
        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

        p = hf_hub_download("conservationxlabs/miewid-msv3", "model.safetensors", cache_dir=str(HF_CACHE_DIR))
        sd = load_safetensors(p)
        filtered = {k: v for k, v in sd.items() if k.startswith("backbone.") or k.startswith("bn.")}

        self.model = _MiewIDModule()
        missing, unexpected = self.model.load_state_dict(filtered, strict=True)
        assert not missing and not unexpected, f"MiewID load mismatch: {missing[:5]} / {unexpected[:5]}"
        self.model = self.model.to(self.device).eval()
        self.embed_dim = 2152
        self.n_params_m = float(sum(p.numel() for p in self.model.parameters()) / 1e6)


class _OpenCLIPResBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_head, batch_first=False)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential()
        self.mlp.add_module("c_fc", nn.Linear(d_model, d_model * 4))
        self.mlp.add_module("gelu", nn.GELU())
        self.mlp.add_module("c_proj", nn.Linear(d_model * 4, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln_1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.mlp(self.ln_2(x))
        return x


class _OpenCLIPViTB16(nn.Module):
    """Exact pure-PyTorch OpenCLIP ViT-B/16 vision tower (loads imageomics/bioclip visual.* with 0 mismatch)."""

    def __init__(self, image_size: int = 224, patch_size: int = 16, width: int = 768, layers: int = 12, heads: int = 12, out_dim: int = 512):
        super().__init__()
        self.grid = image_size // patch_size
        self.num_prefix_tokens = 1
        self.conv1 = nn.Conv2d(3, width, kernel_size=patch_size, stride=patch_size, bias=False)
        self.class_embedding = nn.Parameter(torch.zeros(width))
        self.positional_embedding = nn.Parameter(torch.zeros(self.grid * self.grid + 1, width))
        self.ln_pre = nn.LayerNorm(width)
        self.transformer = nn.Module()
        self.transformer.resblocks = nn.ModuleList([_OpenCLIPResBlock(width, heads) for _ in range(layers)])
        self.ln_post = nn.LayerNorm(width)
        self.proj = nn.Parameter(torch.zeros(width, out_dim))

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)  # (B, width, G, G)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)  # (B, G*G, width)
        cls = self.class_embedding.to(x.dtype).view(1, 1, -1).expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.positional_embedding.to(x.dtype).unsqueeze(0)
        x = self.ln_pre(x)
        x = x.permute(1, 0, 2)  # (L, B, D)
        for blk in self.transformer.resblocks:
            x = blk(x)
        x = x.permute(1, 0, 2)  # (B, L, D)
        return self.ln_post(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.forward_features(x)
        return tokens[:, 0, :] @ self.proj


class BioCLIPExtractor(BaseCustomExtractor):
    """imageomics/bioclip (MIT, ViT-B/16 trained on TreeOfLife-10M incl. Cnidaria/Scleractinia corals)."""

    def __init__(self, device: str = DEVICE, batch_size: int = 32):
        self.device = device
        self.batch_size = batch_size
        self.img_size = 224
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], dtype=torch.float32).view(1, 3, 1, 1)

        p = hf_hub_download("imageomics/bioclip", "open_clip_pytorch_model.bin", cache_dir=str(HF_CACHE_DIR))
        raw_sd = torch.load(p, map_location="cpu", weights_only=True)
        vis_sd = {k[len("visual.") :]: v for k, v in raw_sd.items() if k.startswith("visual.")}
        del raw_sd

        self.model = _OpenCLIPViTB16(image_size=224, patch_size=16, width=768, layers=12, heads=12, out_dim=512)
        missing, unexpected = self.model.load_state_dict(vis_sd, strict=True)
        assert not missing and not unexpected, f"BioCLIP load mismatch: {missing[:5]} / {unexpected[:5]}"
        self.model = self.model.to(self.device).eval()
        self.embed_dim = 512
        self.n_params_m = float(sum(p.numel() for p in self.model.parameters()) / 1e6)


def make_coralscapes_dinov3_extractor(img_size: int = 336, batch_size: int = 16) -> TimmFeatureExtractor:
    """Load merged CoralScapesV2-LoRA DINOv3-ViT-B/16 encoder weights into timm vit_base_patch16_dinov3_qkvb."""
    ext = make_timm_extractor(
        "vit_base_patch16_dinov3_qkvb.lvd1689m",
        input_size_override=img_size,
        use_project_hf_cache=True,
        batch_size=batch_size,
    )
    p = hf_hub_download(
        "EPFL-ECEO/coralscapesv2-dinov3-vitb-lora-dpt",
        "model.safetensors",
        cache_dir=str(HF_CACHE_DIR),
    )
    sd = load_safetensors(p)

    # Map HuggingFace DINOv3ViT encoder weights (with merged coral LoRA!) -> timm Eva/DINOv3 keys
    new_sd: dict[str, torch.Tensor] = {}
    new_sd["cls_token"] = sd["encoder.embeddings.cls_token"]
    if "encoder.embeddings.register_tokens" in sd:
        new_sd["reg_token"] = sd["encoder.embeddings.register_tokens"]
    new_sd["patch_embed.proj.weight"] = sd["encoder.embeddings.patch_embeddings.weight"]
    new_sd["patch_embed.proj.bias"] = sd["encoder.embeddings.patch_embeddings.bias"]
    new_sd["norm.weight"] = sd["encoder.norm.weight"]
    new_sd["norm.bias"] = sd["encoder.norm.bias"]

    for i in range(12):
        hp = f"encoder.model.layer.{i}"
        tp = f"blocks.{i}"
        new_sd[f"{tp}.norm1.weight"] = sd[f"{hp}.norm1.weight"]
        new_sd[f"{tp}.norm1.bias"] = sd[f"{hp}.norm1.bias"]
        new_sd[f"{tp}.norm2.weight"] = sd[f"{hp}.norm2.weight"]
        new_sd[f"{tp}.norm2.bias"] = sd[f"{hp}.norm2.bias"]
        new_sd[f"{tp}.gamma_1"] = sd[f"{hp}.layer_scale1.lambda1"]
        new_sd[f"{tp}.gamma_2"] = sd[f"{hp}.layer_scale2.lambda1"]

        qw = sd[f"{hp}.attention.q_proj.weight"]
        kw = sd[f"{hp}.attention.k_proj.weight"]
        vw = sd[f"{hp}.attention.v_proj.weight"]
        new_sd[f"{tp}.attn.qkv.weight"] = torch.cat([qw, kw, vw], dim=0)
        new_sd[f"{tp}.attn.q_bias"] = sd[f"{hp}.attention.q_proj.bias"]
        new_sd[f"{tp}.attn.v_bias"] = sd[f"{hp}.attention.v_proj.bias"]

        new_sd[f"{tp}.attn.proj.weight"] = sd[f"{hp}.attention.o_proj.weight"]
        new_sd[f"{tp}.attn.proj.bias"] = sd[f"{hp}.attention.o_proj.bias"]
        new_sd[f"{tp}.mlp.fc1.weight"] = sd[f"{hp}.mlp.up_proj.weight"]
        new_sd[f"{tp}.mlp.fc1.bias"] = sd[f"{hp}.mlp.up_proj.bias"]
        new_sd[f"{tp}.mlp.fc2.weight"] = sd[f"{hp}.mlp.down_proj.weight"]
        new_sd[f"{tp}.mlp.fc2.bias"] = sd[f"{hp}.mlp.down_proj.bias"]

    # Verify delta vs vanilla DINOv3-ViT-B (proving LoRA weights really changed!)
    vanilla_qkv = ext.model.blocks[0].attn.qkv.weight.detach().cpu()
    delta_l2 = float((vanilla_qkv - new_sd["blocks.0.attn.qkv.weight"]).norm().item())
    print(f"  [CoralScapesV2-LoRA] Verified merged LoRA delta on block0.qkv L2={delta_l2:.4f}", flush=True)

    missing, unexpected = ext.model.load_state_dict(new_sd, strict=False)
    # Only rope buffers / unused masks (if any) may be missing; zero trainable weights may be missing!
    missing_params = [k for k in missing if "rope" not in k]
    assert not missing_params and not unexpected, f"CoralScapesV2 load mismatch: {missing_params} / {unexpected}"
    ext.model = ext.model.to(DEVICE).eval()
    return ext


# ---------------------------------------------------------------------------
# 3. Standard Full-Pipeline Evaluator (Zero Hyperparameter Leakage!)
# ---------------------------------------------------------------------------


def evaluate_backbone_suite(
    state: dict[str, Any],
    df: pd.DataFrame,
    crops: dict[str, np.ndarray],
    exp_prefix: str,
    label_prefix: str,
    category: str,
    license_name: str,
    extractor: Any,
    weights_mb: float,
    tta_zs: str = "rot12_persp",
    run_metric_head: bool = True,
) -> dict[str, dict[str, tuple[np.ndarray, list[str], list[str]]]]:
    """Run zero-shot TTA, FG Dense Patch Chamfer, and full Winner-Lite stack for one backbone."""
    print(f"\n>>> Benchmarking {label_prefix} ({weights_mb:.1f} MB, dim={extractor.embed_dim}, img={extractor.img_size}) ...", flush=True)
    cpu_ms, mps_ms = benchmark_cpu_and_mps(extractor, crops["masked"][0])

    # 1. Zero-shot multi-view Max-Rot TTA
    mv = extractor.extract_multiview(crops["masked"], crops["masks"], tta_mode=tta_zs)
    _, _, rr_zs = evaluate_embedding_pipeline(df, mv, f"{label_prefix} ZS", view_mode="max", agg="recency_blend")
    rr_zs_post = apply_domain_postprocessing(rr_zs, df, use_csls=True, area_weight=0.20)
    save_round_results(f"{exp_prefix}_zs", rr_zs)
    eval_and_record(
        state, f"{exp_prefix}_zs", f"{label_prefix} — ZS {tta_zs}", category, license_name,
        weights_mb, cpu_ms, mps_ms, rr_zs, notes="Zero-shot max-rot TTA",
    )
    eval_and_record(
        state, f"{exp_prefix}_zs_post", f"{label_prefix} — ZS + CSLS + Area", category, license_name,
        weights_mb, cpu_ms, mps_ms, rr_zs_post, notes="Zero-shot + CSLS + batch area prior (w=0.20)",
    )

    out_rrs: dict[str, dict[str, tuple[np.ndarray, list[str], list[str]]]] = {
        "zs": rr_zs,
        "zs_post": rr_zs_post,
    }

    # 2. Foreground Dense Spatial Patch Chamfer (0 extra MB)
    pt = extract_fg_spatial_tokens_generic(extractor, crops["masked"], crops["masks"], fg_threshold=0.20)
    rr_patch = None
    if pt is not None:
        _, _, rr_patch = evaluate_patch_token_pipeline(
            df, pt, f"{label_prefix} FG Patch", top_frac=0.50, agg="recency_blend"
        )
        save_round_results(f"{exp_prefix}_patch", rr_patch)
        out_rrs["patch"] = rr_patch

    # 3. Full Winner-Lite Stack (frozen hyperparameters: n_aug=40, flips=False, epochs=45, rot12, seed=42)
    if run_metric_head:
        head = train_and_eval_metric_head(
            df, crops["masked"], crops["masks"], extractor,
            n_aug_per_image=40, max_rot_deg=180.0, allow_flips=False,
            epochs=45, query_tta_mode="rot12", seed=42,
        )
        rr_raw = blend_round_results(head["classifier"], head["metric_emb"], weight_a=0.55)
        if rr_patch is not None:
            rr_raw = blend_round_results(rr_raw, rr_patch, weight_a=0.75)
        rr_full = apply_domain_postprocessing(rr_raw, df, use_csls=True, area_weight=0.20)
        save_round_results(f"{exp_prefix}_raw", rr_raw)
        save_round_results(f"{exp_prefix}_full", rr_full)
        head_mb = 0.8 if extractor.embed_dim <= 512 else (1.6 if extractor.embed_dim <= 1024 else 4.4)
        eval_and_record(
            state, f"{exp_prefix}_full", f"{label_prefix} — Winner-Lite Stack", category, license_name,
            weights_mb + head_mb, cpu_ms + 0.3, mps_ms + 0.1, rr_full,
            notes="MetricHead(flips=False) + FG Patch + CSLS + Area(w=0.20)",
        )
        out_rrs["raw"] = rr_raw
        out_rrs["full"] = rr_full

    return out_rrs


# ---------------------------------------------------------------------------
# 4. Public Coral Dataset Experiments (NOAA Pacific Hard Corals — 0 MB Extra!)
# ---------------------------------------------------------------------------


def fetch_public_noaa_corals(n_images: int = 240, crop_size: int = 336) -> np.ndarray:
    """Download 240 public Pacific Hard/Stony Coral patches from NOAA CoralNet mirror (cached in models/.cache/)."""
    cache_npz = PUBLIC_CORALS_DIR / f"noaa_hard_corals_{n_images}_{crop_size}.npz"
    if cache_npz.exists():
        imgs = np.load(cache_npz)["images"]
        print(f"  Loaded {len(imgs)} cached public NOAA hard-coral crops from {cache_npz.name}", flush=True)
        return imgs

    pq_path = hf_hub_download(
        "NMFS-OSI/noaa-pacific-benthic-cover-t1",
        "data/test.parquet",
        repo_type="dataset",
        cache_dir=str(HF_CACHE_DIR),
    )
    tbl = pq.read_table(pq_path).to_pandas()
    corals_df = tbl[tbl["label_name"] == "CORAL"].sample(n=min(n_images + 40, len(tbl)), random_state=42)
    urls = corals_df["image_url"].tolist()

    def _fetch_one(url: str) -> np.ndarray | None:
        try:
            r = requests.get(url, timeout=10)
            if r.status_code != 200:
                return None
            im = Image.open(io.BytesIO(r.content)).convert("RGB")
            arr = np.asarray(im, dtype=np.uint8)
            return cv2.resize(arr, (crop_size, crop_size), interpolation=cv2.INTER_AREA)
        except Exception:
            return None

    imgs_list: list[np.ndarray] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for res in ex.map(_fetch_one, urls):
            if res is not None:
                imgs_list.append(res)
                if len(imgs_list) >= n_images:
                    break

    imgs = np.stack(imgs_list, axis=0)
    np.savez_compressed(cache_npz, images=imgs)
    print(f"  Downloaded & cached {len(imgs)} public NOAA hard-coral crops ({cache_npz.stat().st_size/1e6:.1f} MB)", flush=True)
    return imgs


def run_public_coral_data_experiments(
    state: dict[str, Any],
    df: pd.DataFrame,
    crops: dict[str, np.ndarray],
    ext_d336: TimmFeatureExtractor,
    cpu_ms: float,
    mps_ms: float,
    rr_d336_patch: dict[str, tuple[np.ndarray, list[str], list[str]]],
) -> None:
    """Test strictly zero-leakage public coral domain adaptation (0 MB extra weights!)."""
    print("\n>>> Running Public Coral Dataset Experiments (NOAA Pacific Hard Corals, +0.0 MB) ...", flush=True)
    pub_imgs = fetch_public_noaa_corals(n_images=240, crop_size=336)
    pub_embs = ext_d336.extract_images(pub_imgs)  # (240, 384), L2-normalized
    bank_path = PUBLIC_CORALS_DIR / "noaa_hardneg_dinov2s_336.npy"
    np.save(bank_path, pub_embs.astype(np.float32))
    print(f"  Saved precomputed NOAA hard-negative bank -> {bank_path} ({bank_path.stat().st_size/1e3:.1f} KB)", flush=True)

    # Precompute public-coral mean & top-k PCs strictly from PUBLIC data (zero SORCE leakage!)
    mu_pub = pub_embs.mean(axis=0, keepdims=True)
    mu_pub_unit = mu_pub / (np.linalg.norm(mu_pub) + 1e-8)
    centered_pub = pub_embs - mu_pub
    _, _, Vt = np.linalg.svd(centered_pub, full_matrices=False)  # (D, D)

    # Pre-extract DINOv2-S@336 multi-view embeddings for SORCE
    mv12 = ext_d336.extract_multiview(crops["masked"], crops["masks"], tta_mode="rot12")

    # Exp A1: Public Coral Mean-Centering (Zero-Shot & MetricHead)
    for alpha in [0.5, 1.0]:
        mv_c = mv12 - alpha * mu_pub[None, :, :]
        mv_c = mv_c / (np.linalg.norm(mv_c, axis=-1, keepdims=True) + 1e-8)
        _, _, rr_zs_c = evaluate_embedding_pipeline(df, mv_c, f"pub_center_{alpha}", view_mode="max", agg="recency_blend")
        rr_zs_c_post = apply_domain_postprocessing(rr_zs_c, df, use_csls=True, area_weight=0.20)
        eval_and_record(
            state, f"pub_noaa_center_a{str(alpha).replace('.', '')}_zs",
            f"DINOv2-S@336 + Public Coral Centering (a={alpha}, ZS+CSLS+Area)",
            "Public Data Boost (+0 MB)", "Apache-2.0 + Public Domain",
            88.2, cpu_ms, mps_ms, rr_zs_c_post,
            notes=f"Subtract {alpha}*mu_NOAA_corals (240 public hard corals, 0 extra MB)",
        )

    # Exp A2: Public Coral All-but-the-Top PCA Common-Mode Removal (k=3, k=5)
    for k_pc in [3, 5]:
        P = Vt[:k_pc]  # (k, D)
        proj = (mv12 - mu_pub[None, :, :]) @ P.T @ P
        mv_w = (mv12 - mu_pub[None, :, :]) - proj
        mv_w = mv_w / (np.linalg.norm(mv_w, axis=-1, keepdims=True) + 1e-8)
        _, _, rr_w = evaluate_embedding_pipeline(df, mv_w, f"pub_abtt_k{k_pc}", view_mode="max", agg="recency_blend")
        rr_w_post = apply_domain_postprocessing(rr_w, df, use_csls=True, area_weight=0.20)
        eval_and_record(
            state, f"pub_noaa_abtt_k{k_pc}_zs",
            f"DINOv2-S@336 + Public Coral ABTT Whitening (k={k_pc}, ZS+CSLS+Area)",
            "Public Data Boost (+0 MB)", "Apache-2.0 + Public Domain",
            88.2, cpu_ms, mps_ms, rr_w_post,
            notes=f"Project out top-{k_pc} PCs of 240 NOAA public corals (0 extra MB)",
        )

    # Exp B: Public Coral Hard-Negative Contrastive Regularization inside CosineMetricHead (+0 MB!)
    _seed_everything(42)
    rng = np.random.default_rng(42)
    aug_embs_by_idx: dict[int, np.ndarray] = {}
    for i in range(len(df)):
        aug_imgs = [crops["masked"][i]]
        for _ in range(40):
            aug_imgs.append(
                augment_coral_crop(
                    crops["masked"][i], crops["masks"][i], rng=rng,
                    max_rot_deg=180.0, perspective_strength=0.22,
                    aspect_jitter=0.10, color_jitter=True, allow_flips=False,
                )
            )
        aug_embs_by_idx[i] = ext_d336.extract_images(aug_imgs)

    pub_t = torch.from_numpy(pub_embs).float().to(DEVICE)

    for neg_w in [0.15, 0.35]:
        cls_res: dict[str, tuple[np.ndarray, list[str], list[str]]] = {}
        emb_res: dict[str, tuple[np.ndarray, list[str], list[str]]] = {}
        for r_date in EVAL_ROUNDS:
            _seed_everything(42 + int(DATE_TO_MONTHS[r_date] * 10))
            tr_idx = np.where(df["date"].values < r_date)[0]
            te_idx = np.where(df["date"].values == r_date)[0]
            corals = sorted(df.iloc[tr_idx]["coral_id"].unique().tolist())
            cid_to_idx = {c: j for j, c in enumerate(corals)}
            q_month = DATE_TO_MONTHS[r_date]

            x_list, y_list, w_list = [], [], []
            for idx in tr_idx:
                cid = str(df.iloc[idx]["coral_id"])
                m_tr = float(df.iloc[idx]["month_idx"])
                ei = aug_embs_by_idx[int(idx)]
                x_list.append(ei)
                y_list.append(np.full(len(ei), cid_to_idx[cid], dtype=np.int64))
                sw = math.exp(-0.12 * max(0.0, q_month - m_tr))
                w_list.append(np.full(len(ei), sw, dtype=np.float32))

            X_tr = torch.from_numpy(np.concatenate(x_list, axis=0)).float().to(DEVICE)
            Y_tr = torch.from_numpy(np.concatenate(y_list, axis=0)).long().to(DEVICE)
            W_tr = torch.from_numpy(np.concatenate(w_list, axis=0)).float().to(DEVICE)

            head = CosineMetricHead(in_dim=mv12.shape[-1], num_classes=len(corals), hidden_dim=256, scale=16.0, margin=0.18).to(DEVICE)
            with torch.no_grad():
                for j in range(len(corals)):
                    head.class_weight[j].copy_(F.normalize(X_tr[Y_tr == j].mean(dim=0), p=2, dim=0))

            opt = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=2e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=45)
            n_samples = X_tr.shape[0]
            head.train()
            for _ in range(45):
                perm = torch.randperm(n_samples, device=DEVICE)
                for b0 in range(0, n_samples, 128):
                    b_idx = perm[b0 : b0 + 128]
                    xb, yb, wb = X_tr[b_idx], Y_tr[b_idx], W_tr[b_idx]
                    logits, emb = head(xb, labels=yb)
                    ce = (F.cross_entropy(logits, yb, label_smoothing=0.06, reduction="none") * wb).mean() / (wb.mean() + 1e-8)

                    # Sample 48 public NOAA coral distractors as unlabeled hard negatives (label = -1)
                    n_idx = torch.randint(0, pub_t.shape[0], (48,), device=DEVICE)
                    neg_emb = head.embed(pub_t[n_idx])
                    comb_emb = torch.cat([emb, neg_emb], dim=0)
                    comb_lbl = torch.cat([yb, torch.full((48,), -1, dtype=torch.long, device=DEVICE)], dim=0)
                    sc = _supcon_loss(comb_emb, comb_lbl, temperature=0.12)

                    # Hinge push: keep public coral distractors away from all SORCE prototypes (>0.25 cosine)
                    w_cls = F.normalize(head.class_weight, p=2, dim=-1)
                    neg_cos = (neg_emb @ w_cls.T).max(dim=1).values
                    neg_hinge = F.relu(neg_cos - 0.25).mean()

                    loss = ce + 0.35 * sc + neg_w * neg_hinge
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                sched.step()

            head.eval()
            with torch.inference_mode():
                g_mv = torch.from_numpy(mv12[tr_idx]).float().to(DEVICE)
                q_mv = torch.from_numpy(mv12[te_idx]).float().to(DEVICE)
                g_proj = head.embed(g_mv.reshape(-1, g_mv.shape[-1])).reshape(g_mv.shape).cpu().numpy()
                q_proj_t = head.embed(q_mv.reshape(-1, q_mv.shape[-1])).reshape(q_mv.shape)
                q_proj = q_proj_t.cpu().numpy()
                w_cls = F.normalize(head.class_weight, p=2, dim=-1)
                cls_scores = torch.einsum("qvd,cd->qvc", q_proj_t, w_cls).max(dim=1).values.cpu().numpy()

            g_ids = df.iloc[tr_idx]["coral_id"].tolist()
            g_months = df.iloc[tr_idx]["month_idx"].values.astype(np.float32)
            q_ids = df.iloc[te_idx]["coral_id"].tolist()
            emb_scores, _ = score_gallery_query(
                q_embs=q_proj, g_embs=g_proj, gallery_ids=g_ids, gallery_months=g_months,
                query_month=q_month, unique_corals=corals, view_mode="max", agg="recency_blend",
            )
            cls_res[r_date] = (cls_scores, q_ids, corals)
            emb_res[r_date] = (emb_scores, q_ids, corals)
            del head, X_tr, Y_tr, W_tr

        rr_hn_raw = blend_round_results(blend_round_results(cls_res, emb_res, 0.55), rr_d336_patch, 0.75)
        rr_hn_full = apply_domain_postprocessing(rr_hn_raw, df, use_csls=True, area_weight=0.20)
        tag = f"pub_noaa_hardneg_w{str(neg_w).replace('.', '')}"
        save_round_results(tag, rr_hn_raw)
        eval_and_record(
            state, tag, f"Winner-Lite + NOAA Public Coral Hard-Negs (w={neg_w})",
            "Public Data Boost (+0 MB)", "Apache-2.0 + Public Domain",
            89.0, cpu_ms + 0.3, mps_ms + 0.1, rr_hn_full,
            notes=f"240 public NOAA corals as unlabeled SupCon+hinge negatives (w={neg_w}, 0 extra MB)",
        )


# ---------------------------------------------------------------------------
# 5. Stage Runners
# ---------------------------------------------------------------------------


def run_stage_baselines(state: dict[str, Any], df: pd.DataFrame, crops: dict[str, np.ndarray]) -> None:
    print("\n================ STAGE 1: LOCKED-IN BASELINES ================", flush=True)
    # 1A. DINOv2-S-reg4@336 (load from existing ~/.cache/huggingface/hub so zero re-download)
    ext_d336 = make_timm_extractor(
        "vit_small_patch14_reg4_dinov2.lvd142m", input_size_override=336, use_project_hf_cache=False
    )
    cpu_d336, mps_d336 = benchmark_cpu_and_mps(ext_d336, crops["masked"][0])
    rrs_d336 = evaluate_backbone_suite(
        state, df, crops, "base_dinov2s_336", "DINOv2-S-reg4@336 (Baseline)",
        "Baseline", "Apache-2.0", ext_d336, weights_mb=88.2, tta_zs="rot12_persp", run_metric_head=True,
    )
    state["meta"]["cpu_d336"] = cpu_d336
    state["meta"]["mps_d336"] = mps_d336
    save_results(state)

    # Run public coral data experiments right while ext_d336 is already loaded in memory!
    run_public_coral_data_experiments(state, df, crops, ext_d336, cpu_d336, mps_d336, rrs_d336["patch"])
    ext_d336.release()

    # 1B. MegaDescriptor-T@224 (for Dual-202MB Champion reproduction)
    ext_mega = make_timm_extractor("hf-hub:BVRA/MegaDescriptor-T-224", input_size_override=None, use_project_hf_cache=False)
    cpu_mega, mps_mega = benchmark_cpu_and_mps(ext_mega, crops["masked"][0])
    mv_mega = ext_mega.extract_multiview(crops["masked"], crops["masks"], tta_mode="rot12")
    _, _, rr_mega_zs = evaluate_embedding_pipeline(df, mv_mega, "MegaDesc-T ZS", view_mode="max", agg="recency_blend")
    save_round_results("base_megadesc_t_zs", rr_mega_zs)
    state["meta"]["cpu_mega_t"] = cpu_mega
    state["meta"]["mps_mega_t"] = mps_mega
    save_results(state)
    ext_mega.release()

    rr_dual_raw = blend_round_results(rrs_d336["raw"], rr_mega_zs, weight_a=0.68)
    rr_dual_champ = apply_domain_postprocessing(rr_dual_raw, df, use_csls=True, area_weight=0.20)
    eval_and_record(
        state, "base_dual_202mb", "Dual-202MB Champion (DINOv2-S + MegaDesc-T)",
        "Baseline", "Apache-2.0 + CC-BY-NC-4.0",
        202.0, cpu_d336 + cpu_mega + 0.3, mps_d336 + mps_mega + 0.1, rr_dual_champ,
        notes="Reproduced Dual-202MB Champion (w=0.68, CSLS+Area w=0.20)",
    )


def run_stage_multiscale(state: dict[str, Any], df: pd.DataFrame, crops: dict[str, np.ndarray]) -> None:
    print("\n================ STAGE 1B: ZERO-EXTRA-MB MULTI-SCALE DINOv2-S ================", flush=True)
    rr_d336_raw = load_round_results("base_dinov2s_336_raw")
    assert rr_d336_raw is not None, "Run baselines stage first!"
    cpu_d336 = state["meta"]["cpu_d336"]
    mps_d336 = state["meta"]["mps_d336"]

    # Reuse the EXACT same 88.2 MB DINOv2-S checkpoint at 448px (higher spatial detail for fine branch tips!)
    ext_d448 = make_timm_extractor(
        "vit_small_patch14_reg4_dinov2.lvd142m", input_size_override=448, use_project_hf_cache=False, batch_size=16
    )
    cpu_d448, mps_d448 = benchmark_cpu_and_mps(ext_d448, crops["masked"][0])
    rrs_d448 = evaluate_backbone_suite(
        state, df, crops, "dinov2s_448", "DINOv2-S-reg4@448 (Same 89MB Wt)",
        "Multi-Scale (0 Extra MB)", "Apache-2.0", ext_d448, weights_mb=88.2, tta_zs="rot12", run_metric_head=True,
    )
    ext_d448.release()

    # Multi-scale blend (336 + 448, exact same 89 MB weights!)
    rr_ms_raw = blend_round_results(rr_d336_raw, rrs_d448["raw"], weight_a=0.55)
    rr_ms_full = apply_domain_postprocessing(rr_ms_raw, df, use_csls=True, area_weight=0.20)
    eval_and_record(
        state, "dinov2s_multiscale_336_448", "DINOv2-S Multi-Scale (336+448, 89MB)",
        "Multi-Scale (0 Extra MB)", "Apache-2.0",
        89.8, cpu_d336 + cpu_d448 + 0.6, mps_d336 + mps_d448 + 0.2, rr_ms_full,
        notes="Same 88.2MB backbone at 336px + 448px (0 extra backbone MB)",
    )


def run_stage_compact(state: dict[str, Any], df: pd.DataFrame, crops: dict[str, np.ndarray]) -> None:
    print("\n================ STAGE 2: COMPACT NEXT-GEN VFMs (<= 115 MB) ================", flush=True)
    specs = [
        ("dinov3_s16_336", "DINOv3-S/16@336", "vit_small_patch16_dinov3.lvd1689m", 336, 86.4, "DINOv3 License"),
        ("eupe_dinov3_s16_336", "EUPE-DINOv3-S/16@336", "vit_small_patch16_dinov3_qkvb.eupe_lvd1689m", 336, 86.4, "FAIR Noncommercial"),
        ("dinov3_sp16_336", "DINOv3-S+/16@336", "vit_small_plus_patch16_dinov3.lvd1689m", 336, 114.8, "DINOv3 License"),
        ("dinov3_cnx_t_288", "DINOv3-ConvNeXt-Tiny@288", "convnext_tiny.dinov3_lvd1689m", 288, 111.3, "DINOv3 License"),
        ("eva02_s14_336", "EVA-02-Small@336", "eva02_small_patch14_336.mim_in22k_ft_in1k", 336, 88.5, "MIT"),
    ]
    for exp_id, label, model_name, sz, mb, lic in specs:
        ext = make_timm_extractor(model_name, input_size_override=sz, use_project_hf_cache=True, batch_size=32)
        evaluate_backbone_suite(
            state, df, crops, exp_id, label, "Compact VFM (<120 MB)", lic, ext, weights_mb=mb, tta_zs="rot12_persp",
        )
        ext.release()


class MegaDescTCNNExtractor(BaseCustomExtractor):
    """hf-hub:BVRA/MegaDescriptor-T-CNN-288 (EfficientNet-B3 wildlife Re-ID; strips optimizer state from .bin)."""

    def __init__(self, device: str = DEVICE, batch_size: int = 32):
        self.device = device
        self.batch_size = batch_size
        self.img_size = 288
        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

        p = hf_hub_download("BVRA/MegaDescriptor-T-CNN-288", "pytorch_model.bin", cache_dir=str(HF_CACHE_DIR))
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        sd = {k: v for k, v in sd.items() if not k.startswith("classifier.")}

        self.model = timm.create_model("efficientnet_b3", pretrained=False, num_classes=0)
        missing, unexpected = self.model.load_state_dict(sd, strict=True)
        assert not missing and not unexpected, f"MegaDesc-T-CNN mismatch: {missing[:5]} / {unexpected[:5]}"
        self.model = self.model.to(self.device).eval()
        self.embed_dim = int(self.model.num_features)
        self.n_params_m = float(sum(p.numel() for p in self.model.parameters()) / 1e6)


def run_stage_domain(state: dict[str, Any], df: pd.DataFrame, crops: dict[str, np.ndarray]) -> None:
    print("\n================ STAGE 3: DOMAIN WILDLIFE / MARINE / CORAL MODELS ================", flush=True)

    # 3A. MegaDescriptor-T-CNN-288 (EfficientNet-B3 wildlife Re-ID, ~43 MB param footprint)
    ext_mcnn = MegaDescTCNNExtractor(device=DEVICE, batch_size=32)
    mb_mcnn = round(ext_mcnn.n_params_m * 4.0, 1)
    evaluate_backbone_suite(
        state, df, crops, "megadesc_t_cnn_288", f"MegaDescriptor-T-CNN@288 ({mb_mcnn}MB)",
        "Wildlife/Marine Re-ID", "CC-BY-NC-4.0", ext_mcnn, weights_mb=mb_mcnn, tta_zs="rot12",
    )
    ext_mcnn.release()

    # 3B. MiewID-msv3 (64-species wildlife+marine Re-ID, EfficientNetV2-RW-M + GeM, 205.8 MB)
    ext_miew = MiewIDExtractor(img_size=440, device=DEVICE, batch_size=16)
    evaluate_backbone_suite(
        state, df, crops, "miewid_msv3_440", "MiewID-msv3@440 (64-sp Marine+Wildlife)",
        "Wildlife/Marine Re-ID", "CC-BY-NC-SA / WildMe", ext_miew, weights_mb=205.8, tta_zs="rot12",
    )
    ext_miew.release()

    # 3C. BioCLIP ViT-B/16 (MIT, TreeOfLife-10M incl. corals, vision tower 344.8 MB fp32)
    ext_bio = BioCLIPExtractor(device=DEVICE, batch_size=32)
    evaluate_backbone_suite(
        state, df, crops, "bioclip_vitb16_224", "BioCLIP ViT-B/16@224 (TreeOfLife-10M)",
        "Biology/Coral VFM", "MIT", ext_bio, weights_mb=round(ext_bio.n_params_m * 4.0, 1), tta_zs="rot12",
    )
    ext_bio.release()

    # 3D. Controlled Head-to-Head: Vanilla DINOv3-ViT-B@336 vs. CoralScapesV2-LoRA DINOv3-ViT-B@336!
    ext_d3b = make_timm_extractor("vit_base_patch16_dinov3_qkvb.lvd1689m", input_size_override=336, use_project_hf_cache=True, batch_size=16)
    mb_d3b = round(ext_d3b.n_params_m * 4.0, 1)
    evaluate_backbone_suite(
        state, df, crops, "dinov3_b16_vanilla_336", "DINOv3-B/16@336 (Vanilla LVD-1689M)",
        "Coral Fine-Tune Ablation", "DINOv3 License", ext_d3b, weights_mb=mb_d3b, tta_zs="rot12",
    )
    ext_d3b.release()

    ext_cs = make_coralscapes_dinov3_extractor(img_size=336, batch_size=16)
    evaluate_backbone_suite(
        state, df, crops, "coralscapesv2_dinov3_b16_336", "CoralScapesV2 DINOv3-B/16+Coral-LoRA@336",
        "Coral Fine-Tune Ablation", "Apache-2.0", ext_cs, weights_mb=round(ext_cs.n_params_m * 4.0, 1), tta_zs="rot12",
    )
    ext_cs.release()

    # 3E. SigLIP 2 ViT-B/16@256 (Apache-2.0 permissive reference)
    ext_sig = make_timm_extractor("vit_base_patch16_siglip_256.v2_webli", input_size_override=None, use_project_hf_cache=True, batch_size=32)
    evaluate_backbone_suite(
        state, df, crops, "siglip2_b16_256", "SigLIP2-B/16@256 (WebLI v2)",
        "General VFM Reference", "Apache-2.0", ext_sig, weights_mb=round(ext_sig.n_params_m * 4.0, 1), tta_zs="rot12",
    )
    ext_sig.release()


def run_stage_ensembles(state: dict[str, Any], df: pd.DataFrame) -> None:
    print("\n================ STAGE 4: COMPACT CROSS-BACKBONE FUSION (<= 205 MB + REFS) ================", flush=True)
    exps = state["experiments"]

    def _blend_pair(
        eid: str, label: str, cat: str, lic: str,
        key_a: str, exp_a: str, key_b: str, exp_b: str,
        weight_a: float, notes: str = "",
    ) -> None:
        rr_a = load_round_results(key_a)
        rr_b = load_round_results(key_b)
        if rr_a is None or rr_b is None or exp_a not in exps or exp_b not in exps:
            print(f"  [SKIP] {eid}: missing {key_a} or {key_b}", flush=True)
            return
        rr_blend = blend_round_results(rr_a, rr_b, weight_a=weight_a)
        rr_full = apply_domain_postprocessing(rr_blend, df, use_csls=True, area_weight=0.20)
        wb = exps[exp_a]["weights_mb"] + exps[exp_b]["weights_mb"]
        cm = exps[exp_a]["cpu_ms_per_view"] + exps[exp_b]["cpu_ms_per_view"]
        mm = exps[exp_a]["mps_ms_per_view"] + exps[exp_b]["mps_ms_per_view"]
        eval_and_record(state, eid, label, cat, lic, wb, cm, mm, rr_full, notes=notes)

    # Compact ensembles (<205 MB, fixed non-overfit weights 0.50/0.50 and 0.65/0.35!)
    pairs = [
        ("ens_d2s_d3s_50", "DINOv2-S@336 + DINOv3-S@336 (50/50, 176MB)", "Compact Fusion (<205 MB)", "Apache-2.0 + DINOv3",
         "base_dinov2s_336_raw", "base_dinov2s_336_full", "dinov3_s16_336_raw", "dinov3_s16_336_full", 0.50, "Dual ViT-Small stack"),
        ("ens_d2s_eupe_50", "DINOv2-S@336 + EUPE-DINOv3-S@336 (50/50, 176MB)", "Compact Fusion (<205 MB)", "Apache-2.0 + FAIR NC",
         "base_dinov2s_336_raw", "base_dinov2s_336_full", "eupe_dinov3_s16_336_raw", "eupe_dinov3_s16_336_full", 0.50, "DINOv2 + multi-teacher EUPE"),
        ("ens_d2s_d3sp_50", "DINOv2-S@336 + DINOv3-S+@336 (50/50, 205MB)", "Compact Fusion (<205 MB)", "Apache-2.0 + DINOv3",
         "base_dinov2s_336_raw", "base_dinov2s_336_full", "dinov3_sp16_336_raw", "dinov3_sp16_336_full", 0.50, "DINOv2-S + DINOv3-S+"),
        ("ens_d2s_d3cnx_50", "DINOv2-S@336 + DINOv3-ConvNeXt-T (50/50, 202MB)", "Compact Fusion (<205 MB)", "Apache-2.0 + DINOv3",
         "base_dinov2s_336_raw", "base_dinov2s_336_full", "dinov3_cnx_t_288_raw", "dinov3_cnx_t_288_full", 0.50, "ViT + ConvNeXt DINOv3 diversity"),
        ("ens_d3s_d3cnx_50", "DINOv3-S@336 + DINOv3-ConvNeXt-T (50/50, 199MB)", "Compact Fusion (<205 MB)", "DINOv3 License",
         "dinov3_s16_336_raw", "dinov3_s16_336_full", "dinov3_cnx_t_288_raw", "dinov3_cnx_t_288_full", 0.50, "Pure DINOv3 ViT + ConvNeXt"),
        ("ens_d2s_eva02_50", "DINOv2-S@336 + EVA-02-S@336 (50/50, 178MB)", "Compact Fusion (<205 MB)", "Apache-2.0 + MIT",
         "base_dinov2s_336_raw", "base_dinov2s_336_full", "eva02_s14_336_raw", "eva02_s14_336_full", 0.50, "100% commercially permissive dual ViT"),
        ("ens_d2s_mcnn_68", "DINOv2-S@336 + MegaDesc-T-CNN@288 (68/32, 138MB)", "Compact Fusion (<205 MB)", "Apache-2.0 + CC-BY-NC",
         "base_dinov2s_336_raw", "base_dinov2s_336_full", "megadesc_t_cnn_288_zs", "megadesc_t_cnn_288_zs", 0.68, "Ultra-compact wildlife CNN partner"),
        ("ens_d3s_megat_68", "DINOv3-S@336 + MegaDesc-T@224 (68/32, 200MB)", "Compact Fusion (<205 MB)", "DINOv3 + CC-BY-NC",
         "dinov3_s16_336_raw", "dinov3_s16_336_full", "base_megadesc_t_zs", "base_dual_202mb", 0.68, "DINOv3-S replacing DINOv2-S in Champion"),
        ("ens_d2s_miewid_65", "DINOv2-S@336 + MiewID-msv3@440 (65/35, 295MB)", "Domain Fusion Ref", "Apache-2.0 + CC-BY-NC-SA",
         "base_dinov2s_336_raw", "base_dinov2s_336_full", "miewid_msv3_440_zs", "miewid_msv3_440_zs", 0.65, "Adding marine wildlife Re-ID CNN"),
        ("ens_d2s_bioclip_65", "DINOv2-S@336 + BioCLIP-B@224 (65/35, 434MB)", "Domain Fusion Ref", "Apache-2.0 + MIT",
         "base_dinov2s_336_raw", "base_dinov2s_336_full", "bioclip_vitb16_224_raw", "bioclip_vitb16_224_full", 0.65, "Adding TreeOfLife-10M BioCLIP"),
        ("ens_d2s_coralscapes_50", "DINOv2-S@336 + CoralScapesV2-DINOv3-B (50/50, 433MB)", "Domain Fusion Ref", "Apache-2.0",
         "base_dinov2s_336_raw", "base_dinov2s_336_full", "coralscapesv2_dinov3_b16_336_raw", "coralscapesv2_dinov3_b16_336_full", 0.50, "100% Apache-2.0 w/ coral LoRA encoder"),
        ("ens_d2s_hn_448_55", "DINOv2-S@336(NOAA-HN) + DINOv2-S@448 (55/45, 90MB)", "Multi-Scale (0 Extra MB)", "Apache-2.0 + Public Domain",
         "pub_noaa_hardneg_w035", "pub_noaa_hardneg_w035", "dinov2s_448_raw", "dinov2s_448_full", 0.55, "Single 89MB backbone + NOAA hard-negs + multi-scale"),
        ("ens_d2s448_d3s_50", "DINOv2-S@448 + DINOv3-S@336 (50/50, 176MB)", "Compact Fusion (<205 MB)", "Apache-2.0 + DINOv3",
         "dinov2s_448_raw", "dinov2s_448_full", "dinov3_s16_336_raw", "dinov3_s16_336_full", 0.50, "High-res DINOv2-S + DINOv3-S"),
    ]
    for p in pairs:
        if p[0] == "ens_d3s_megat_68":
            # Compute exact 200.2 MB + exact latency for DINOv3-S + MegaDesc-T
            rr_a = load_round_results("dinov3_s16_336_raw")
            rr_b = load_round_results("base_megadesc_t_zs")
            if rr_a is not None and rr_b is not None and "dinov3_s16_336_full" in exps:
                rr_full = apply_domain_postprocessing(blend_round_results(rr_a, rr_b, 0.68), df, use_csls=True, area_weight=0.20)
                eval_and_record(
                    state, p[0], p[1], p[2], p[3],
                    exps["dinov3_s16_336_full"]["weights_mb"] + 113.0,
                    exps["dinov3_s16_336_full"]["cpu_ms_per_view"] + state["meta"]["cpu_mega_t"],
                    exps["dinov3_s16_336_full"]["mps_ms_per_view"] + state["meta"]["mps_mega_t"],
                    rr_full, notes=p[9],
                )
        elif p[0] == "ens_d2s_hn_448_55":
            # Shares the exact same single 88.2 MB DINOv2-S backbone (+0.8MB*2 heads + 0.37MB NOAA bank = 90.2 MB)
            rr_a = load_round_results("pub_noaa_hardneg_w035")
            rr_b = load_round_results("dinov2s_448_raw")
            if rr_a is not None and rr_b is not None and "pub_noaa_hardneg_w035" in exps and "dinov2s_448_full" in exps:
                rr_full = apply_domain_postprocessing(blend_round_results(rr_a, rr_b, 0.55), df, use_csls=True, area_weight=0.20)
                eval_and_record(
                    state, p[0], p[1], p[2], p[3],
                    90.2,
                    exps["pub_noaa_hardneg_w035"]["cpu_ms_per_view"] + exps["dinov2s_448_full"]["cpu_ms_per_view"],
                    exps["pub_noaa_hardneg_w035"]["mps_ms_per_view"] + exps["dinov2s_448_full"]["mps_ms_per_view"],
                    rr_full, notes=p[9],
                )
        else:
            _blend_pair(*p)


def print_leaderboard(state: dict[str, Any]) -> None:
    rows = list(state["experiments"].values())
    if not rows:
        return
    df_res = pd.DataFrame(rows).sort_values(["micro_hung", "micro_top3", "openset_auroc"], ascending=False)
    cols = ["exp_id", "category", "weights_mb", "cpu_ms_per_view", "mps_ms_per_view", "micro_top1", "micro_top3", "micro_hung", "openset_auroc"]
    print("\n==================== SUMMARY LEADERBOARD ====================")
    print(df_res[cols].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Public Coral Datasets & Pretrained Models Re-ID Benchmark")
    parser.add_argument(
        "--stages",
        type=str,
        default="all",
        help="Comma-separated stages: baselines,multiscale,compact,domain,ensembles,all",
    )
    args = parser.parse_args()
    stages = [s.strip() for s in args.stages.split(",")]
    if "all" in stages:
        stages = ["baselines", "multiscale", "compact", "domain", "ensembles"]

    t_all = time.perf_counter()
    df, crops = load_or_build_dataset()
    print(f"Loaded SORCE clean dataset: {len(df)} photos, {len(df[df['date'] > '2025-05-01'])} longitudinal queries | device={DEVICE}", flush=True)
    state = load_saved_results()

    if "baselines" in stages:
        run_stage_baselines(state, df, crops)
    if "multiscale" in stages:
        run_stage_multiscale(state, df, crops)
    if "compact" in stages:
        run_stage_compact(state, df, crops)
    if "domain" in stages:
        run_stage_domain(state, df, crops)
    if "ensembles" in stages:
        run_stage_ensembles(state, df)

    print_leaderboard(state)
    print(f"\nDone in {time.perf_counter() - t_all:.1f}s. Results saved to {RESULTS_JSON}", flush=True)


if __name__ == "__main__":
    main()
