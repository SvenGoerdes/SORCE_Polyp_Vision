"""Pre-download offline CV & Re-ID weights into ./models so the app runs 100% offline.

Default mode downloads only the 3 core app weights (~345 MB total):
  1. ISNet-general-use ONNX (~179 MB)  -> models/rembg/
  2. SAM 2.1 Tiny (~78 MB)             -> models/sam2.1_t.pt
  3. DINOv2-Small (~88 MB)             -> models/.cache/huggingface/

Pass ``--all`` to also cache optional benchmark-only models (BiRefNet, FastSAM-s, YOLOE-11s-seg).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"


def configure_model_caches(models_dir: Path) -> None:
    """Point rembg and Hugging Face caches inside ./models (matching dev_stack.py & Docker)."""
    models_dir.mkdir(parents=True, exist_ok=True)
    rembg_dir = models_dir / "rembg"
    hf_dir = models_dir / ".cache" / "huggingface"
    rembg_dir.mkdir(parents=True, exist_ok=True)
    hf_dir.mkdir(parents=True, exist_ok=True)

    os.environ["POLYP_MODELS_DIR"] = str(models_dir.resolve())
    os.environ["U2NET_HOME"] = str(rembg_dir.resolve())
    os.environ["HF_HOME"] = str(hf_dir.resolve())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Pre-download offline SORCE Polyp Vision model weights into ./models."
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Also download optional benchmark-only weights (BiRefNet, FastSAM-s, YOLOE-11s-seg).",
    )
    args = parser.parse_args(argv)

    configure_model_caches(MODELS_DIR)
    total_steps = 6 if args.all else 3

    print(f"[1/{total_steps}] Caching ISNet-general-use ONNX (~179 MB) -> {MODELS_DIR / 'rembg'} ...")
    from rembg import new_session

    _ = new_session("isnet-general-use", providers=["CPUExecutionProvider"])

    print(f"[2/{total_steps}] Caching SAM 2.1 Tiny (~78 MB) -> {MODELS_DIR / 'sam2.1_t.pt'} ...")
    from ultralytics import SAM

    _ = SAM(str(MODELS_DIR / "sam2.1_t.pt"))

    print(
        f"[3/{total_steps}] Caching DINOv2-Small Re-ID backbone (~88 MB) -> {MODELS_DIR / '.cache' / 'huggingface'} ..."
    )
    import timm

    _ = timm.create_model("vit_small_patch14_reg4_dinov2.lvd142m", pretrained=True, num_classes=0)

    if args.all:
        print(f"[4/{total_steps}] Caching BiRefNet-general-lite ONNX (~224 MB) ...")
        _ = new_session("birefnet-general-lite", providers=["CPUExecutionProvider"])

        print(f"[5/{total_steps}] Caching FastSAM-s (~24 MB) ...")
        from ultralytics import FastSAM

        _ = FastSAM(str(MODELS_DIR / "FastSAM-s.pt"))

        print(f"[6/{total_steps}] Caching YOLOE-11s-seg (~28 MB) + text encoder ...")
        from ultralytics import YOLOE

        ym = YOLOE(str(MODELS_DIR / "yoloe-11s-seg.pt"))
        _ = ym.get_text_pe(["coral", "coral fragment"])

    print("\nAll requested offline CV/Re-ID weights are cached under ./models!")
    print(
        "Optional offline SLM: install Ollama and run `ollama pull qwen3:4b` "
        "(or register our fine-tuned `sorce-coral-triage` GGUF via distil_labs/README.md). "
        "Without Ollama, the app automatically uses its built-in offline scientific triage engine."
    )


if __name__ == "__main__":
    main()
