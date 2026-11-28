"""Pre-download lightweight local segmentation weights so all benchmarks run 100% offline."""

from __future__ import annotations

import os
from pathlib import Path

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)


def main() -> None:
    print("1/4 Downloading SAM 2.1 Tiny (sam2.1_t.pt)...")
    from ultralytics import SAM

    _ = SAM(str(MODELS_DIR / "sam2.1_t.pt"))

    print("2/5 Downloading YOLOE small segmentation (yoloe-11s-seg.pt) + text encoder...")
    from ultralytics import YOLOE

    ym = YOLOE(str(MODELS_DIR / "yoloe-11s-seg.pt"))
    _ = ym.get_text_pe(["coral", "coral fragment"])

    print("3/5 Downloading FastSAM-s (FastSAM-s.pt)...")
    from ultralytics import FastSAM

    _ = FastSAM(str(MODELS_DIR / "FastSAM-s.pt"))

    print("4/5 Downloading ONNX BiRefNet-general-lite via rembg...")
    os.environ.setdefault("U2NET_HOME", str((MODELS_DIR / "rembg").resolve()))
    from rembg import new_session

    _ = new_session("birefnet-general-lite", providers=["CPUExecutionProvider"])

    print("5/6 Downloading ONNX ISNet-general-use via rembg...")
    _ = new_session("isnet-general-use", providers=["CPUExecutionProvider"])

    print("6/6 Downloading DINOv2-Small Re-ID backbone (vit_small_patch14_reg4_dinov2.lvd142m, ~88 MB)...")
    import timm

    _ = timm.create_model("vit_small_patch14_reg4_dinov2.lvd142m", pretrained=True, num_classes=0)

    print("All lightweight local models cached successfully!")


if __name__ == "__main__":
    main()
