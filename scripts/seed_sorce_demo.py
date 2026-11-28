#!/usr/bin/env python3
"""Seed SORCE Polyp Vision local SQLite + Parquet + Re-ID runtime with 100% real SORCE data.

Seeds `1. May 2025`, `2. July 2025`, `3. September 2025`, and `4. November 2025`
into `"SORCE Nursery — Rope A"` while intentionally leaving `5. March 2026` unimported
for live drag-and-drop and offline Individual Coral Re-ID matching demos.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from polyp_vision.api.config import Settings, set_settings  # noqa: E402
from polyp_vision.api.models import get_model_registry  # noqa: E402
from polyp_vision.api.routes.demo import reset_demo_runtime, seed_sorce_nursery  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Seed real SORCE Lombok nursery data (May–Nov 2025) into local runtime DB."
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use fast OpenCV segmenter and skip DINOv2 Re-ID training (ideal for smoke tests).",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Wipe existing local runtime DB and cached masks/crops before seeding.",
    )
    parser.add_argument(
        "--reset-only",
        action="store_true",
        help="Only reset local runtime DB and cached artifacts without re-seeding.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Override POLYP_DATA_DIR runtime storage directory.",
    )
    parser.add_argument(
        "--sorce-data",
        type=Path,
        default=None,
        help="Override path to real SORCE `Data/` folder (defaults to <repo>/Data).",
    )
    args = parser.parse_args(argv)

    settings = Settings(data_dir=args.data_dir) if args.data_dir is not None else Settings()
    set_settings(settings)

    if args.reset_only:
        res = reset_demo_runtime(settings)
        print(json.dumps(res, indent=2))
        return 0

    registry = get_model_registry(settings)
    summary = seed_sorce_nursery(
        settings,
        registry,
        fast=args.fast,
        reset=args.reset,
        data_root=args.sorce_data,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
