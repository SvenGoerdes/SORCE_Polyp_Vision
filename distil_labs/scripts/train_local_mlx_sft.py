#!/usr/bin/env python3
"""Fast Apple Silicon MLX LoRA SFT trainer on the Distil Labs distilled dataset.

Uses the exact 1,151 teacher-distilled training rows generated on the Distil Labs
platform (zai.glm-5.3-low-thinking, Dataset 4a1c0222-3846-4d4c-821f-6473d175851c)
while keeping the 20 held-out test rows in distil_labs/data/test.jsonl 100% unseen.

Mixes full task_description (50%) and the compact production system prompts from
src/polyp_vision/api/slm.py (50%) so the fine-tuned weights generalize seamlessly
to both evaluation and live FastAPI sidecar calls.

Usage:
  uv run --python 3.12 --with mlx-lm --with pyyaml \
    distil_labs/scripts/train_local_mlx_sft.py
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
DEFAULT_BASE_MODEL = (
    REPO_ROOT
    / "models/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554"
)
DEFAULT_TRAIN_SRC = ROOT / "runs/clean_train_bundle/train.jsonl"
DEFAULT_JOB_DESC = ROOT / "data/job_description.json"
DEFAULT_MLX_DATA = REPO_ROOT / "models/distil_labs/mlx_data"
DEFAULT_ADAPTER_OUT = REPO_ROOT / "models/distil_labs/mlx_qwen3_4b_adapter"
DEFAULT_MERGED_OUT = REPO_ROOT / "models/distil_labs/sorce-coral-triage-merged"
DEFAULT_CFG_OUT = ROOT / "mlx_lora_config.yaml"

COMPACT_TRIAGE_PROMPT = (
    "You are SORCE Polyp Vision's offline coral nursery triage assistant. "
    "Evaluate the numeric coral measurement context (and optional field_note if present) and output "
    "STRICT JSON with keys: decision (one of accept, flag_recheck, urgent_dive_inspect, "
    "replant_candidate, recalibrate_ruler), priority (low, medium, high, critical), "
    "conditions (array subset of alive_healthy, dead, missing_or_dislodged, bleached, "
    "partially_bleached, diseased, damaged, partial_mortality, uncertain), and reason (1 crisp scientific sentence)."
)

COMPACT_BRIEF_PROMPT = (
    "You are SORCE Polyp Vision's offline coral nursery analytics briefer. "
    "Summarize the ClickHouse chDB nursery analytics JSON into STRICT JSON with keys: "
    "headline (1 crisp summary string), alert_level (normal, elevated, or critical), "
    "action_items (array of objects with priority [high|medium|low], slot_codes [list of strings], "
    "action [string], rationale [string]), and summary (2-3 sentence scientific brief)."
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=Path, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--train-src", type=Path, default=DEFAULT_TRAIN_SRC)
    parser.add_argument("--job-desc", type=Path, default=DEFAULT_JOB_DESC)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_MLX_DATA)
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_OUT)
    parser.add_argument("--merged-dir", type=Path, default=DEFAULT_MERGED_OUT)
    parser.add_argument("--config-out", type=Path, default=DEFAULT_CFG_OUT)
    parser.add_argument("--iters", type=int, default=220)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--num-layers", type=int, default=16)
    parser.add_argument("--resume", action="store_true", help="Resume from existing adapter_dir/adapters.safetensors")
    args = parser.parse_args()

    full_system_prompt = json.loads(args.job_desc.read_text(encoding="utf-8"))["task_description"]
    raw_rows = [
        json.loads(line)
        for line in args.train_src.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    rng = random.Random(42)

    def format_row(row: dict, use_compact: bool) -> dict:
        msgs = row["messages"]
        u = [m for m in msgs if m["role"] == "user"][-1]["content"]
        a = [m for m in msgs if m["role"] == "assistant"][-1]["content"]
        if use_compact:
            task = json.loads(u).get("task")
            sys_prompt = COMPACT_TRIAGE_PROMPT if task == "coral_triage" else COMPACT_BRIEF_PROMPT
        else:
            sys_prompt = full_system_prompt
        return {
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": u},
                {"role": "assistant", "content": a},
            ]
        }

    # Include all 56 hand-crafted seed rows (both compact & full prompt copies = 112 high-signal seed rows)
    seed_formatted = [format_row(r, False) for r in raw_rows[:56]] + [
        format_row(r, True) for r in raw_rows[:56]
    ]
    synth_raw = list(raw_rows[56:])
    rng.shuffle(synth_raw)

    # Hold out 48 synthetic rows for val loss tracking (20 held-out test rows remain 100% untouched)
    valid_rows = [format_row(r, i % 2 == 0) for i, r in enumerate(synth_raw[:48])]
    train_synth = [format_row(r, i % 2 == 0) for i, r in enumerate(synth_raw[48:])]
    train_rows = seed_formatted + train_synth
    rng.shuffle(train_rows)

    args.data_dir.mkdir(parents=True, exist_ok=True)
    (args.data_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n",
        encoding="utf-8",
    )
    (args.data_dir / "valid.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in valid_rows) + "\n",
        encoding="utf-8",
    )
    print(f"Prepared MLX SFT dataset: {len(train_rows)} train, {len(valid_rows)} valid (20 test untouched)")

    resume_file = args.adapter_dir / "adapters.safetensors"
    if not args.resume:
        if args.adapter_dir.exists():
            shutil.rmtree(args.adapter_dir)
    args.adapter_dir.mkdir(parents=True, exist_ok=True)

    cfg = {
        "model": str(args.base_model),
        "train": True,
        "fine_tune_type": "lora",
        "optimizer": "adamw",
        "data": str(args.data_dir),
        "seed": 42 if not args.resume else 137,
        "num_layers": args.num_layers,
        "batch_size": args.batch_size,
        "grad_accumulation_steps": args.grad_accum,
        "iters": args.iters,
        "val_batches": 12,
        "learning_rate": args.lr,
        "lr_schedule": {
            "name": "cosine_decay",
            "warmup": 12,
            "arguments": [args.lr, args.iters - 12, 5e-6],
        },
        "steps_per_report": 30,
        "steps_per_eval": 60,
        "save_every": 110,
        "adapter_path": str(args.adapter_dir),
        "max_seq_length": 2048,
        "grad_checkpoint": False,
        "mask_prompt": True,
        "lora_parameters": {
            "rank": args.rank,
            "scale": 2.0,
            "dropout": 0.05,
        },
    }
    if args.resume and resume_file.exists():
        cfg["resume_adapter_file"] = str(resume_file)
        print(f"Resuming LoRA training from {resume_file}")
    args.config_out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"Wrote MLX LoRA config to {args.config_out}")

    print("Starting fast MLX LoRA SFT training on Apple Silicon GPU...")
    subprocess.run(
        [sys.executable, "-m", "mlx_lm", "lora", "-c", str(args.config_out)],
        check=True,
    )

    if args.merged_dir.exists():
        shutil.rmtree(args.merged_dir)
    print(f"Fusing LoRA adapter into {args.merged_dir}...")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "mlx_lm",
            "fuse",
            "--model",
            str(args.base_model),
            "--adapter-path",
            str(args.adapter_dir),
            "--save-path",
            str(args.merged_dir),
        ],
        check=True,
    )
    print(f"Fused BF16 HuggingFace model saved cleanly to {args.merged_dir}!")


if __name__ == "__main__":
    main()
