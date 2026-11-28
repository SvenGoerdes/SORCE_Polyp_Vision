#!/usr/bin/env python3
"""Merge a downloaded Distil Labs LoRA adapter with Qwen/Qwen3-4B-Instruct-2507,
convert to quantized Q4_K_M GGUF, and register `sorce-coral-triage` in local Ollama.

Usage:
  HF_HOME=models/.cache/huggingface uv run --python 3.12 \
    --with torch --with transformers --with peft --with accelerate --with safetensors \
    --with sentencepiece --with protobuf --with gguf --with numpy --with pyyaml \
    distil_labs/scripts/merge_and_package_ollama.py \
      --adapter-dir models/distil_labs/qwen3_4b_slm/model-adapter \
      --merged-dir models/distil_labs/sorce-coral-triage-merged \
      --gguf-out models/distil_labs/sorce-coral-triage-Q4_K_M.gguf \
      --ollama-name sorce-coral-triage
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
DEFAULT_JOB_DESC = ROOT / "data" / "job_description.json"
DEFAULT_MODELFILE = ROOT / "Modelfile"
DEFAULT_CONVERTER = REPO_ROOT / "models" / ".cache" / "llama_cpp_convert" / "convert_hf_to_gguf.py"

QWEN3_TEMPLATE = """{{- if .Messages }}
{{- if or .System .Tools }}<|im_start|>system
{{- if .System }}
{{ .System }}
{{- end }}
<|im_end|>
{{ end }}
{{- range $i, $_ := .Messages }}
{{- $last := eq (len (slice $.Messages $i)) 1 }}
{{- if eq .Role "user" }}<|im_start|>user
{{ .Content }}<|im_end|>
{{ else if eq .Role "assistant" }}<|im_start|>assistant
{{ .Content }}{{ if not $last }}<|im_end|>
{{ end }}
{{- end }}
{{- if and $last (ne .Role "assistant") }}<|im_start|>assistant
{{ end }}
{{- end }}
{{- else }}
{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
{{ end }}{{ .Response }}{{ if .Response }}<|im_end|>{{ end }}"""


def write_modelfile(
    modelfile_path: Path,
    gguf_path: Path,
    system_prompt: str,
) -> None:
    escaped_system = system_prompt.replace('"""', '\\"\\"\\"')
    # Keep repo-relative path without resolving Orca shared-directory symlinks
    try:
        rel = os.path.relpath(os.path.abspath(gguf_path), os.path.abspath(modelfile_path.parent))
    except ValueError:
        rel = str(gguf_path)
    content = f'''FROM {rel}

TEMPLATE """{QWEN3_TEMPLATE}"""

SYSTEM """{escaped_system}"""

PARAMETER temperature 0.0
PARAMETER top_p 0.9
PARAMETER num_ctx 4096
PARAMETER num_predict 512
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
'''
    modelfile_path.write_text(content, encoding="utf-8")
    print(f"Wrote Ollama Modelfile to {modelfile_path} (FROM {rel})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Distil Labs LoRA adapter, quantize GGUF, register Ollama.")
    parser.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--merged-dir", type=Path, required=True)
    parser.add_argument("--gguf-out", type=Path, required=True)
    parser.add_argument("--quant-type", default="Q4_K_M", help="llama-quantize type (Q4_K_M, Q8_0, etc.)")
    parser.add_argument("--converter", type=Path, default=DEFAULT_CONVERTER)
    parser.add_argument("--job-desc", type=Path, default=DEFAULT_JOB_DESC)
    parser.add_argument("--modelfile", type=Path, default=DEFAULT_MODELFILE)
    parser.add_argument("--ollama-name", default="sorce-coral-triage")
    parser.add_argument("--skip-merge", action="store_true")
    parser.add_argument("--keep-f16", action="store_true")
    args = parser.parse_args()

    if not args.skip_merge:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"Loading base model {args.base_model} in bfloat16...")
        tokenizer = AutoTokenizer.from_pretrained(args.base_model)
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            torch_dtype=torch.bfloat16,
            device_map="cpu",
            low_cpu_mem_usage=True,
        )
        print(f"Loading Distil Labs LoRA adapter from {args.adapter_dir}...")
        model = PeftModel.from_pretrained(base, str(args.adapter_dir))
        print("Merging LoRA weights into base model...")
        merged = model.merge_and_unload()

        args.merged_dir.mkdir(parents=True, exist_ok=True)
        print(f"Saving merged safetensors model to {args.merged_dir}...")
        merged.save_pretrained(args.merged_dir, safe_serialization=True)
        tokenizer.save_pretrained(args.merged_dir)
        print("Merge complete!")

    args.gguf_out.parent.mkdir(parents=True, exist_ok=True)
    f16_gguf = args.gguf_out.with_name(args.gguf_out.stem + "-f16.gguf")

    if not args.converter.exists():
        raise FileNotFoundError(f"GGUF converter not found: {args.converter}")

    print(f"Converting merged HuggingFace weights -> F16 GGUF ({f16_gguf})...")
    subprocess.run(
        [
            sys.executable,
            str(args.converter),
            str(args.merged_dir),
            "--outfile",
            str(f16_gguf),
            "--outtype",
            "f16",
        ],
        check=True,
    )

    quantize_bin = shutil.which("llama-quantize")
    if not quantize_bin:
        raise FileNotFoundError("llama-quantize not found in PATH")

    print(f"Quantizing {f16_gguf} -> {args.gguf_out} ({args.quant_type})...")
    subprocess.run(
        [quantize_bin, str(f16_gguf), str(args.gguf_out), args.quant_type],
        check=True,
    )

    if not args.keep_f16 and f16_gguf.exists():
        f16_gguf.unlink()
        print(f"Removed intermediate F16 GGUF {f16_gguf}")

    size_mb = args.gguf_out.stat().st_size / (1024 * 1024)
    print(f"Final quantized GGUF ready: {args.gguf_out} ({size_mb:.1f} MB)")

    system_prompt = json.loads(args.job_desc.read_text(encoding="utf-8"))["task_description"]
    write_modelfile(args.modelfile, args.gguf_out, system_prompt)

    cmd = ["ollama", "create", args.ollama_name, "-f", str(args.modelfile)]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"Successfully registered Ollama model '{args.ollama_name}' from GGUF!")


if __name__ == "__main__":
    main()
