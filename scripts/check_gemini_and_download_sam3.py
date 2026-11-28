"""Verify Gemini API key & available models, verify Apple MPS, and download SAM 3 weights."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(".env")
load_dotenv(".env.example")  # fallback only if user put key there by mistake

import torch
print(f"PyTorch: {torch.__version__} | MPS available: {torch.backends.mps.is_available()}")

# 1. Check Gemini API
api_key = (
    os.environ.get("GEMINI_API_KEY")
    or os.environ.get("GOOGLE_API_KEY")
    or os.environ.get("GEMINI_KEY")
)
if api_key:
    from google import genai

    client = genai.Client(api_key=api_key)
    models = list(client.models.list())
    names = [m.name for m in models if "gemini" in (m.name or "").lower()]
    print(f"Gemini API connected! Found {len(names)} Gemini models. Highlighting latest:")
    for n in sorted(names):
        if any(k in n.lower() for k in ("2.5", "3", "4", "neon", "flash", "pro")):
            print("  -", n)
else:
    print("WARNING: No Gemini API key found in .env (checked GEMINI_API_KEY / GOOGLE_API_KEY / GEMINI_KEY)")

# 2. Check HuggingFace auth & download facebook/sam3 checkpoint
from huggingface_hub import HfApi, hf_hub_download

api = HfApi()
who = api.whoami()
print(f"HuggingFace logged in as: {who.get('name') or who.get('fullname')}")

files = api.list_repo_files("facebook/sam3")
print("Files in facebook/sam3:", files)
pt_candidates = [f for f in files if f.endswith(".pt")]
print("PT candidates:", pt_candidates)

models_dir = Path("models")
models_dir.mkdir(exist_ok=True)
target = models_dir / "sam3.pt"
if not target.exists() and pt_candidates:
    chosen = "sam3.pt" if "sam3.pt" in pt_candidates else pt_candidates[0]
    print(f"Downloading facebook/sam3 -> {chosen} into models/ ...")
    downloaded = hf_hub_download(repo_id="facebook/sam3", filename=chosen, local_dir=str(models_dir))
    print("Downloaded:", downloaded)
elif target.exists():
    print("models/sam3.pt already exists:", target.stat().st_size, "bytes")
