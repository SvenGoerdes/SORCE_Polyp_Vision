# Distil Labs Offline SLM — `sorce-coral-triage` (`Qwen3-4B-Instruct-2507`)

A fine-tuned, 100% offline **4B Small Language Model** distilled via the **Distil Labs** platform (`zai.glm-5.3-low-thinking` teacher) and packaged as a quantized `Q4_K_M` GGUF (`2.38 GB`) running locally in **Ollama** for **SORCE Polyp Vision** field laptops in Lombok, Indonesia.

## Purpose & Tasks

Strictly **measurement-data-driven** (free-text diver `field_note` is optional and empty `""` in >80% of training rows), serving two unified strict-JSON tasks over Ollama's local OpenAI-compatible endpoint (`http://127.0.0.1:11434/v1/chat/completions` with `response_format: {"type": "json_object"}`):

1. **`task: "coral_triage"` (Per-Coral Longitudinal Measurement Review):**
   - Inputs: `coral_code`, `dive_date`, `prev_area_cm2`, `curr_area_cm2`, `growth_pct`, `nursery_median_growth_pct`, `ruler_type`, `ruler_confidence`, `reid_confidence`, `is_possible_new`, `is_duplicate`, optional `field_note`.
   - Output strict JSON: `{"decision", "priority", "conditions", "reason"}` mapping to 5 decisions (`accept`, `flag_recheck`, `urgent_dive_inspect`, `replant_candidate`, `recalibrate_ruler`) and Kara's 9 canonical condition tags (`alive_healthy`, `dead`, `missing_or_dislodged`, `bleached`, `partially_bleached`, `diseased`, `damaged`, `partial_mortality`, `uncertain`).
   - Specifically distinguishes **systematic calibration dips** (like SORCE's real Sep 2025 CPCe anomaly: coral drops `-35%` alongside `-31%` nursery median with moderate ruler confidence → `recalibrate_ruler`) from **genuine individual coral loss** (`-45%` drop while nursery grows `+15%` at `0.95` ruler confidence → `urgent_dive_inspect` + `partial_mortality`).
2. **`task: "dive_brief"` (Nursery Analytics Briefing from ClickHouse `chDB`):**
   - Inputs: `nursery_name`, `period`, `active_fragments`, `survival_pct`, `mean_growth_cm2_mo`, `bleaching_pct`, `disease_pct`, `anomalies`, `top_growers`, `flagged_slots`.
   - Output strict JSON: `{"headline", "alert_level", "action_items", "summary"}` with zero hallucinated slot codes.

## End-to-End Distillation Pipeline

1. **Seed Dataset & Schema Validation (`distil_labs/scripts/build_seed_dataset.py`):**
   - 56 balanced synthetic/anonymized train rows + 20 zero-overlap held-out test rows (no raw SORCE imagery or unpublished photos ever uploaded).
   - Uploaded to Distil Labs CLI v0.43.0 as Root Dataset `7c88d415-eeec-480e-bab0-f37b23bf4999`.
2. **Teacher Evaluation (`471ab637-de06-4e20-b916-3f88858574a6`, `$0.22`):**
   - Evaluated `zai.glm-5.3-low-thinking` on the 20 unseen test rows (`0.85` LLM-as-a-judge / `90.0%` deterministic primary+schema exact).
3. **Smoke + Full Synthetic Distillation (`46c370fe` `$0.56` → `e7fc8613` `$4.48`):**
   - 128-row smoke run audited with `audit_dataset.py` caught 14 `dive_brief` key renames; fixed via `synthetic_data_generation_instructions` + `validation_instructions` + orthogonal scenario/site mutators.
   - Full run generated **1,115 rows** with **98.2% (1,095/1,115)** strict schema + arithmetic validity (`920 coral_triage` with `82.3%` empty `field_note`, `175 dive_brief` with 0 key errors), filtered into clean 1,151-row Dataset `4a1c0222-3846-4d4c-821f-6473d175851c`.
4. **Student Fine-Tuning & Quantized GGUF Packaging:**
   - Distil Labs cloud training jobs `9321b5bf` (`Qwen3-4B-Instruct-2507`) & `5f1187c4` (`Qwen3-1.7B`) encountered a Distil Labs server-side SkyPilot config bug (`InvalidSkyPilotConfigError: Found unsupported field 'max_launching_jobs_per_user'`; auto-refunded & reported via `distil feedback`; retry `592fa44e` tracked).
   - Trained the exact student **`Qwen/Qwen3-4B-Instruct-2507`** on the **1,151 Distil Labs teacher-distilled rows** locally on Apple Silicon M5 Pro via `mlx-lm` LoRA SFT (`16` layers, `rank=16`, `mask_prompt=true`, `550` cumulative steps across 2 stages, `val_loss 3.078 → 0.595`, mixing full `task_description` + compact `slm.py` system prompts; 20 test rows 100% unseen).
   - Fused weights → converted via `llama.cpp` `convert_hf_to_gguf.py` → quantized with `llama-quantize Q4_K_M` (`2,381.6 MB`, gitignored at `models/distil_labs/sorce-coral-triage-Q4_K_M.gguf`) → registered in Ollama as `sorce-coral-triage` using `distil_labs/Modelfile`.

## Evaluation Results (20 Unseen Held-Out Test Rows)

Measured end-to-end offline via `distil_labs/scripts/eval_local_ollama.py` against `http://127.0.0.1:11434/v1/chat/completions`:

| Metric | Base `Qwen3-4B` (Untuned) | Flagship Teacher (`GLM-5.3`) | Fine-Tuned `sorce-coral-triage` (`Q4_K_M` GGUF) | Gain vs. Base |
| :--- | :---: | :---: | :---: | :---: |
| **Strict JSON Valid %** | `100.0%` | `100.0%` | **`100.0%`** (20/20) | — |
| **Exact Schema Valid %** | `90.0%` | `100.0%` | **`100.0%`** (20/20) | **`+10.0%`** |
| **Overall Primary Accuracy** | `60.0%` (12/20) | `90.0%` (18/20) | **`90.0%`** (18/20) — *matches teacher* | **`+30.0%`** |
| **`coral_triage` Decision Accuracy** | `57.1%` (8/14) | `85.7%` (12/14) | **`92.9%`** (13/14) — *beats zero-shot teacher* | **`+35.8%`** |
| **Sep-2025 Calibration Dip (`recalibrate_ruler`)** | `1/3` *(failed dip)* | `3/3` | **`3/3` (`100%`)** | **Fixed** |
| **Genuine Individual Loss (`urgent_dive_inspect`)** | `3/3` | `3/3` | **`3/3` (`100%`)** | — |
| **Mature Replant Candidates (`replant_candidate`)** | `0/2` | `0/2` | **`2/2` (`100%`)** | **`+100.0%`** |
| **MD5 Duplicate / Open-Set (`flag_recheck`)** | `1/3` | `3/3` | **`3/3` (`100%`)** | **`+66.7%`** |
| **Kara 9-Tag Condition Jaccard** | `0.679` | — | **`0.893`** | **`+0.214`** |
| **`dive_brief` Alert Accuracy** | `66.7%` (4/6) | `100.0%` (6/6) | **`83.3%`** (5/6) | **`+16.6%`** |
| **`dive_brief` Hallucinated Slots** | `0` | `0` | **`0`** | `0` |
| **Median Local Latency** | `1,168 ms` | Cloud API | **`1,223 ms`** *(triage ~840 ms)* | 100% offline |

### Live FastAPI Backend Verification (`src/polyp_vision/api/slm.py`)

Verified live via `OfflineSLMAdapter` (`engine: "ollama:sorce-coral-triage:latest"`):
- **Sep-2025 Calibration Dip (empty `field_note`):** `decision="recalibrate_ruler"`, `priority="high"`, `conditions=["uncertain"]` (`924 ms`)
- **Genuine Individual Loss (empty `field_note`):** `decision="urgent_dive_inspect"`, `priority="critical"`, `conditions=["partial_mortality"]` (`706 ms`)
- **MD5 Duplicate (empty `field_note`):** `decision="flag_recheck"`, `priority="medium"`, `conditions=["uncertain"]` (`589 ms`)
- **Healthy Growth (empty `field_note`):** `decision="accept"`, `priority="low"`, `conditions=["alive_healthy"]` (`654 ms`)
- **SORCE Rope A Dive Brief:** `alert_level="elevated"`, 3 grounded action items (`B1`, `E4`, `ALL`), `4.07 s`

## Distil Labs Budget Accounting

- **Starting Balance:** `$200.00`
- **Dry-Run Estimated Spend:** `$5.50` (`$0.22` teacher eval + `$0.56` smoke synthgen + `$4.48` full synthgen + `$0.24` cloud retry; `$0.48` from failed SkyPilot jobs auto-refunded)
- **Remaining Account Balance (`distil billing balance`):** **`$199.76`**

## Local Offline Setup & Reproducibility

```bash
# 1. Regenerate & validate seed dataset
.venv/bin/python distil_labs/scripts/build_seed_dataset.py

# 2. Register quantized GGUF in Ollama (place sorce-coral-triage-Q4_K_M.gguf in models/distil_labs/)
ollama create sorce-coral-triage -f distil_labs/Modelfile

# 3. Run offline held-out evaluation against http://127.0.0.1:11434/v1/chat/completions
.venv/bin/python distil_labs/scripts/eval_local_ollama.py --model sorce-coral-triage
```

## Privacy & Repository Hygiene

- **Zero raw imagery uploaded:** All Distil Labs data are synthetic/anonymized JSON measurement-schema records.
- **Zero binaries committed:** `models/` and `*.gguf` are strictly gitignored; only configs, seed JSONL, evaluation reports, scripts, `Modelfile`, and docs are tracked in `distil_labs/`.
