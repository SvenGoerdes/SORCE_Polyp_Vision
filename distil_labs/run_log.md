# Distil Labs Run Log — SORCE Coral Triage (`sorce-coral-triage`)

- **Backend:** `distil` CLI v0.43.0 (`rituale-koans-4b@icloud.com`)
- **Starting Balance:** `$200.00`
- **Current Account Balance:** `$199.76` (`$0.24` held for running retry `592fa44e`; failed jobs `9321b5bf` & `5f1187c4` auto-refunded)
- **Cumulative Estimated Job Value (non-refunded):** `$5.50` (`$0.22` teacher eval + `$0.56` smoke synthgen + `$4.48` full synthgen + `$0.24` cloud retry)
- **Student Model:** `Qwen3-4B-Instruct-2507` (`Qwen/Qwen3-4B-Instruct-2507`, standard `Qwen3ForCausalLM`, `enable_thinking: false`, Apache-2.0)
- **Teacher & Fixed Judge:** `zai.glm-5.3-low-thinking`
- **Task:** `question-answering` (`synthgen.output_is_json: true`) serving unified strict JSON outputs for `coral_triage` (5 decisions + Kara's 9 conditions, measurement-driven with optional `field_note`) and `dive_brief` (3 alert levels + grounded action items)

## Platform Lineage & Spend Ledger

| Step | Entity / Job ID | Parent ID | Details | Dry-Run Est. | Status |
| :--- | :--- | :--- | :--- | :---: | :--- |
| Root Dataset | `7c88d415-eeec-480e-bab0-f37b23bf4999` | — | 56 train + 20 held-out test (`direct_upload`, 0 overlap) | `$0.00` | `JOB_SUCCESS` |
| Teacher Eval | `471ab637-de06-4e20-b916-3f88858574a6` | `7c88d415-eeec-480e-bab0-f37b23bf4999` | `zai.glm-5.3-low-thinking` on 20 unseen test rows: judge `0.85`, ref-free `0.85`, deterministic primary+schema `18/20 (90.0%)` | `$0.22` | `JOB_SUCCESS` |
| Smoke Synthgen | `46c370fe-bd30-461e-baaa-81812697aa3a` | `7c88d415-eeec-480e-bab0-f37b23bf4999` | 188 rows (`174/188 = 92.6%` valid; `150/150` triage valid; caught 14 `dive_brief` key renames) | `$0.56` | `JOB_SUCCESS` |
| Full Synthgen | `e7fc8613-8935-4864-9f14-1b178e99119a` | `7c88d415-eeec-480e-bab0-f37b23bf4999` | 1,115 rows (`1,095/1,115 = 98.2%` valid: `920 coral_triage` with `82.3%` empty `field_note`, `175 dive_brief` with 0 key errors) | `$4.48` | `JOB_SUCCESS` |
| Clean Train Dataset | `4a1c0222-3846-4d4c-821f-6473d175851c` | *(local filter of `e7fc8613`)* | `audit_dataset.py` filtered 20 imperfect rows -> 1,151 unique valid train rows (56 seed + 1,095 synth) + 20 unseen test rows | `$0.00` | `JOB_SUCCESS` |
| Cloud SLM (`Qwen3-4B`) | `9321b5bf-0893-4976-ba97-33c1ebc48c7d` | `4a1c0222-3846-4d4c-821f-6473d175851c` | Failed server-side: `InvalidSkyPilotConfigError: Found unsupported field 'max_launching_jobs_per_user'` (auto-refunded; reported via `distil feedback`) | `$0.24` *(refunded)* | `JOB_FAILURE` |
| Cloud SLM (`Qwen3-1.7B`) | `5f1187c4-4f6e-425e-b91c-e5b85b5361f7` | `4a1c0222-3846-4d4c-821f-6473d175851c` | Failed with same server-side SkyPilot config error (auto-refunded) | `$0.24` *(refunded)* | `JOB_FAILURE` |
| Cloud SLM Retry (`Qwen3-4B`) | `592fa44e-5163-44eb-bc86-b63d6311f8cf` | `4a1c0222-3846-4d4c-821f-6473d175851c` | Retry submitted after filing `distil feedback` | `$0.24` | `JOB_RUNNING` |

## Local Apple Silicon MLX LoRA SFT + GGUF Packaging (Distilled from `4a1c0222`)

Because Distil Labs' managed SkyPilot GPU launcher hit a server-side config mismatch (`max_launching_jobs_per_user`), we trained the exact same student (`Qwen/Qwen3-4B-Instruct-2507`) locally on Apple M5 Pro (`mlx-lm` v0.32.2) directly on our 1,151 Distil Labs `zai.glm-5.3-low-thinking` distilled rows (keeping all 20 held-out test rows 100% unseen), fused into BF16, quantized via `llama.cpp` to `Q4_K_M` GGUF (`2,381.6 MB`), and registered in Ollama as `sorce-coral-triage`:

- **Stage 1 (`220` iters, `r=16`, 16 layers, `mask_prompt=true`, `lr=1.2e-4`, 50/50 full + compact `slm.py` prompt):**
  - `val_loss`: `3.078 -> 1.074 -> 0.914 -> 0.845 -> 0.816` (`train_loss -> 0.663`)
  - Held-out 20-row eval (`eval_finetuned_ollama.json`): `85.0%` primary (`78.6%` triage, `100.0%` dive brief, `100.0%` JSON/schema valid)
- **Stage 2 (`+330` resumed iters = `550` cumulative, ~1.9 epochs, `lr=8e-5 -> 5e-6` cosine):**
  - `val_loss`: `0.817 -> 0.780 -> 0.747 -> 0.686 -> 0.595` (`train_loss -> 0.583`)
  - Quantized GGUF: `models/distil_labs/sorce-coral-triage-Q4_K_M.gguf` (`2,381.6 MB`, gitignored)
  - Held-out 20-row eval (`eval_finetuned_v2_ollama.json`, `response_format=json_object`):
    - **JSON Valid:** `100.0%` (20/20)
    - **Schema Valid:** `100.0%` (20/20)
    - **Overall Primary Accuracy:** **`90.0%` (18/20)** — matches flagship teacher `zai.glm-5.3-low-thinking`, **+30.0% over base `Qwen3-4B` (60.0%)**
    - **`coral_triage` Decision Accuracy:** **`92.9%` (13/14)** — beats zero-shot teacher (`85.7%`) and **+35.8% over base (`57.1%`)**
    - **Sep-2025 Calibration Dip (`recalibrate_ruler`):** **3/3 (100%)** (base failed!)
    - **Genuine Individual Loss (`urgent_dive_inspect`):** **3/3 (100%)**
    - **Mature Replant Candidates (`replant_candidate`):** **2/2 (100%)** (both base & zero-shot teacher failed 0/2!)
    - **MD5 Duplicate / Open-Set (`flag_recheck`):** **3/3 (100%)**
    - **Kara 9-Tag Condition Jaccard:** **`0.893`** (+0.214 vs base `0.679`)
    - **`dive_brief` Alert Accuracy:** **`83.3%` (5/6)**, **0 hallucinated slot codes**
    - **Median Latency:** `1,223 ms` overall (~`840 ms` per coral triage)

## Product Feedback Logged

- Sent via `distil feedback` (`Feedback sent. Thank you!`): reported server-side `sky.exceptions.InvalidSkyPilotConfigError: Found unsupported field 'max_launching_jobs_per_user'` on SLM jobs `9321b5bf` and `5f1187c4`.
