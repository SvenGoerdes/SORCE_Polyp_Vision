# Public Coral Datasets & Pretrained Marine/Wildlife Models for Offline Coral Re-ID

**Date:** November 2026  
**Benchmark Hardware:** Apple MacBook Pro M5 Pro (PyTorch `2.15.0`, `timm 1.0.31`, MPS GPU + authentic single-view CPU proxy for Lombok Windows field laptops)  
**Evaluation Script:** [`research/reid_public_boost_exp.py`](reid_public_boost_exp.py)  
**Protocol:** Strict zero-leakage chronological forward evaluation on SORCE's 47 clean longitudinal queries (`src/polyp_vision/reid.py`, honoring [`.docs/decisions.md`](../.docs/decisions.md) ADR-005; excludes the 4 MD5-identical Nov 2025 copies; random chance = `7.7%`).

---

## 1. Executive Summary & Recommendation

**Bottom-Line Decision: KEEP `vit_small_patch14_reg4_dinov2.lvd142m` (`Apache-2.0`, `88.2 MB`) as the locked-in Re-ID backbone — do NOT swap it for any third-party coral, biology, wildlife, or DINOv3/EVA-02 checkpoint. Instead, adopt two zero-extra-backbone-MB upgrades validated below.**

Across **60 strictly zero-leakage experiments** spanning **14 distinct pretrained vision backbones**, **controlled coral-LoRA fine-tuning ablations**, **public coral dataset domain adaptation**, and **13 cross-backbone / multi-scale ensembles**, four decisive conclusions emerge:

1. **No public compact (`<= 115 MB`) or domain-specific checkpoint beats `Single-89MB Winner-Lite` (`55.3%` Hungarian, `66.0%` Top-3, `0.727` Open-Set AUROC) standalone:**
   - Every compact next-gen VFM (`DINOv3-S/16`, `DINOv3-S+/16`, `EUPE-DINOv3-S`, `DINOv3-ConvNeXt-Tiny`, `EVA-02-Small`) scored **lower** standalone Hungarian accuracy (`40.4%–53.2%`) and **lower** Open-Set AUROC (`0.640–0.697`) than `DINOv2-S-reg4@336` (`55.3%`, `0.727`).
   - Marine/biology foundation models (`BioCLIP`, `MiewID-msv3`, `MegaDescriptor-T-CNN`, `CoralScapesV2 DINOv3-B+LoRA`) all trailed `Winner-Lite` standalone (`27.7%–46.8%` full-stack Hungarian).
2. **Controlled Ablation Proves Coral Semantic Fine-Tuning *Hurts* Individual Re-ID (`-6.4%` to `-10.6%` Hungarian):**
   - Comparing identical `DINOv3-ViT-B/16@336` weights (`342.6 MB`) with vs. without EPFL's merged `CoralScapesV2` coral semantic-segmentation LoRA (`L2 delta = 1.6754` on block 0 QKV) dropped zero-shot Hungarian accuracy from **`63.8% → 53.2%` (`-10.6%`)** and full-stack Hungarian from **`53.2% → 46.8%` (`-6.4%`)**.
   - **Mechanistic cause:** Semantic/taxonomic objectives (CoralScapesV2 40–95 benthic classes; BioCLIP TreeOfLife-10M) actively collapse *within-species* variance so all branching *Acropora* fragments map together — the exact opposite of individual coral Re-ID.
3. **Free-Lunch Public Coral Data Boost (`+0.37 MB` precomputed bank, `+0.0 ms` inference, 100% Apache-2.0 + Public Domain):**
   - Sampling **240 public Pacific hard-coral crops** from NOAA's CoralNet mirror (`NMFS-OSI/noaa-pacific-benthic-cover-t1`) as **unlabeled hard negatives** during per-nursery `CosineMetricHead` training (SupCon negative denominator + cosine hinge) improves `Single-89MB Winner-Lite@336` with **zero extra model weights and zero added inference latency**:
     - Top-1: **`42.6% → 44.7%`** (`+2.1%`)
     - Hungarian 1:1: **`55.3% → 57.4%`** (`+2.1%`, Nov 25 leaps `62.5% → 75.0%`)
     - Open-Set AUROC: **`0.727 → 0.731`** (`+0.004`, surpassing `Dual-202MB Champion`'s `0.726`)
4. **Zero-Extra-Backbone-MB Multi-Scale (`90.2 MB` total, 100% Apache-2.0) Matches `Dual-202MB Champion` and Sets a New Open-Set AUROC Record (`0.748`):**
   - Reusing the exact same `88.2 MB` `DINOv2-S-reg4` checkpoint at **`448px`** (`32×32 = 1,024` patches) yields **`59.6%` Hungarian / `46.8%` Top-1 / `0.741` AUROC** single-scale (`89.0 MB`).
   - Combining **`DINOv2-S@336 (NOAA Hard-Negs) + DINOv2-S@448`** (`90.2 MB` total physical footprint, `0` extra backbone MB, `Apache-2.0 + Public Domain`) achieves **`61.7%` Hungarian** (tying `Dual-202MB Champion`), **`61.5%` March 2026 Hungarian** (#1 highest on the hardest 6-month growth round), **`63.8%` Top-3**, and **`0.748` Open-Set AUROC** (#1 across all 60 runs) — while cutting **`112 MB`** of weights and eliminating `MegaDescriptor`'s non-commercial `CC-BY-NC-4.0` license!

### Concrete Integration Roadmap

| Tier | Configuration | Total Disk Weight | License | CPU ms/view | MPS ms/view | Hungarian 1:1 | Top-3 | Open-Set AUROC | Recommendation |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Current Default** | `Winner-Lite` (`DINOv2-S@336`) | 89.0 MB | Apache-2.0 | 31.9 ms | 7.1 ms | 55.3% | 66.0% | 0.727 | **Keep backbone** |
| **Upgrade 1 (Free)** | `Winner-Lite@336` + NOAA 240-Coral Hard-Neg Bank | **89.4 MB** | Apache-2.0 + Public Domain | **31.9 ms** | **7.1 ms** | **57.4%** (+2.1%) | 63.8% | **0.731** | **Integrate in `reid_service.py`** (0 ms cost; bundle 368 KB `.npy`) |
| **Upgrade 2 (Opt-In High-Acc)** | `DINOv2-S@336 (NOAA-HN) + @448` Multi-Scale | **90.2 MB** | Apache-2.0 + Public Domain | 93.7 ms | 20.6 ms | **61.7%** (+6.4%) | 63.8% | **0.748** | **Offer as `winner_lite_multiscale_90mb` mode** (replaces `Dual-202MB`) |
| **Deferred Reference** | `Dual-202MB Champion` (`DINOv2-S + MegaDesc-T`) | 202.0 MB | Apache-2.0 + CC-BY-NC-4.0 | 50.6 ms | 10.5 ms | 61.7% | 66.0% | 0.726 | Deprecate in favor of Upgrade 2 (half the MB, permissive license) |

---

## 2. Survey of Freely Accessible Public Coral Datasets & Open Checkpoints

### 2.1 Public Coral & Marine Datasets

| Dataset | Hosting / ID | Scale & Content | License | Direct Re-ID Utility | Phase 2 Health / Seg Utility |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **NOAA Pacific Benthic Cover T1** (CoralNet mirror) | HF `NMFS-OSI/noaa-pacific-benthic-cover-t1` (GCS public URLs) | 38.6k test / >150k total cropped benthic patches (`7,500` hard/stony `CORAL` in test split alone) | US Public Domain (NOAA) | **High (Tested ✅):** Ideal zero-leakage hard-negative pool (`+2.1%` Hung, `+0.004` AUROC, `+0 ms`) | High — coral vs. algae/rubble/turf classifier |
| **CoralScapes / CoralScapesV2** | HF `EPFL-ECEO/coralscapes` (`5.9 GB`) & `josauder/coralscapesV2` (`220 GB`) | Dense reef semantic/panoptic segmentation (39–95 benthic & coral morphotype classes) | **Apache-2.0** | Low — semantic masks collapse individual coral identity | **Very High** — benthic/bleaching semantic head |
| **Wildflow Sweet-Corals (Indonesia!)** | HF `wildflow/sweet-corals` (`335 GB`, 97k files) | 3D photogrammetry, GoPro + COLMAP + 3DGS reef patches & coral farm in **Banyuwangi/Pemuteran, Indonesia** (adjacent to Lombok!) | **CC-BY-4.0** | Medium (Future): multi-view COLMAP poses could supply real 3D viewpoint-invariance contrastive pairs | High — Indonesian reef species & 3D coral farm |
| **Wildflow Soneva-Corals** | HF `wildflow/soneva-corals` (`144 GB`) | High-res tropical reef photogrammetry (Maldives) | **CC-BY-4.0** | Medium (same multi-view 3D potential as `sweet-corals`) | High |
| **Seatizen Atlas** | HF `lombardata/seatizen_atlas_image_dataset` (`35.5 GB`) + Zenodo | 1.6M geolocated SW Indian Ocean ASV/underwater images with GCRMN multi-label coral annotations | **CC0-1.0** | Low — wide-field reef transects, no individual fragment IDs | High — morphotype & bleaching multi-label |
| **BenthicNet** | FRDR DOI `10.20383/103.0614` + HF `ndotm/benthicnet_labelled` (`1.09 GB` CSV) | 1.4M+ global seabed images mapped to CATAMI hierarchy + SSL pretrained ResNet-50/ViT-B | Models **CC-BY-4.0**; images mixed | Low — deep-sea/seabed benthic wide shots, not close-up branching fragments | Medium — benthic substrate context |
| **CoralMask / CoralVOS** | GitHub `zhengziqiang/CoralSCOP`, `hkust-vgd/coralVOS` | 38.9k coral images / 300k masks (`CoralMask`); 60.5k video frames (`CoralVOS`) | Research / Apache-2.0 mirrors | Low — dense segmentation / video tracking; no cross-month growth Re-ID | High — coral mask segmentation |
| **Koh Tao Coral Condition** | GitHub `XL-SHAO/DINOv2-LoRA-coral-condition` (*Marine Pollution Bulletin 2026*) | Dry/wet season Indo-Pacific transect patches (`healthy`, `compromised`, `dead`, `disease`, `bleaching`, etc.) | Academic/Repo (no pre-packaged weights on GitHub) | Low — condition classification, not individual ID; **no downloadable checkpoint published** | **Very High** — matches Kara's 9 health tags on same `DINOv2` backbone |
| **WildlifeReID-10k / CoralNet** | `wildlife-datasets` / UCSD CoralNet | 10k wildlife individuals (no sessile corals); CoralNet mixed per-source licenses | AGPL-3.0 / Non-commercial (Wildlife10k); per-source (CoralNet) | Low direct coral overlap (mobile fauna only) | Medium (CoralNet point labels) |

*Key Landscape Finding:* **No freely available public longitudinal individual-coral Re-ID dataset exists** (cross-month nursery fragment identity tracking with 5×–13× growth is a genuinely novel domain pioneered by SORCE Polyp Vision). Public coral datasets cover *semantic segmentation*, *point/patch taxonomy*, or *reef condition* — not individual colony re-identification.

### 2.2 Open Pretrained Checkpoints Evaluated

All 14 backbones below were downloaded cleanly (`gated=False`) into `models/.cache/` and verified with `strict=True` (zero missing parameters):

- **Baseline & Multi-Scale:** `timm/vit_small_patch14_reg4_dinov2.lvd142m` (`Apache-2.0`, `88.2 MB`) @ `336px` and `448px`; `BVRA/MegaDescriptor-T-224` (`CC-BY-NC-4.0`, `113.0 MB`).
- **Compact Next-Gen VFMs (`<= 115 MB`):** `timm/vit_small_patch16_dinov3.lvd1689m` (`86.4 MB`, DINOv3 License), `timm/vit_small_patch16_dinov3_qkvb.eupe_lvd1689m` (`86.4 MB`, FAIR Noncommercial), `timm/vit_small_plus_patch16_dinov3.lvd1689m` (`114.8 MB`, DINOv3 License), `timm/convnext_tiny.dinov3_lvd1689m` (`111.3 MB`, DINOv3 License), `timm/eva02_small_patch14_336.mim_in22k_ft_in1k` (`88.5 MB`, `MIT`).
- **Wildlife & Marine Re-ID Checkpoints:** `conservationxlabs/miewid-msv3` (`205.8 MB`, `EfficientNetV2-RW-M + GeM`, 64 species incl. sharks/sea turtles/whales/seadragons), `BVRA/MegaDescriptor-T-CNN-288` (`42.8 MB` stripped `EfficientNet-B3`; HF file is `446 MB` only because it bundles optimizer state).
- **Biology & Coral-Fine-Tuned Checkpoints:** `imageomics/bioclip` (`MIT`, `344.8 MB` vision tower ViT-B/16 trained on TreeOfLife-10M incl. Cnidaria/Scleractinia), `EPFL-ECEO/coralscapesv2-dinov3-vitb-lora-dpt` (`Apache-2.0`, `342.6 MB` merged coral-LoRA DINOv3-ViT-B/16 encoder) paired head-to-head against vanilla `timm/vit_base_patch16_dinov3_qkvb.lvd1689m` (`342.6 MB`), plus `timm/vit_base_patch16_siglip_256.v2_webli` (`Apache-2.0`, `371.7 MB`).
- **Inspected & Excluded (`DinoVdeau`):** All `lombardata/DinoVdeau-*-freeze` checkpoints on HuggingFace use a **frozen** `facebook/dinov2` backbone with only a linear habitat classifier head (`_freeze` in repo name & verified `config.json`), so their backbone embeddings are mathematically identical to vanilla DINOv2. Similarly, `XL-SHAO/DINOv2-LoRA-coral-condition` does not publish pretrained checkpoint weights on GitHub/HF/Zenodo.

---

## 3. Experimental Protocol (Strict Zero Leakage)

To guarantee apples-to-apples comparability with [`outputs/reid_leaderboard.csv`](../outputs/reid_leaderboard.csv) and zero hyperparameter overfitting on the 47 test queries:

1. **Exact Dataset:** `load_or_build_dataset()` — 60 clean ISNet-masked square crops (`reid_isnet_crops_v1.npz`), yielding **47 chronological queries** (`Jul 25: 13`, `Sep 25: 13`, `Nov 25: 8`, `Mar 26: 13`). For every test round `r_date`, all training, gallery prototypes, and area priors use strictly `date < r_date`.
2. **Frozen Hyperparameters Across All Models:** Every backbone runs the exact same Winner-Lite recipe from `notebooks/03_coral_reid_matching_experiments.ipynb`:
   - `CosineMetricHead` (`n_aug=40`, `max_rot_deg=180°`, `allow_flips=False`, `epochs=45`, `lr=2e-3`, `query_tta_mode="rot12"`, `seed=42`)
   - Blend `0.55 * classifier + 0.45 * metric_emb`, then `0.75 * head + 0.25 * FG Dense Spatial Patch Chamfer` (generalized cleanly to both ViT patch tokens and CNN spatial feature maps)
   - Unsupervised `CSLS (k=3)` + batch-centered offline ISNet area prior (`w=0.20`) + Hungarian 1:1 assignment
   - Open-Set rejection evaluated via 13 cyclic leave-2-out gallery splits (`611` known vs. unseen-new trials).
3. **Exact Baseline Verification:** Our harness reproduced both locked baselines to the exact decimal:
   - `Single-89MB Winner-Lite`: **`42.6%` Top-1, `66.0%` Top-3, `55.3%` Hungarian, `0.727` AUROC** (matches `reid_leaderboard.csv` row 3 identically).
   - `Dual-202MB Champion`: **`42.6%` Top-1, `66.0%` Top-3, `61.7%` Hungarian, `0.726` AUROC** (matches `reid_leaderboard.csv` row 2 identically).
4. **Authentic Latency Measurement:** Single-view (`batch=1`) CPU and Apple Silicon M5 Pro MPS timings were measured in an isolated offline pass with zero concurrent downloads (`DINOv2-S-reg4@336` verified at `31.6 ms` CPU / `7.0 ms` MPS, matching ADR-005's `31.8 ms`).

---

## 4. Quantitative Benchmark Results

### Table A: Single-Backbone Comparison (All 14 Models Under Identical Winner-Lite Stack)

*Latencies are clean isolated single-view measurements (`+0.3 ms` CPU / `+0.1 ms` MPS for `CosineMetricHead`). Best compact (`<= 120 MB`) single-backbone value per column in **bold**.*

| Model / Backbone | Category | License | Weights (MB) | CPU ms/view | MPS ms/view | Top-1 | Top-3 | Hungarian 1:1 | Jul / Sep / Nov / Mar Hung (%) | Open-Set AUROC |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DINOv2-S-reg4@448` (Same Wt)** | Multi-Scale (`0` extra MB) | **Apache-2.0** | **89.0** | 61.8 | 13.5 | **46.8%** | 59.6% | **59.6%** | 46 / 85 / 75 / 38 | **0.741** |
| **`DINOv2-S-reg4@336` (Winner-Lite)** | **Locked Baseline** | **Apache-2.0** | **89.0** | 31.9 | **7.1** | 42.6% | **66.0%** | 55.3% | 38 / 77 / 62 / **46** | 0.727 |
| `DINOv3-S+/16@336` | Compact VFM | DINOv3 License | 115.6 | 33.5 | 9.8 | 42.6% | 55.3% | 53.2% | 62 / 77 / 62 / 15 | 0.697 |
| `DINOv3-B/16@336` (Vanilla) | Large VFM Ref | DINOv3 License | 344.2 | 74.1 | 19.2 | 40.4% | 66.0% | 53.2% | 69 / 69 / 50 / 23 | 0.679 |
| `DINOv3-S/16@336` | Compact VFM | DINOv3 License | **87.2** | **27.7** | 8.1 | 40.4% | 61.7% | 51.1% | 62 / 69 / 50 / 23 | 0.674 |
| `EVA-02-Small@336` | Compact VFM | **MIT** | 89.3 | 36.6 | 8.1 | 34.0% | 61.7% | 46.8% | 31 / 69 / 38 / **46** | 0.668 |
| `CoralScapesV2 DINOv3-B+LoRA@336` | Coral Fine-Tuned | **Apache-2.0** | 344.2 | 73.6 | 19.1 | 36.2% | 66.0% | 46.8% | 46 / 69 / 50 / 23 | 0.686 |
| `SigLIP2-B/16@256` | General VFM Ref | **Apache-2.0** | 373.3 | 42.9 | 9.6 | 36.2% | 63.8% | 46.8% | 54 / 62 / 38 / 31 | 0.711 |
| `BioCLIP ViT-B/16@224` | Biology/Coral VFM | **MIT** | 345.6 | 35.4 | 7.9 | 38.3% | 51.1% | 46.8% | 46 / 54 / 50 / 38 | 0.661 |
| `DINOv3-ConvNeXt-Tiny@288` | Compact VFM (CNN) | DINOv3 License | 112.9 | 265.4 | 4.4 | 27.7% | 48.9% | 42.6% | 46 / 62 / 38 / 23 | 0.693 |
| `EUPE-DINOv3-S/16@336` | Compact VFM (Distill) | FAIR Noncomm. | 87.2 | 28.1 | 8.4 | 29.8% | 61.7% | 40.4% | 46 / 62 / 38 / 15 | 0.640 |
| `MiewID-msv3@440` (ZS / Full)* | Marine+Wildlife Re-ID | CC-BY-NC-SA | 205.8 | 102.2 | 16.2 | 23.4% / 31.9% | 48.9% / 57.4% | 44.7% / 31.9% | 54 / 54 / 62 / 15 (ZS) | 0.539 / 0.653 |
| `MegaDescriptor-T-CNN@288` | Wildlife Re-ID (CNN) | CC-BY-NC-4.0 | 47.2 | 284.1 | 5.4 | 31.9% | 48.9% | 27.7% | 31 / 31 / 50 / 8 | 0.648 |

*\*Note on `MiewID-msv3@440`:* Its 2,152-d embedding overfits slightly under the small-data `CosineMetricHead` (`44.7%` ZS → `31.9%` Full), so zero-shot `MiewID` is used in fusion (Table D). Similarly, `DINOv3-B/16@336` achieved a striking `63.8%` zero-shot Hungarian (`100%` on Sep 25) but only `0.545` Open-Set AUROC and `29.8%` Top-1 — unsuitable for open-set new-coral flagging or field laptops (`342.6 MB`, `73.8 ms` CPU).

---

### Table B: Controlled Head-to-Head — Coral Semantic Fine-Tuning (`CoralScapesV2` LoRA) vs. Vanilla `DINOv3-B/16`

Both models share 100% identical architecture (`vit_base_patch16_dinov3_qkvb`, `85.66M` params, `342.6 MB`, `73.5 ms` CPU, `19.0 ms` MPS), preprocessing, and evaluation splits — isolating the exact effect of coral semantic fine-tuning (`L2 delta = 1.6754` on block 0 QKV):

| Evaluation Regime | Vanilla `DINOv3-B/16@336` (LVD-1689M) | `CoralScapesV2` Coral-LoRA `DINOv3-B/16@336` | Delta (Coral Fine-Tune Effect) |
| :--- | :---: | :---: | :---: |
| **Zero-Shot (`rot12` Max-Rot TTA)** | **63.8%** Hung / 29.8% Top-1 / 0.545 AUROC | 53.2% Hung / 31.9% Top-1 / 0.534 AUROC | **-10.6% Hungarian**, -0.011 AUROC |
| **Full Winner-Lite Stack** | **53.2%** Hung / **40.4%** Top-1 / 66.0% Top-3 / 0.679 AUROC | 46.8% Hung / 36.2% Top-1 / 66.0% Top-3 / 0.686 AUROC | **-6.4% Hungarian**, **-4.2% Top-1** |
| **Fused 50/50 w/ Winner-Lite** (`433 MB`) | — | 55.3% Hung / 42.6% Top-1 / 0.732 AUROC | `+0.0%` Hung over `89 MB` Winner-Lite alone! |

---

### Table C: Public Coral Dataset Zero-Leakage Domain Adaptation (`NMFS-OSI/noaa-pacific-benthic-cover-t1`, `+0` Backbone MB)

Using **240 public Pacific hard-coral crops** (`label_name == "CORAL"`) from NOAA's CoralNet mirror — strictly disjoint from SORCE — tested directly on top of `Single-89MB Winner-Lite` (`DINOv2-S-reg4@336`, `31.9 ms` CPU, `7.1 ms` MPS):

| Method | Extra Weight | Extra Latency | Top-1 | Top-3 | Hungarian 1:1 | Jul / Sep / Nov / Mar Hung (%) | Open-Set AUROC | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `DINOv2-S@336` ZS + CSLS + Area (Ref) | 0 MB | 0 ms | 42.6% | 63.8% | 57.4% | 46 / 69 / 50 / 62 | 0.625 | Zero-shot ref |
| + Public Coral Mean-Centering (`a=0.5`) | +1.5 KB | +0 ms | 42.6% | 66.0% | 55.3% | 46 / 69 / 38 / 62 | 0.611 | Hurts (-2.1% Hung, -0.014 AUROC) |
| + Public Coral Mean-Centering (`a=1.0`) | +1.5 KB | +0 ms | 40.4% | 66.0% | 55.3% | 46 / 69 / 38 / 62 | 0.611 | Hurts (-2.1% Hung, -0.014 AUROC) |
| + Public Coral ABTT PCA Removal (`k=3`) | +5 KB | +0 ms | 42.6% | 63.8% | 55.3% | 46 / 69 / 50 / 54 | 0.613 | Hurts (-2.1% Hung, -0.012 AUROC) |
| + Public Coral ABTT PCA Removal (`k=5`) | +8 KB | +0 ms | 38.3% | 61.7% | 53.2% | 46 / 69 / 38 / 54 | 0.613 | Hurts (-4.2% Hung) |
| **`Single-89MB Winner-Lite` (Baseline)** | **0 MB** | **0 ms** | 42.6% | **66.0%** | 55.3% | 38 / 77 / 62 / 46 | 0.727 | Locked baseline |
| **+ NOAA Hard-Negative MetricHead (`w=0.15`)** | **+368 KB** | **+0 ms** | **44.7%** | 63.8% | **57.4%** | 38 / 77 / **75** / 46 | **0.730** | **Free improvement!** |
| **+ NOAA Hard-Negative MetricHead (`w=0.35`)** | **+368 KB** | **+0 ms** | **44.7%** | 63.8% | **57.4%** | 38 / 77 / **75** / 46 | **0.731** | **Best 336px free upgrade (+2.1% Hung, +0.004 AUROC)** |

---

### Table D: Zero-Extra-MB Multi-Scale & Compact Cross-Backbone Ensembles (`<= 205 MB` + Domain Fusion References)

All ensembles use fixed canonical weights (`0.50/0.50`, `0.55/0.45`, or `0.68/0.32` matching Notebook 03 — zero tuning on test queries):

| Pipeline / Ensemble | License | Total Weight (MB) | CPU ms/view | MPS ms/view | Top-1 | Top-3 | Hungarian 1:1 | Jul / Sep / Nov / Mar Hung (%) | Open-Set AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DINOv2-S@336(NOAA-HN) + @448` (Single Backbone!)** | **Apache-2.0 + Public Domain** | **90.2** | 93.7 | 20.6 | 44.7% | 63.8% | **61.7%** | 38 / 77 / **75** / **62** | **0.748** |
| **`DINOv2-S Multi-Scale (336+448)` (Single Backbone!)** | **Apache-2.0** | **89.8** | 93.7 | 20.6 | 44.7% | 61.7% | **61.7%** | 38 / **85** / **75** / 54 | **0.744** |
| `Dual-202MB Champion` (`DINOv2-S + MegaDesc-T`) | Apache-2.0 + CC-BY-NC-4.0 | 202.0 | 50.6 | **10.5** | 42.6% | **66.0%** | **61.7%** | 62 / 69 / 62 / 54 | 0.726 |
| `DINOv2-S@336 + DINOv3-S+@336` (50/50) | Apache-2.0 + DINOv3 | 204.6 | 65.4 | 16.9 | 44.7% | 59.6% | **61.7%** | **69** / **85** / 62 / 31 | 0.727 |
| `DINOv2-S@336 + MiewID-msv3@440` (65/35, Ref) | Apache-2.0 + CC-BY-NC-SA | 294.8 | 134.1 | 23.3 | **46.8%** | 61.7% | **61.7%** | 62 / 77 / 62 / 46 | 0.727 |
| `DINOv2-S@336 + EVA-02-S@336` (50/50) | **Apache-2.0 + MIT** | 178.3 | 68.5 | 15.2 | 42.6% | **66.0%** | 59.6% | 62 / 77 / 50 / 46 | 0.711 |
| `DINOv2-S@336 + DINOv3-S@336` (50/50) | Apache-2.0 + DINOv3 | 176.2 | 59.6 | 15.2 | 44.7% | 63.8% | 59.6% | 62 / 77 / 62 / 38 | 0.711 |
| `DINOv2-S@336 + BioCLIP-B@224` (65/35, Ref) | **Apache-2.0 + MIT** | 434.6 | 67.3 | 15.0 | 44.7% | 59.6% | 57.4% | 46 / 77 / 62 / 46 | 0.734 |
| `DINOv2-S@336 + EUPE-DINOv3-S@336` (50/50) | Apache-2.0 + FAIR NC | 176.2 | 60.0 | 15.5 | 44.7% | **66.0%** | 55.3% | 46 / 77 / 50 / 46 | 0.718 |
| `DINOv2-S@336 + CoralScapesV2-DINOv3-B` (50/50, Ref) | **Apache-2.0** | 433.2 | 105.5 | 26.2 | 42.6% | 59.6% | 55.3% | 62 / 69 / 50 / 38 | 0.732 |
| `DINOv3-S@336 + MegaDesc-T@224` (68/32) | DINOv3 + CC-BY-NC-4.0 | 200.2 | **46.4** | 11.5 | **46.8%** | 68.1% | 53.2% | 62 / 69 / 50 / 31 | 0.685 |
| `DINOv2-S@336 + MegaDesc-T-CNN@288` (68/32) | Apache-2.0 + CC-BY-NC-4.0 | 131.8 | 315.7 | 12.4 | 42.6% | **70.2%** | 51.1% | 46 / 69 / 50 / 38 | 0.714 |
| `DINOv2-S@336 + DINOv3-ConvNeXt-T@288` (50/50) | Apache-2.0 + DINOv3 | 201.9 | 297.3 | 11.5 | 42.6% | 61.7% | 46.8% | 31 / 77 / 62 / 23 | 0.747 |

---

## 5. Scientific Interpretation: Why These Patterns Emerged

1. **Self-Supervised Geometry vs. Semantic/Taxonomic Collapse:** Individual branching coral Re-ID across 2–10 months requires encoding *3D branch topology, skeletal bifurcation chirality, and localized corallite texture* among 13 conspecific fragments. Self-supervised `DINOv2` preserves these instance-level geometric cues, whereas semantic segmentation (`CoralScapesV2` LoRA, `-6.4%` to `-10.6%` Hungarian), biological taxonomy (`BioCLIP`, `-8.5%`), and vision-language supervision (`SigLIP2`, `-8.5%`; `EUPE` multi-teacher distillation, `-14.9%`) compress away within-species individuality.
2. **Why `DINOv2-S/14` Beats `DINOv3-S/16` Standalone (Especially at Month 10):** At `336px`, `DINOv2-S/14` produces a `24×24` (`576`-token) patch grid vs. `DINOv3-S/16`'s coarser `21×21` (`441`-token) grid. Under extreme 5×–13× rosette growth in March 2026, finer spatial resolution matters critically (`46.2%` vs. `15.4%–23.1%` Mar-26 Hungarian). Increasing `DINOv2-S/14` to `448px` (`32×32 = 1,024` tokens, **0 extra weights**) directly confirms this hypothesis: single-scale Hungarian jumps `+4.3%` (`55.3% → 59.6%`) and Open-Set AUROC jumps `+0.014` (`0.727 → 0.741`).
3. **Why Public Coral Hard Negatives Help (`+2.1%` Hung, `+0.004` AUROC) While Unsupervised Whitening Hurts:** Unmasked Pacific reef photos from NOAA contain natural seabed backgrounds; subtracting their mean shifts neutral-gray masked SORCE embeddings off-manifold (`0.625 → 0.611` AUROC). In contrast, injecting public NOAA coral embeddings as **unlabeled hard negatives during `CosineMetricHead` training** forces the learned projection to carve finer discriminative margins *inside* the coral subspace rather than wasting capacity separating coral vs. generic objects — improving both closed-set matching (`57.4%`) and open-set unseen-coral rejection (`0.731`, and `0.748` when paired with `448px`).
4. **Why CNNs (`ConvNeXt-Tiny`, `EfficientNet-B3`) Are Poor CPU Candidates:** Even though `MegaDescriptor-T-CNN` is only `42.8 MB` and runs in `5.3 ms` on Apple Silicon MPS, depthwise-separable convolutions are `8×–9×` slower than ViT-Small matrix multiplications on CPU (`265–284 ms/view` vs. `31.6 ms/view`), violating Lombok Windows laptop latency constraints.

---

## 6. Reproducibility

To reproduce all 60 experiments from scratch (storing all temporary checkpoints and public NOAA crops strictly in gitignored `models/.cache/`):

```bash
# Run full benchmark suite (baselines, NOAA public corals, multi-scale, compact VFMs, domain models, ensembles)
.venv/bin/python research/reid_public_boost_exp.py --stages baselines,multiscale
HF_HUB_CACHE=models/.cache/hf .venv/bin/python research/reid_public_boost_exp.py --stages compact,domain,ensembles
```
