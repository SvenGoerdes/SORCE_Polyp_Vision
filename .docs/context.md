# Project Context — SORCE NGO, Field Requirements & Big Berlin Hack 2026

> Concise domain, user, hardware, and hackathon context extracted from the discovery call with **Kara** (Founder, SORCE), Kara's written specification, and the **Big Berlin Hack 2026** brief.

---

## 1. Organization & Problem Statement

- **Partner NGO:** [SORCE](https://sorce.org/expeditions/) — small marine conservation non-profit running coral nurseries and artificial reef restoration sites in **Lombok, Indonesia** (e.g., House Reef, Gili Galeng, and a major upcoming **100 rope-nursery** expansion at **Sunken Dawa**).
- **Primary Bottleneck:** Divers can easily photograph corals during routine monthly maintenance dives, but manually measuring **thousands of coral fragment photos** in legacy tools (**CPCe** / **ImageJ**) and copying areas into multi-year Google Drive Excel spreadsheets does not scale with their small team.
- **In Scope vs. Out of Scope:**
  - **In scope:** Restoration monitoring photographs of individual nursery coral fragments (2D projected planar area $\text{cm}^2$, longitudinal growth rates, survival, and health condition).
  - **Out of scope (explicitly deferred):** BRUV fish survey videos (prohibitive upload volume + species ID difficulty) and UPT (*Underwater Photo Transect*) reef-wide quadrat substrate surveys (separate problem).

---

## 2. Field Workflow, Hardware & Operational Constraints

| Dimension | Reality at SORCE Field Station (Lombok) | Design Implication |
| :--- | :--- | :--- |
| **Field Hardware** | Basic **Windows office laptops** (e.g., ASUS PCs, CPU-only, no discrete GPU; no Macs due to repairability/soldered-SSD losses in Indonesia). | Core measurement pipeline must run **100% offline on Windows CPU** (ONNX Runtime) and bundle cleanly (e.g., Tauri v2 desktop app). *(Dev/experiments run on Sven's MacBook Pro M5 Pro, 48 GB RAM with MPS.)* |
| **Internet & Data Cost** | No unlimited fiber Wi-Fi; metered mobile data at **~250,000 IDR (~€14) per 30 GB**. | Offline-first default; any optional cloud call must compress images (`1024px`, `q=82` ≈ `87–89 KB/photo` → ~`85 MB` / **€0.04 per 1,000 photos**). |
| **Camera & Capture** | **Olympus TG-7** underwater cameras (SD card copied to laptop). Photos taken from the same marked side of hanging/fixed fragments with a visible scale reference (blue-ticked white slate, black mm-marked tank banger over white glove, or 15 cm grid slate). | Handle all 3 scale references + TG-7 `EXIF Orientation = 8` quirks automatically; support local folder batch import. |
| **Monitoring Cadence** | Baseline (`0 mo`) + **1, 3, 6, 9, 12 months** (scaling to **several thousand photos/year**). | Batch processing + longitudinal tracking by unique coral ID (`Nursery → Structure → Position/Slot`), supporting **replant cycles** when outplanted corals are replaced in the same slot. |
| **Data Ownership & Privacy** | SORCE owns the unpublished academic imagery for future papers; Kara approved using SORCE's name/logo in the hackathon pitch and selective cloud testing, but raw imagery must stay out of public repos. | Never commit `Data/` or `.env` to public GitHub; keep all raw data gitignored. |
| **Environmental Ethos** | Conservation non-profit conscious of AI energy/water footprint. | Favor compact, efficient local ONNX/SLM models over unnecessary giant cloud calls. |

---

## 3. Functional Requirements (From Kara's Written Spec)

1. **Automated Growth Measurement (Batch & Longitudinal):**
   - Identify/outline individual coral fragments, calibrate via the in-frame scale reference, compute 2D projected planar area ($\text{cm}^2$), match across monitoring dates via unique fragment IDs, and calculate growth changes/rates comparable to existing **ImageJ / CPCe** methodology.
   - Species is **already known** by SORCE when corals are planted on structures (metadata input, not required to auto-classify species).
2. **Offline Individual Coral Re-Identification & Smart Batch Import (New Nursery vs. Existing Nursery):**
   - Scientists can drop an unlabeled batch of new dive photos directly into the app:
     - **New nursery (no baseline yet):** Create a nursery and label initial baseline corals so the app builds its visual gallery.
     - **Existing nursery:** Dive date defaults automatically to **today** (with 1-click quick override for yesterday, `-2 days`, EXIF camera date, or calendar picker) and automatically matches new photos to existing coral IDs **100% offline on CPU** using the locked-in **`Single-89MB Winner-Lite`** engine (`DINOv2-S-reg4@336` + `<1 MB` per-nursery `CosineMetricHead` + foreground dense patch Chamfer + CSLS + batch-centered ISNet area prior + Hungarian 1-to-1 assignment; **55.3% Hungarian**, **66.0% Top-3**, **0.727 Open-Set AUROC**, `32.1 ms/view` CPU).
     - Presented via a side-by-side **Match Review UI** (previous-round thumbnail vs. new photo, Top-3 visual picker with swap helper, and "New Coral / Replant" flags); confirmed matches incrementally update the `<1 MB` nursery classifier in `<3s` on CPU.
3. **Multi-Label Coral Condition & Survival Monitoring:**
   - Support overlapping observations per fragment at each monitoring date:
     - `alive_healthy` · `dead` · `missing_or_dislodged` · `bleached` · `partially_bleached` · `diseased` · `damaged` · `partial_mortality` · `uncertain` (needs manual check)
   - Track nursery-wide disease/bleaching spikes (e.g., `0.5% → 10%` outbreak alert) and distinguish genuinely dead corals from missing/obscured fragments.
4. **Scientist-in-the-Loop Verification (Higher Priority Than 100% Automation):**
   - *"Ability to verify AI measurements and observations is more important than having everything completely automated; better to flag uncertain photos than guess wrong."*
   - Fast visual review UI with 1-click mask/ruler edits, manual review flags, and auditability for scientific publications.
5. **Structured Storage & Excel/CSV Export:**
   - Replace convoluted 7-year multi-sheet spreadsheets with a clean tabular database/dashboard filterable by **nursery, structure, species, site, and monitoring period** (preserving history when slots are replanted), with **1-click Excel (`.xlsx`) & CSV export** compatible with SORCE's existing analysis sheets.

---

## 4. Scientific Prior Art & Public Coral Datasets

- **FragSize** (*Cantillo Villa et al., Revista de Biología Tropical, Vol. 74 No. S1, 2026*): Open-source YOLOv8-seg workflow estimating 2D coral fragment planar area, validated against manual ImageJ via **Bland–Altman analyses** (we mirror this exact validation methodology in `metrics.py` & `viz.py`).
- **TagLab** (`taglab.isti.cnr.it`): Open-source AI-assisted segmentation and temporal comparison tool for larger coral orthomosaics/photogrammetry.
- **Public Coral Dataset Landscape (Verified Research):**
  - **Multi-month individual coral fragment Re-ID:** No public benchmark currently exists (making SORCE's longitudinal gallery + Hungarian Re-ID workflow novel). Closest proxy for viewpoint pretraining is `CoralVOS` (60k same-dive multi-viewpoint frames).
  - **Offline coral health / bleaching / disease (Phase 2 synergy):** `XL-SHAO/DINOv2-LoRA-coral-condition` (Indo-Pacific / Thailand, *Marine Pollution Bulletin 2026*) and `CoralScapes` (`Apache-2.0`) directly validate training a lightweight health head on the **exact same 88 MB `DINOv2-Small` backbone** we already ship for offline Re-ID (candidate for optional GCP L4/A100 GPU training when scaling beyond local MacBook Pro M5 Pro MPS compute).

---

## 5. Big Berlin Hack 2026 Constraints & Sponsor Alignment

- **Deadline:** Sunday, **Nov 29, 2026 at 14:00 CET** (Berlin).
- **Submission Deliverables:**
  - Public GitHub repository (`SvenGoerdes/SORCE_Polyp_Vision`) with clean commit history, comprehensive README, setup instructions, API/model docs, and **zero exposed API keys**.
  - 2-minute video demo (Loom or equivalent) with live walkthrough of key features (Stage 1 pre-selection → 8 finalist teams → 5-minute live pitch for €10,000 1st place).
- **Partner Technology Rule:** Use **≥ 4 partner technologies**, strictly where they genuinely help SORCE (zero forced sludge):
  1. **Google DeepMind — *Best use of Gemini*** (`$3,000 / $1,000 / $500` GCP credits): **`gemini-4-carbon`** (Tier 3 hackathon key) in live core path for opt-in low-bandwidth (`87 KB`) coral health diagnostics, universal ruler fallback, and #1 benchmark accuracy (`R² = 0.9921`, `4.11%` median APE).
  2. **Distil Labs — *Going Offline*** (`€2,500` track): Fine-tuned small local text model running 100% offline on field laptops for nursery anomaly triage, field-note structuring, and dive-team status briefs.
  3. **ClickHouse — *Best Build on ClickHouse*** (`$1,000` credits + `€500` gift card): Embedded in-process **`chDB`** (ClickHouse SQL over local Parquet snapshots, zero internet/server required) powering multi-year longitudinal growth, survival, and bleaching-spike analytics.
  4. **Aikido — *Most Secure Build*** (`€1,000`): Automated SAST & dependency security scan on the public repo (submit clean final Aikido report screenshot).
