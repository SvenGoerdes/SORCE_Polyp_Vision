#!/usr/bin/env python3
"""Build and validate the SORCE Polyp Vision seed dataset for Distil Labs CLI v0.43.0.

Generates:
  distil_labs/data/config.yaml
  distil_labs/data/job_description.json
  distil_labs/data/train.jsonl   (56 balanced examples: 38 coral_triage + 18 dive_brief)
  distil_labs/data/test.jsonl    (20 held-out examples: 14 coral_triage + 6 dive_brief)

All data are synthetic/anonymized measurement-schema records inspired by SORCE's
Lombok coral nursery domain patterns (no raw imagery or unpublished photo files).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

VALID_DECISIONS = {
    "accept",
    "flag_recheck",
    "urgent_dive_inspect",
    "replant_candidate",
    "recalibrate_ruler",
}
VALID_PRIORITIES = {"low", "medium", "high", "critical"}
VALID_CONDITIONS = {
    "alive_healthy",
    "dead",
    "missing_or_dislodged",
    "bleached",
    "partially_bleached",
    "diseased",
    "damaged",
    "partial_mortality",
    "uncertain",
}
VALID_RULER_TYPES = {"blue_slate", "tank_banger", "grid_slate", "unknown"}
VALID_ALERT_LEVELS = {"normal", "elevated", "critical"}
VALID_ACTION_PRIORITIES = {"high", "medium", "low"}

TASK_DESCRIPTION = """You are SORCE Coral Triage, an offline scientific assistant for SORCE coral restoration nurseries in Lombok, Indonesia. Given a JSON input with a "task" field ("coral_triage" or "dive_brief"), return STRICT compact JSON only (no markdown fences, no commentary).

TASK 1: "coral_triage" (per-coral longitudinal measurement review; field_note is optional and often empty "").
Output exact JSON keys:
{"decision": "accept"|"flag_recheck"|"urgent_dive_inspect"|"replant_candidate"|"recalibrate_ruler", "priority": "low"|"medium"|"high"|"critical", "conditions": [<subset of Kara's 9 tags>], "reason": "<1 crisp scientific sentence>"}

Allowed conditions (use ONLY tags from this list):
alive_healthy, dead, missing_or_dislodged, bleached, partially_bleached, diseased, damaged, partial_mortality, uncertain.

Decision rules (measurement-data-driven first, optional field_note enriches when present):
1. recalibrate_ruler:
   - Systematic calibration dip: coral drops strongly (growth_pct <= -20%) alongside a nursery-wide negative median drop (nursery_median_growth_pct <= -15%, within ~15 percentage points of median), especially with low/mid ruler_confidence (<0.85) or tilted/unknown scale -> priority "high", conditions ["uncertain"].
   - Isolated scale failure: ruler_confidence < 0.65 or ruler_type == "unknown" with implausible area shift (growth_pct <= -25% or >= +80%) and no physical mortality evidence -> priority "medium" (or "high" if ruler_confidence < 0.50), conditions ["uncertain"].
2. urgent_dive_inspect:
   - Genuine individual loss: growth_pct <= -25% or curr_area_cm2 == 0.0 while nursery_median_growth_pct >= -5%, ruler_confidence >= 0.80, is_duplicate is false, is_possible_new is false.
     * curr_area_cm2 == 0.0 -> priority "critical", conditions ["missing_or_dislodged"].
     * growth_pct <= -40% -> priority "critical", conditions ["partial_mortality", "damaged"] (or specific disease/bleached/dead tags if noted in field_note).
     * -40% < growth_pct <= -25% -> priority "high", conditions ["partial_mortality"] or ["damaged", "partial_mortality"].
   - Active disease (white/black band, necrosis, lesions) in field_note -> priority "critical", conditions include "diseased" (plus "partial_mortality" if area dropped).
   - Severe/full bleaching in field_note -> priority "high" (or "critical" if coupled with area loss), conditions include "bleached".
3. replant_candidate:
   - Mature healthy colony ready for outplanting: curr_area_cm2 >= 85.0, healthy growth (growth_pct >= 5%), ruler_confidence >= 0.80, reid_confidence >= 0.75, is_duplicate false, is_possible_new false, no disease/bleaching -> priority "low" (or "medium" if curr_area_cm2 >= 110.0), conditions ["alive_healthy"].
   - Confirmed dead/empty slot already verified for clearing and replanting (explicitly noted as dead skeleton/cleared for replant) -> priority "medium", conditions ["dead"] or ["missing_or_dislodged"].
4. flag_recheck:
   - Duplicate export (is_duplicate true) -> priority "medium", conditions ["uncertain"].
   - Low Re-ID confidence (reid_confidence < 0.65) or unverified possible new/replanted coral (is_possible_new true) -> priority "medium", conditions ["uncertain"].
   - Mild/ambiguous negative growth (-25% < growth_pct <= -10%) against stable/positive nursery growth, or implausible positive jump (growth_pct >= +80%) with good ruler -> priority "medium", conditions ["uncertain"].
   - Partial bleaching noted in field_note without severe tissue loss -> priority "medium", conditions ["partially_bleached"].
5. accept:
   - Healthy measurement or clean baseline: is_duplicate false, is_possible_new false, ruler_confidence >= 0.75, reid_confidence >= 0.65 (or null for baseline), -8% <= growth_pct < +75% (or null for baseline), curr_area_cm2 < 85.0, no stress/disease/bleaching -> priority "low", conditions ["alive_healthy"].

TASK 2: "dive_brief" (nursery analytics briefing from ClickHouse chDB summary).
Output exact JSON keys:
{"headline": "<1 crisp summary>", "alert_level": "normal"|"elevated"|"critical", "action_items": [{"priority": "high"|"medium"|"low", "slot_codes": ["..."], "action": "<dive team action>", "rationale": "<short why>"}], "summary": "<2-3 sentence scientific brief>"}

Alert level rules:
- critical: disease_pct >= 5.0 OR bleaching_pct >= 15.0 OR survival_pct < 75.0 OR severe mortality/storm outbreak anomalies.
- elevated: not critical, AND (5.0 <= bleaching_pct < 15.0 OR 0.5 < disease_pct < 5.0 OR 75.0 <= survival_pct < 88.0 OR systematic calibration dip anomaly OR mean_growth_cm2_mo < 0 OR >= 3 flagged_slots).
- normal: survival_pct >= 88.0, bleaching_pct < 5.0, disease_pct <= 0.5, mean_growth_cm2_mo > 0, no severe anomalies.
Action items must be 1-4 concise items citing ONLY slot_codes present in the input (or ["ALL"] for nursery-wide actions)."""

JUDGE_INSTRUCTIONS = """Output 'good' if the prediction satisfies ALL criteria below, otherwise output 'bad'.

1. Valid strict JSON with no markdown fences and exact top-level keys for the input task:
   - For coral_triage: decision, priority, conditions, reason.
   - For dive_brief: headline, alert_level, action_items, summary.
2. Exact enum & domain validity:
   - coral_triage: decision in {accept, flag_recheck, urgent_dive_inspect, replant_candidate, recalibrate_ruler}; priority in {low, medium, high, critical}; conditions is a non-empty list using ONLY Kara's 9 tags {alive_healthy, dead, missing_or_dislodged, bleached, partially_bleached, diseased, damaged, partial_mortality, uncertain}; reason is 1 concise scientific sentence citing the key measurement evidence.
   - dive_brief: alert_level in {normal, elevated, critical}; action_items is a non-empty list of 1-4 objects with priority in {high, medium, low}, slot_codes citing ONLY real slot codes from the input (or ["ALL"] for nursery-wide tasks), action, and rationale; summary is 2-3 crisp scientific sentences.
3. Decision / alert_level correctness:
   - For coral_triage, decision MUST match the measurement rules: systematic nursery-wide dips with low/mid ruler confidence -> recalibrate_ruler (NOT urgent_dive_inspect); genuine individual drops <= -25% against stable/growing nursery with high ruler confidence -> urgent_dive_inspect; duplicates or low Re-ID/unconfirmed new -> flag_recheck; large healthy >= 85 cm2 colonies -> replant_candidate; clean healthy measurements -> accept. Priority may differ by at most one adjacent level only on borderline cases, never critical vs low.
   - For dive_brief, alert_level MUST strictly match the thresholds (critical / elevated / normal) and action_items must address the actual anomalies and flagged_slots in the input without hallucinating slot codes."""

SYNTHGEN_INSTRUCTIONS = """Generate realistic, mathematically consistent SORCE coral nursery JSON input/output pairs for Lombok, Indonesia nurseries (House Reef, Gili Galeng, Sunken Dawa, Batu Bolong, Teluk Nara; structures like Rope-01..Rope-24, Table-A..Table-F, Frame-01..Frame-12; coral codes like A1..F12, R04-07, T2-B5).

Strict numerical rules:
- For coral_triage: whenever prev_area_cm2 is a positive float, compute growth_pct = round((curr_area_cm2 - prev_area_cm2) / prev_area_cm2 * 100, 1) EXACTLY! Never contradict prev_area_cm2, curr_area_cm2, and growth_pct.
- Keep field_note as empty string "" in roughly 65-70% of coral_triage examples so the student relies on quantitative measurements (growth_pct vs nursery_median_growth_pct, ruler_confidence, reid_confidence, is_possible_new, is_duplicate, curr_area_cm2). Only include short realistic diver notes (4-15 words) when the scenario calls for visual health/context cues.
- Use diverse realistic dates from 2025-05 to 2026-11 and realistic coral fragment areas (4 cm2 to 145 cm2).
- Never leak the decision name inside field_note or input text.
- For dive_brief: ensure active_fragments, survival_pct, mean_growth_cm2_mo, bleaching_pct, disease_pct, anomalies, top_growers, and flagged_slots are mutually consistent, and every slot_code in action_items comes verbatim from the input (or ["ALL"] for nursery-wide actions).
- Output must be compact valid JSON with no markdown fences."""

VALIDATION_INSTRUCTIONS = """Verify the generated example strictly and reject if ANY check fails:
1. Both user input and assistant output parse as valid JSON objects with all required keys for the declared task ("coral_triage" or "dive_brief").
2. For coral_triage: if prev_area_cm2 is a positive number, verify growth_pct is within 0.3 percentage points of ((curr_area_cm2 - prev_area_cm2) / prev_area_cm2) * 100. Verify ruler_type is in {blue_slate, tank_banger, grid_slate, unknown}, conditions only uses Kara's 9 allowed tags, and decision/priority strictly follow the rules (in particular: systematic negative nursery median + coral drop -> recalibrate_ruler; genuine individual drop <= -25% with nursery_median_growth_pct >= -5% and ruler_confidence >= 0.80 -> urgent_dive_inspect; is_duplicate true -> flag_recheck; unverified is_possible_new true or reid_confidence < 0.65 -> flag_recheck; healthy >= 85 cm2 -> replant_candidate).
3. For dive_brief: verify alert_level strictly follows the numeric thresholds (critical if disease_pct >= 5 or bleaching_pct >= 15 or survival_pct < 75; elevated if 5 <= bleaching_pct < 15 or 0.5 < disease_pct < 5 or 75 <= survival_pct < 88 or systematic calibration anomaly or negative growth or >= 3 flagged_slots; normal otherwise), and verify no hallucinated slot_codes appear in action_items."""


def make_triage(
    coral_code: str,
    dive_date: str,
    prev_area: float | None,
    curr_area: float,
    nursery_median: float | None,
    ruler_type: str,
    ruler_conf: float,
    reid_conf: float | None,
    is_possible_new: bool,
    is_duplicate: bool,
    field_note: str,
    decision: str,
    priority: str,
    conditions: list[str],
    reason: str,
) -> dict[str, Any]:
    growth_pct = (
        round((curr_area - prev_area) / prev_area * 100.0, 1)
        if prev_area is not None and prev_area > 0
        else None
    )
    inp = {
        "task": "coral_triage",
        "coral_code": coral_code,
        "dive_date": dive_date,
        "prev_area_cm2": prev_area,
        "curr_area_cm2": curr_area,
        "growth_pct": growth_pct,
        "nursery_median_growth_pct": nursery_median,
        "ruler_type": ruler_type,
        "ruler_confidence": ruler_conf,
        "reid_confidence": reid_conf,
        "is_possible_new": is_possible_new,
        "is_duplicate": is_duplicate,
        "field_note": field_note,
    }
    out = {
        "decision": decision,
        "priority": priority,
        "conditions": conditions,
        "reason": reason,
    }
    return {
        "messages": [
            {"role": "user", "content": json.dumps(inp, separators=(",", ":"))},
            {"role": "assistant", "content": json.dumps(out, separators=(",", ":"))},
        ]
    }


def make_brief(
    nursery_name: str,
    period: str,
    active_fragments: int,
    survival_pct: float,
    mean_growth_cm2_mo: float,
    bleaching_pct: float,
    disease_pct: float,
    anomalies: list[str],
    top_growers: list[str],
    flagged_slots: list[str],
    headline: str,
    alert_level: str,
    action_items: list[dict[str, Any]],
    summary: str,
) -> dict[str, Any]:
    inp = {
        "task": "dive_brief",
        "nursery_name": nursery_name,
        "period": period,
        "active_fragments": active_fragments,
        "survival_pct": survival_pct,
        "mean_growth_cm2_mo": mean_growth_cm2_mo,
        "bleaching_pct": bleaching_pct,
        "disease_pct": disease_pct,
        "anomalies": anomalies,
        "top_growers": top_growers,
        "flagged_slots": flagged_slots,
    }
    out = {
        "headline": headline,
        "alert_level": alert_level,
        "action_items": action_items,
        "summary": summary,
    }
    return {
        "messages": [
            {"role": "user", "content": json.dumps(inp, separators=(",", ":"))},
            {"role": "assistant", "content": json.dumps(out, separators=(",", ":"))},
        ]
    }


def build_train_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # =========================================================================
    # CORAL TRIAGE — ACCEPT (8 examples, 6 with empty field_note)
    # =========================================================================
    rows.extend(
        [
            make_triage(
                "A2", "2025-07-18", 22.4, 26.9, 17.5, "blue_slate", 0.97, 0.92,
                False, False, "",
                "accept", "low", ["alive_healthy"],
                "Fragment A2 grew +20.1% in line with the +17.5% nursery median under high ruler (0.97) and Re-ID (0.92) confidence."
            ),
            make_triage(
                "B5", "2025-11-12", 41.0, 48.8, 16.0, "tank_banger", 0.94, 0.88,
                False, False, "",
                "accept", "low", ["alive_healthy"],
                "Consistent +19.0% planar area gain tracks nursery median (+16.0%) with reliable tank_banger calibration and strong identity match."
            ),
            make_triage(
                "C1", "2026-03-08", 55.2, 66.8, 19.4, "grid_slate", 0.96, 0.84,
                False, False, "",
                "accept", "low", ["alive_healthy"],
                "Healthy +21.0% expansion matches the +19.4% nursery median on a high-confidence grid_slate frame."
            ),
            make_triage(
                "D4", "2025-05-15", None, 18.6, None, "blue_slate", 0.95, None,
                False, False, "",
                "accept", "low", ["alive_healthy"],
                "Clean baseline measurement (18.6 cm2) with high blue_slate calibration confidence (0.95) and no anomaly flags."
            ),
            make_triage(
                "E3", "2026-01-22", 34.5, 33.1, 4.2, "tank_banger", 0.91, 0.86,
                False, False, "",
                "accept", "low", ["alive_healthy"],
                "Minor -4.1% apparent area variance lies within normal 2D projection tolerance and high calibration confidence."
            ),
            make_triage(
                "F6", "2026-06-14", 62.0, 74.4, 18.2, "grid_slate", 0.89, 0.79,
                False, False, "",
                "accept", "low", ["alive_healthy"],
                "Steady +20.0% growth to 74.4 cm2 aligns with the nursery median and remains below the outplant size threshold."
            ),
            make_triage(
                "R03-08", "2026-04-10", 29.8, 36.1, 18.8, "blue_slate", 0.93, 0.90,
                False, False, "vibrant purple tips, good polyp extension",
                "accept", "low", ["alive_healthy"],
                "Strong +21.1% growth corroborated by high ruler/Re-ID confidence and healthy polyp extension note."
            ),
            make_triage(
                "T1-A6", "2025-08-05", 14.2, 18.9, 28.0, "grid_slate", 0.82, 0.74,
                False, False, "fast juvenile branching, clear frame",
                "accept", "low", ["alive_healthy"],
                "Rapid juvenile +33.1% growth matches the +28.0% nursery median with acceptable ruler and Re-ID confidence."
            ),
        ]
    )

    # =========================================================================
    # CORAL TRIAGE — RECALIBRATE_RULER (8 examples: systematic dips + isolated scale)
    # =========================================================================
    rows.extend(
        [
            make_triage(
                "B3", "2025-09-16", 44.0, 28.6, -31.4, "blue_slate", 0.72, 0.89,
                False, False, "",
                "recalibrate_ruler", "high", ["uncertain"],
                "The -35.0% area drop tracks the -31.4% nursery-wide median drop with moderate ruler confidence (0.72), indicating a systematic scale calibration offset."
            ),
            make_triage(
                "C4", "2025-09-16", 31.8, 21.0, -31.4, "tank_banger", 0.68, 0.85,
                False, False, "",
                "recalibrate_ruler", "high", ["uncertain"],
                "Fragment C4 dropped -34.0% alongside a -31.4% nursery median contraction and 0.68 ruler confidence, pointing to a batch-wide calibration error."
            ),
            make_triage(
                "E1", "2025-09-17", 52.5, 36.8, -28.0, "grid_slate", 0.81, 0.91,
                False, False, "",
                "recalibrate_ruler", "high", ["uncertain"],
                "A -29.9% decrease mirroring the -28.0% nursery median drop reflects systematic scale underestimation rather than individual coral mortality."
            ),
            make_triage(
                "A7", "2026-02-11", 38.0, 27.4, -24.5, "blue_slate", 0.61, 0.84,
                False, False, "slate held behind coral plane",
                "recalibrate_ruler", "high", ["uncertain"],
                "The -27.9% drop aligns with the -24.5% nursery median dip and low ruler confidence (0.61) caused by background slate parallax."
            ),
            make_triage(
                "D2", "2025-11-14", 27.6, 17.9, 14.5, "tank_banger", 0.42, 0.87,
                False, False, "",
                "recalibrate_ruler", "high", ["uncertain"],
                "Very low tank_banger ruler confidence (0.42) invalidates the apparent -35.1% drop against a growing nursery; manual 2-point recalibration is required."
            ),
            make_triage(
                "F4", "2026-03-09", 24.0, 48.5, 12.1, "unknown", 0.35, 0.82,
                False, False, "",
                "recalibrate_ruler", "high", ["uncertain"],
                "Unrecognized scale reference (ruler_confidence 0.35) produced an implausible +102.1% area spike requiring manual scale calibration."
            ),
            make_triage(
                "R07-02", "2026-05-04", 35.0, 23.8, 11.4, "blue_slate", 0.58, 0.88,
                False, False, "algae covering tick marks on slate",
                "recalibrate_ruler", "medium", ["uncertain"],
                "Low blue_slate confidence (0.58) from fouled tick marks likely drove the -32.0% area discrepancy and needs manual scale override."
            ),
            make_triage(
                "T3-C2", "2025-09-16", 60.0, 41.4, -32.5, "blue_slate", 0.76, 0.90,
                False, False, "",
                "recalibrate_ruler", "high", ["uncertain"],
                "The -31.0% shrinkage closely tracks the -32.5% nursery median anomaly, strongly indicating a systematic September scale bias."
            ),
        ]
    )

    # =========================================================================
    # CORAL TRIAGE — URGENT_DIVE_INSPECT (8 examples: genuine drops, missing, disease, bleach)
    # =========================================================================
    rows.extend(
        [
            make_triage(
                "B6", "2025-11-15", 46.2, 25.4, 15.3, "blue_slate", 0.95, 0.91,
                False, False, "",
                "urgent_dive_inspect", "critical", ["partial_mortality", "damaged"],
                "Severe -45.0% individual area loss while the nursery grew +15.3% under high ruler (0.95) and Re-ID (0.91) confidence indicates acute breakage or tissue mortality."
            ),
            make_triage(
                "C5", "2026-03-11", 39.4, 0.0, 14.8, "grid_slate", 0.96, 0.88,
                False, False, "",
                "urgent_dive_inspect", "critical", ["missing_or_dislodged"],
                "Complete loss to 0.0 cm2 (-100.0%) on a high-confidence grid_slate frame while the nursery grew +14.8% indicates the fragment is missing or dislodged."
            ),
            make_triage(
                "D6", "2026-01-19", 51.0, 34.7, 9.6, "tank_banger", 0.93, 0.87,
                False, False, "",
                "urgent_dive_inspect", "high", ["partial_mortality", "damaged"],
                "Substantial -32.0% isolated shrinkage against +9.6% nursery growth with 0.93 ruler confidence warrants urgent dive inspection for damage or mortality."
            ),
            make_triage(
                "E4", "2025-11-15", 33.0, 16.5, 11.2, "blue_slate", 0.94, 0.85,
                False, False, "",
                "urgent_dive_inspect", "critical", ["partial_mortality", "damaged"],
                "A -50.0% individual area collapse against positive nursery growth (+11.2%) and verified calibration (0.94) signals critical fragment loss."
            ),
            make_triage(
                "A5", "2026-04-22", 42.5, 39.8, 12.0, "blue_slate", 0.95, 0.92,
                False, False, "white band lesion spreading from base",
                "urgent_dive_inspect", "critical", ["diseased"],
                "Active white band disease reported at the fragment base requires immediate dive quarantine/intervention before spreading across the rope."
            ),
            make_triage(
                "F1", "2026-04-22", 36.8, 25.0, 10.5, "grid_slate", 0.91, 0.86,
                False, False, "tissue sloughing and black band edge",
                "urgent_dive_inspect", "critical", ["diseased", "partial_mortality"],
                "Confirmed -32.1% area loss coupled with active tissue sloughing and black band progression demands critical disease response."
            ),
            make_triage(
                "R09-05", "2026-02-28", 48.0, 46.2, 6.4, "tank_banger", 0.92, 0.89,
                False, False, "colony stark white, fully bleached",
                "urgent_dive_inspect", "high", ["bleached"],
                "Full bleaching observed on an accurately calibrated fragment requires high-priority dive monitoring for thermal stress recovery or mortality."
            ),
            make_triage(
                "T2-D1", "2026-06-02", 29.0, 20.6, 13.5, "grid_slate", 0.89, 0.84,
                False, False, "",
                "urgent_dive_inspect", "high", ["partial_mortality"],
                "Isolated -29.0% contraction while the nursery grew +13.5% under strong ruler confidence (0.89) indicates genuine partial mortality."
            ),
        ]
    )

    # =========================================================================
    # CORAL TRIAGE — REPLANT_CANDIDATE (6 examples)
    # =========================================================================
    rows.extend(
        [
            make_triage(
                "A1", "2026-03-10", 81.2, 96.4, 17.0, "grid_slate", 0.96, 0.93,
                False, False, "",
                "replant_candidate", "low", ["alive_healthy"],
                "Healthy +18.7% growth brought colony A1 to 96.4 cm2 with high confidence, making it ready for reef outplanting and slot replanting."
            ),
            make_triage(
                "B1", "2026-05-18", 98.5, 118.2, 16.4, "blue_slate", 0.95, 0.90,
                False, False, "",
                "replant_candidate", "medium", ["alive_healthy"],
                "Large healthy colony (118.2 cm2, +20.0% growth) exceeds 110 cm2 overcrowding threshold and should be scheduled for outplanting soon."
            ),
            make_triage(
                "C6", "2026-07-04", 76.0, 88.9, 15.1, "tank_banger", 0.91, 0.87,
                False, False, "",
                "replant_candidate", "low", ["alive_healthy"],
                "Sustained +17.0% growth reached 88.9 cm2 on a verified frame, qualifying C6 as a healthy outplant and slot-replant candidate."
            ),
            make_triage(
                "E6", "2026-08-12", 104.0, 125.8, 19.2, "grid_slate", 0.94, 0.91,
                False, False, "dense branching, touching neighbor line",
                "replant_candidate", "medium", ["alive_healthy"],
                "Vigorous 125.8 cm2 colony (+21.0% growth) is beginning to crowd adjacent lines and should be prioritized for reef outplanting."
            ),
            make_triage(
                "D5", "2026-04-14", 21.0, 0.0, 14.0, "blue_slate", 0.92, 0.85,
                False, False, "confirmed old empty clip cleared for replant",
                "replant_candidate", "medium", ["missing_or_dislodged"],
                "Confirmed empty nursery slot (0.0 cm2) previously cleared is ready to receive a new replant fragment on the next dive."
            ),
            make_triage(
                "R11-04", "2026-05-20", 34.0, 32.5, 11.8, "tank_banger", 0.90, 0.86,
                False, False, "verified 100% dead algae-covered skeleton ready to clear",
                "replant_candidate", "medium", ["dead"],
                "Verified dead algae-covered skeleton in slot R11-04 should be removed and replaced with a fresh fragment."
            ),
        ]
    )

    # =========================================================================
    # CORAL TRIAGE — FLAG_RECHECK (8 examples: duplicates, low Re-ID, possible_new, mild drop, outlier, partial bleach)
    # =========================================================================
    rows.extend(
        [
            make_triage(
                "B2", "2025-11-12", 34.8, 34.8, 15.2, "blue_slate", 0.95, 0.99,
                False, True, "",
                "flag_recheck", "medium", ["uncertain"],
                "Exact MD5 duplicate export (is_duplicate=true, 0.0% change) must be verified by a scientist before inclusion in longitudinal totals."
            ),
            make_triage(
                "C3", "2025-11-12", 29.4, 29.4, 15.2, "tank_banger", 0.93, 0.98,
                False, True, "same filename as September folder",
                "flag_recheck", "medium", ["uncertain"],
                "Flagged duplicate photo export matching an earlier round requires manual confirmation to avoid double-counting September data."
            ),
            make_triage(
                "D3", "2026-03-10", 68.0, 16.4, 15.8, "grid_slate", 0.92, 0.34,
                True, False, "",
                "flag_recheck", "medium", ["uncertain"],
                "Unconfirmed open-set flag (is_possible_new=true) with very low Re-ID confidence (0.34) and sharp size drop suggests a possible replant cycle or slot swap needing manual match review."
            ),
            make_triage(
                "E2", "2026-01-20", 37.2, 41.6, 12.4, "blue_slate", 0.91, 0.51,
                False, False, "",
                "flag_recheck", "medium", ["uncertain"],
                "Low Re-ID confidence (0.51) despite plausible +11.8% growth requires human visual match confirmation in the review workbench."
            ),
            make_triage(
                "F3", "2026-06-15", 40.0, 32.8, 13.0, "grid_slate", 0.90, 0.84,
                False, False, "",
                "flag_recheck", "medium", ["uncertain"],
                "Moderate -18.0% area decrease against +13.0% nursery growth is ambiguous between viewing-angle shift and early damage and needs manual mask check."
            ),
            make_triage(
                "A6", "2026-02-14", 22.0, 42.9, 14.5, "blue_slate", 0.88, 0.81,
                False, False, "",
                "flag_recheck", "medium", ["uncertain"],
                "Implausible +95.0% single-round area jump with normal ruler confidence (0.88) indicates possible mask bleed or colony mis-assignment."
            ),
            make_triage(
                "R05-11", "2026-03-29", 45.0, 47.2, 8.2, "tank_banger", 0.92, 0.87,
                False, False, "pale branch tips on upper side, tissue intact",
                "flag_recheck", "medium", ["partially_bleached"],
                "Early partial bleaching on upper branch tips without area loss (+4.9%) should be logged and rechecked on the next monitoring round."
            ),
            make_triage(
                "T4-B4", "2026-05-09", 19.5, 22.8, 15.0, "blue_slate", 0.87, 0.58,
                True, False, "",
                "flag_recheck", "medium", ["uncertain"],
                "Both is_possible_new=true and sub-threshold Re-ID confidence (0.58) require scientist confirmation before assigning to slot T4-B4."
            ),
        ]
    )

    # =========================================================================
    # DIVE BRIEF — NORMAL (6 examples)
    # =========================================================================
    rows.extend(
        [
            make_brief(
                "House Reef Rope-01", "2025-11 to 2026-03", 52, 96.2, 4.8, 1.9, 0.0,
                [], ["A1 (+26.4%)", "B4 (+23.1%)", "C2 (+21.0%)"], [],
                "House Reef Rope-01 thriving with 96.2% survival and steady +4.8 cm2/mo growth",
                "normal",
                [
                    {
                        "priority": "low",
                        "slot_codes": ["A1", "B4", "C2"],
                        "action": "Assess top-growing colonies for next outplant batch",
                        "rationale": "Strong sustained growth (>21%) indicates maturity approaching reef-outplant readiness."
                    }
                ],
                "House Reef Rope-01 recorded 96.2% survival across 52 active fragments with healthy +4.8 cm2/mo mean growth and zero disease. Bleaching remains negligible at 1.9% with no calibration or mortality anomalies detected. Routine monitoring cadence can continue while evaluating top growers A1, B4, and C2 for outplanting."
            ),
            make_brief(
                "Gili Galeng Table-A", "2026-01 to 2026-04", 36, 94.4, 3.9, 0.0, 0.0,
                [], ["T1-A2 (+22.5%)", "T1-B6 (+19.8%)"], ["T1-C4"],
                "Gili Galeng Table-A healthy (94.4% survival, 0% bleaching/disease) with one routine check",
                "normal",
                [
                    {
                        "priority": "low",
                        "slot_codes": ["T1-C4"],
                        "action": "Verify slot T1-C4 identity and mask during routine dive",
                        "rationale": "Single flagged slot in an otherwise clean nursery."
                    },
                    {
                        "priority": "low",
                        "slot_codes": ["T1-A2", "T1-B6"],
                        "action": "Tag leading growers as upcoming outplant candidates",
                        "rationale": "Consistent +20% expansion demonstrates strong site adaptation."
                    }
                ],
                "Gili Galeng Table-A maintained 94.4% survival across 36 active fragments with +3.9 cm2/mo mean growth and zero bleaching or disease. Only one slot (T1-C4) is flagged for routine verification, and top performers T1-A2 and T1-B6 are growing rapidly."
            ),
            make_brief(
                "Sunken Dawa Rope-08", "2026-03 to 2026-06", 60, 91.7, 5.2, 3.3, 0.0,
                [], ["R08-03 (+29.0%)", "R08-14 (+25.6%)", "R08-22 (+24.1%)"], ["R08-09", "R08-17"],
                "Sunken Dawa Rope-08 performing strongly (+5.2 cm2/mo) with minor routine follow-ups",
                "normal",
                [
                    {
                        "priority": "low",
                        "slot_codes": ["R08-09", "R08-17"],
                        "action": "Recheck flagged photos and confirm Re-ID tags",
                        "rationale": "Two isolated flagged slots need verification without indicating a nursery-wide issue."
                    },
                    {
                        "priority": "low",
                        "slot_codes": ["R08-03", "R08-14", "R08-22"],
                        "action": "Check spacing on leading growers during next maintenance dive",
                        "rationale": "Fast +24% to +29% growth may soon require outplanting."
                    }
                ],
                "Sunken Dawa Rope-08 shows robust health with 91.7% survival across 60 active fragments, +5.2 cm2/mo mean growth, 0% disease, and low 3.3% bleaching. Aside from two flagged slots (R08-09, R08-17) needing routine review, nursery trajectory is firmly on track."
            ),
            make_brief(
                "Batu Bolong Frame-02", "2025-05 to 2025-07", 28, 92.9, 3.4, 0.0, 0.0,
                [], ["F2-A1 (+18.2%)", "F2-C3 (+16.7%)"], [],
                "Batu Bolong Frame-02 stable post-baseline with 92.9% survival and zero stress",
                "normal",
                [
                    {
                        "priority": "low",
                        "slot_codes": ["ALL"],
                        "action": "Maintain standard 2-month photographic monitoring schedule",
                        "rationale": "Zero anomalies, zero disease, and zero bleaching across all 28 fragments."
                    }
                ],
                "Batu Bolong Frame-02 achieved 92.9% early survival across 28 active fragments with +3.4 cm2/mo growth and no bleaching, disease, or calibration anomalies. Fragments F2-A1 and F2-C3 lead early expansion."
            ),
            make_brief(
                "House Reef Table-C", "2026-04 to 2026-07", 44, 89.5, 4.1, 4.5, 0.0,
                [], ["C1 (+20.4%)", "C9 (+18.9%)"], ["C4"],
                "House Reef Table-C within normal bounds (89.5% survival, 4.5% mild bleaching)",
                "normal",
                [
                    {
                        "priority": "low",
                        "slot_codes": ["C4"],
                        "action": "Inspect flagged slot C4 for mild paling or mask shift",
                        "rationale": "Bleaching is just under the 5% threshold and C4 is the sole flagged slot."
                    }
                ],
                "House Reef Table-C remains within normal operating thresholds at 89.5% survival, +4.1 cm2/mo growth, and 0% disease across 44 fragments. Mild bleaching (4.5%) warrants routine observation on the next dive alongside a quick check of slot C4."
            ),
            make_brief(
                "Sunken Dawa Rope-15", "2026-02 to 2026-05", 50, 98.0, 6.1, 0.0, 0.5,
                [], ["R15-01 (+31.2%)", "R15-06 (+27.8%)", "R15-19 (+25.0%)"], ["R15-12"],
                "Sunken Dawa Rope-15 excelling at 98.0% survival and +6.1 cm2/mo growth",
                "normal",
                [
                    {
                        "priority": "low",
                        "slot_codes": ["R15-12"],
                        "action": "Inspect single flagged fragment R15-12 for minor lesion check",
                        "rationale": "Trace 0.5% disease signal is isolated to one slot and should be confirmed."
                    },
                    {
                        "priority": "low",
                        "slot_codes": ["R15-01", "R15-06", "R15-19"],
                        "action": "Schedule top growers for outplant sizing review",
                        "rationale": "Leading fragments exceeded +25% growth over the quarter."
                    }
                ],
                "Sunken Dawa Rope-15 is among the highest-performing structures at 98.0% survival and +6.1 cm2/mo mean growth across 50 fragments with 0% bleaching. One trace flagged slot (R15-12) accounts for the 0.5% disease reading and should be verified on the next routine dive."
            ),
        ]
    )

    # =========================================================================
    # DIVE BRIEF — ELEVATED (6 examples: calibration dip, moderate bleach, early disease, flagged slots, slow/neg growth)
    # =========================================================================
    rows.extend(
        [
            make_brief(
                "House Reef Rope-02", "2025-07 to 2025-09", 46, 93.5, -5.8, 2.2, 0.0,
                ["Sep-2025 systematic scale dip (-31.4% median across 14 slots, mid ruler confidence)"],
                ["A3 (+4.2%)"], ["B1", "B3", "C4", "E1"],
                "Elevated calibration alert: House Reef Rope-02 shows systematic -31.4% September scale dip",
                "elevated",
                [
                    {
                        "priority": "high",
                        "slot_codes": ["ALL"],
                        "action": "Audit and recalibrate September 2025 scale measurements with 2-point ruler tool",
                        "rationale": "Uniform -31.4% median drop across 14 slots with high survival (93.5%) indicates scale bias rather than coral mortality."
                    },
                    {
                        "priority": "medium",
                        "slot_codes": ["B1", "B3", "C4", "E1"],
                        "action": "Spot-check flagged fragments against November follow-up photos",
                        "rationale": "Confirm true physical area trajectory once scale offset is corrected."
                    }
                ],
                "House Reef Rope-02 shows an apparent -5.8 cm2/mo decline driven by a systematic -31.4% September scale calibration anomaly across 14 slots, while true survival remains high (93.5%) with minimal bleaching (2.2%) and zero disease. Scientists should recalibrate the September frames offline before treating the dip as biological loss."
            ),
            make_brief(
                "Gili Galeng Rope-05", "2026-01 to 2026-04", 42, 88.1, 2.1, 11.9, 0.0,
                ["Bleaching increased from 2.4% to 11.9% during warm-water pulse"],
                ["B2 (+15.4%)", "D1 (+13.2%)"], ["A4", "C3", "E2", "F1"],
                "Elevated thermal stress: bleaching rose to 11.9% on Gili Galeng Rope-05",
                "elevated",
                [
                    {
                        "priority": "high",
                        "slot_codes": ["A4", "C3", "E2", "F1"],
                        "action": "Inspect bleached slots and record recovery vs tissue loss within 7 days",
                        "rationale": "Bleaching jumped from 2.4% to 11.9% and growth slowed to +2.1 cm2/mo."
                    },
                    {
                        "priority": "medium",
                        "slot_codes": ["ALL"],
                        "action": "Log water temperature and avoid pruning or outplanting stress",
                        "rationale": "Handling thermally stressed fragments elevates secondary mortality risk."
                    }
                ],
                "Gili Galeng Rope-05 entered an elevated alert state as bleaching climbed to 11.9% across 42 fragments and mean growth slowed to +2.1 cm2/mo, though survival remains 88.1% with zero disease. Divers should monitor flagged slots A4, C3, E2, and F1 closely and defer non-essential handling until temperatures cool."
            ),
            make_brief(
                "Sunken Dawa Rope-12", "2026-03 to 2026-06", 54, 85.2, 3.1, 3.7, 3.7,
                ["Two localized white-band cases on upper line (R12-04, R12-09)"],
                ["R12-18 (+21.4%)", "R12-25 (+19.0%)"], ["R12-04", "R12-09", "R12-15"],
                "Elevated disease watch: 3.7% early white-band incidence on Sunken Dawa Rope-12",
                "elevated",
                [
                    {
                        "priority": "high",
                        "slot_codes": ["R12-04", "R12-09"],
                        "action": "Perform targeted dive inspection and isolate or treat white-band lesions",
                        "rationale": "Early intervention at 3.7% disease prevents progression to a nursery-wide outbreak."
                    },
                    {
                        "priority": "medium",
                        "slot_codes": ["R12-15"],
                        "action": "Verify neighboring flagged slot R12-15 for early tissue paling",
                        "rationale": "Adjacent fragments are highest risk for localized pathogen spread."
                    }
                ],
                "Sunken Dawa Rope-12 is at elevated risk with 3.7% disease incidence (two localized white-band cases at R12-04 and R12-09) and 85.2% survival across 54 active fragments. Prompt dive inspection and containment of affected slots are recommended to prevent a critical outbreak."
            ),
            make_brief(
                "Teluk Nara Table-B", "2025-11 to 2026-02", 38, 81.6, 1.8, 5.3, 0.0,
                ["4 MD5 duplicate photos detected from prior round", "B6 individual drop -38.5% (ruler_conf=0.94)"],
                ["A2 (+16.1%)", "C5 (+14.0%)"], ["B2", "B6", "C3", "D4"],
                "Elevated alert on Teluk Nara Table-B: 81.6% survival, duplicate exports, and slot B6 loss",
                "elevated",
                [
                    {
                        "priority": "high",
                        "slot_codes": ["B6"],
                        "action": "Dive-inspect slot B6 for breakage or partial mortality",
                        "rationale": "High-confidence -38.5% individual drop contrasts with positive nursery growth."
                    },
                    {
                        "priority": "medium",
                        "slot_codes": ["B2", "C3", "D4"],
                        "action": "Resolve MD5 duplicate exports and verify slot assignments in review UI",
                        "rationale": "Duplicate files distort longitudinal growth totals if left unreviewed."
                    }
                ],
                "Teluk Nara Table-B shows elevated concern with survival slipping to 81.6%, mild bleaching at 5.3%, four duplicate photo exports, and a verified -38.5% individual drop on slot B6. Divers should inspect B6 while data reviewers deduplicate and verify flagged slots B2, C3, and D4."
            ),
            make_brief(
                "House Reef Rope-04", "2026-02 to 2026-05", 40, 90.0, 2.9, 7.5, 1.5,
                ["Increased algae fouling noted on mid-rope section"],
                ["A1 (+19.5%)", "D5 (+17.2%)"], ["B3", "B4", "C2", "C5"],
                "Elevated alert: House Reef Rope-04 shows 7.5% bleaching, 1.5% disease, and 4 flagged slots",
                "elevated",
                [
                    {
                        "priority": "high",
                        "slot_codes": ["B3", "B4", "C2", "C5"],
                        "action": "Scrub fouled rope section and inspect flagged slots for disease or bleaching",
                        "rationale": "Algae fouling coincides with 7.5% bleaching and early 1.5% disease."
                    }
                ],
                "House Reef Rope-04 holds 90.0% survival across 40 fragments but triggered an elevated alert due to 7.5% bleaching, 1.5% early disease, and four flagged mid-rope slots (B3, B4, C2, C5). Routine line cleaning and targeted health inspection are advised on the next dive."
            ),
            make_brief(
                "Gili Galeng Frame-03", "2026-05 to 2026-08", 32, 84.4, -0.6, 6.2, 0.0,
                ["Net negative mean growth (-0.6 cm2/mo) with 3 individual partial-loss fragments"],
                ["F3-02 (+12.4%)"], ["F3-05", "F3-08", "F3-11"],
                "Elevated growth stall on Gili Galeng Frame-03 (-0.6 cm2/mo, 84.4% survival)",
                "elevated",
                [
                    {
                        "priority": "high",
                        "slot_codes": ["F3-05", "F3-08", "F3-11"],
                        "action": "Inspect shrinking fragments for corallivores, sediment burial, or breakage",
                        "rationale": "Three confirmed shrinkage cases pulled nursery mean growth negative (-0.6 cm2/mo)."
                    },
                    {
                        "priority": "medium",
                        "slot_codes": ["ALL"],
                        "action": "Check frame anchoring and turbidity conditions",
                        "rationale": "Survival dropped to 84.4% alongside 6.2% bleaching."
                    }
                ],
                "Gili Galeng Frame-03 recorded negative mean growth (-0.6 cm2/mo), 84.4% survival, and 6.2% bleaching across 32 fragments with three individual partial-loss cases. Divers should inspect F3-05, F3-08, and F3-11 for predation or abrasion and verify frame stability."
            ),
        ]
    )

    # =========================================================================
    # DIVE BRIEF — CRITICAL (6 examples: disease outbreak, severe bleaching, storm/low survival)
    # =========================================================================
    rows.extend(
        [
            make_brief(
                "House Reef Rope-03", "2026-03 to 2026-05", 45, 77.8, 0.8, 6.7, 11.1,
                ["Disease spike from 0.5% to 11.1% (white syndrome cluster on slots C1-C5)"],
                ["A2 (+14.1%)"], ["C1", "C2", "C3", "C4", "C5"],
                "CRITICAL disease outbreak: 11.1% white syndrome surge on House Reef Rope-03",
                "critical",
                [
                    {
                        "priority": "high",
                        "slot_codes": ["C1", "C2", "C3", "C4", "C5"],
                        "action": "Dispatch emergency dive team to quarantine or remove diseased fragments",
                        "rationale": "Disease jumped from 0.5% to 11.1% in a contiguous cluster, threatening the entire rope."
                    },
                    {
                        "priority": "high",
                        "slot_codes": ["ALL"],
                        "action": "Sanitize tools between structures and audit neighboring ropes",
                        "rationale": "Prevents cross-nursery transmission during emergency intervention."
                    }
                ],
                "House Reef Rope-03 is in critical alert after disease surged from 0.5% to 11.1% across 45 fragments, concentrated in slots C1 through C5 with survival falling to 77.8%. Immediate dive quarantine, removal of heavily necrotic tissue, and biosecure monitoring of adjacent lines are required."
            ),
            make_brief(
                "Sunken Dawa Rope-02", "2026-01 to 2026-03", 58, 79.3, -1.4, 24.1, 1.7,
                ["Severe thermal bleaching event: 24.1% fragments bleached across upper 3m"],
                ["R02-44 (+11.2%)"], ["R02-01", "R02-03", "R02-06", "R02-08", "R02-11"],
                "CRITICAL bleaching event: 24.1% of Sunken Dawa Rope-02 bleached with negative growth",
                "critical",
                [
                    {
                        "priority": "high",
                        "slot_codes": ["ALL"],
                        "action": "Lower rope depth if mooring permits and suspend all fragmentation/outplanting",
                        "rationale": "24.1% bleaching in shallow upper 3m indicates acute thermal irradiance stress."
                    },
                    {
                        "priority": "high",
                        "slot_codes": ["R02-01", "R02-03", "R02-06", "R02-08", "R02-11"],
                        "action": "Monitor severely bleached upper slots weekly for secondary disease or mortality",
                        "rationale": "Mean growth turned negative (-1.4 cm2/mo) and early 1.7% disease is emerging."
                    }
                ],
                "Sunken Dawa Rope-02 reached critical alert with 24.1% bleaching, negative mean growth (-1.4 cm2/mo), and declining survival (79.3%) across 58 fragments. Immediate thermal mitigation (increasing rope depth where feasible) and weekly dive monitoring of upper-line slots are essential."
            ),
            make_brief(
                "Gili Galeng Rope-07", "2025-12 to 2026-02", 34, 64.7, -3.2, 5.9, 0.0,
                ["Monsoon swell snapped lower anchor line; 12 fragments dislodged or fractured"],
                ["A1 (+13.5%)"], ["D1", "D2", "D4", "E1", "E3", "F2"],
                "CRITICAL structural damage: survival plunged to 64.7% on Gili Galeng Rope-07 after swell",
                "critical",
                [
                    {
                        "priority": "high",
                        "slot_codes": ["ALL"],
                        "action": "Repair snapped lower anchor line and re-tension nursery rope immediately",
                        "rationale": "Unsecured mooring caused severe abrasion and loss of 12 fragments."
                    },
                    {
                        "priority": "high",
                        "slot_codes": ["D1", "D2", "D4", "E1", "E3", "F2"],
                        "action": "Salvage viable fractured branches and log empty slots for replanting",
                        "rationale": "Immediate reattachment can recover dislodged fragments before burial."
                    }
                ],
                "Gili Galeng Rope-07 suffered critical storm loss with survival dropping to 64.7% and mean growth at -3.2 cm2/mo across 34 remaining fragments after monsoon swell snapped the lower anchor. Emergency mooring repair and fragment salvage across slots D1–F2 are top priority."
            ),
            make_brief(
                "Batu Bolong Table-D", "2026-04 to 2026-06", 40, 72.5, -2.1, 17.5, 7.5,
                ["Compound bleaching (17.5%) and black-band disease (7.5%) driving rapid mortality"],
                ["D-09 (+8.4%)"], ["D-02", "D-05", "D-11", "D-14"],
                "CRITICAL compound emergency: 17.5% bleaching, 7.5% disease, and 72.5% survival on Batu Bolong Table-D",
                "critical",
                [
                    {
                        "priority": "high",
                        "slot_codes": ["D-02", "D-05", "D-11", "D-14"],
                        "action": "Conduct urgent health triage to excise necrotic tissue and isolate diseased colonies",
                        "rationale": "Compound bleaching and 7.5% black-band disease are causing rapid mortality."
                    },
                    {
                        "priority": "medium",
                        "slot_codes": ["D-09"],
                        "action": "Document resilient survivor D-09 as heat/disease-tolerant broodstock",
                        "rationale": "Positive growth (+8.4%) during a severe stress event signals valuable resilience."
                    }
                ],
                "Batu Bolong Table-D is experiencing a critical compound crisis with 72.5% survival, 17.5% bleaching, 7.5% disease, and -2.1 cm2/mo mean growth across 40 fragments. Emergency dive triage on slots D-02, D-05, D-11, and D-14 is required while documenting resilient genotype D-09."
            ),
            make_brief(
                "Teluk Nara Rope-06", "2026-06 to 2026-08", 50, 82.0, 1.2, 4.0, 6.0,
                ["Ciliate tissue-loss outbreak detected on 3 fragments (6.0% disease)"],
                ["R06-02 (+17.5%)", "R06-14 (+15.9%)"], ["R06-07", "R06-08", "R06-19"],
                "CRITICAL disease threshold breached: 6.0% ciliate outbreak on Teluk Nara Rope-06",
                "critical",
                [
                    {
                        "priority": "high",
                        "slot_codes": ["R06-07", "R06-08", "R06-19"],
                        "action": "Remove or treat ciliate-infected fragments immediately during emergency dive",
                        "rationale": "Disease exceeded the 5.0% critical outbreak cutoff across three active slots."
                    },
                    {
                        "priority": "medium",
                        "slot_codes": ["ALL"],
                        "action": "Re-photograph entire rope in 7 days to verify containment",
                        "rationale": "Tracks whether survival stabilizes above 82.0%."
                    }
                ],
                "Teluk Nara Rope-06 crossed the critical disease threshold at 6.0% following a ciliate tissue-loss outbreak in slots R06-07, R06-08, and R06-19, reducing survival to 82.0%. Immediate isolation of infected fragments and a 7-day follow-up survey are required."
            ),
            make_brief(
                "Sunken Dawa Frame-05", "2026-02 to 2026-04", 30, 70.0, -0.9, 16.7, 3.3,
                ["Drupella snail predation cluster and 16.7% bleaching causing 30% stock loss"],
                ["F5-01 (+10.8%)"], ["F5-04", "F5-06", "F5-09", "F5-12"],
                "CRITICAL stock decline on Sunken Dawa Frame-05: 70.0% survival and 16.7% bleaching",
                "critical",
                [
                    {
                        "priority": "high",
                        "slot_codes": ["F5-04", "F5-06", "F5-09", "F5-12"],
                        "action": "Manually remove Drupella snails and inspect bleached colonies for tissue death",
                        "rationale": "Predation plus 16.7% bleaching drove survival down to 70.0% and growth negative."
                    },
                    {
                        "priority": "medium",
                        "slot_codes": ["ALL"],
                        "action": "Survey adjacent spider frames for Drupella migration",
                        "rationale": "Early removal limits further mortality across Sunken Dawa."
                    }
                ],
                "Sunken Dawa Frame-05 dropped to a critical 70.0% survival with 16.7% bleaching, 3.3% secondary disease, and -0.9 cm2/mo growth due to Drupella predation and thermal stress. Urgent predator removal on slots F5-04, F5-06, F5-09, and F5-12 is required."
            ),
        ]
    )

    return rows


def build_test_rows() -> list[dict[str, Any]]:
    """20 held-out eval rows: 14 coral_triage (all 5 decisions + edge cases) + 6 dive_brief (2 per alert_level)."""
    rows: list[dict[str, Any]] = []

    # 14 coral_triage held-out test rows
    rows.extend(
        [
            # 1. accept (no note, steady growth)
            make_triage(
                "A4", "2025-11-18", 25.0, 29.8, 16.8, "blue_slate", 0.96, 0.91,
                False, False, "",
                "accept", "low", ["alive_healthy"],
                "Steady +19.2% growth aligns closely with the +16.8% nursery median under high ruler (0.96) and Re-ID (0.91) confidence."
            ),
            # 2. accept (clean baseline, no note)
            make_triage(
                "R14-03", "2026-04-02", None, 21.4, None, "grid_slate", 0.93, None,
                False, False, "",
                "accept", "low", ["alive_healthy"],
                "Clean baseline measurement of 21.4 cm2 with reliable grid_slate calibration (0.93) and no anomaly indicators."
            ),
            # 3. accept (slight measurement variance, no note)
            make_triage(
                "B8", "2026-06-21", 49.0, 47.1, 5.5, "tank_banger", 0.92, 0.85,
                False, False, "",
                "accept", "low", ["alive_healthy"],
                "Minor -3.9% apparent change sits within normal 2D projection tolerance with strong calibration and identity confidence."
            ),
            # 4. recalibrate_ruler (classic Sep 2025 systematic dip, NO note!)
            make_triage(
                "D1", "2025-09-16", 48.0, 31.2, -31.0, "blue_slate", 0.74, 0.88,
                False, False, "",
                "recalibrate_ruler", "high", ["uncertain"],
                "The -35.0% drop mirrors the -31.0% nursery median contraction with moderate ruler confidence (0.74), indicating a systematic calibration offset rather than real loss."
            ),
            # 5. recalibrate_ruler (isolated low ruler confidence, no note)
            make_triage(
                "F5", "2026-03-14", 32.0, 21.4, 13.8, "tank_banger", 0.46, 0.86,
                False, False, "",
                "recalibrate_ruler", "high", ["uncertain"],
                "Low tank_banger confidence (0.46) undermines the apparent -33.1% decline against a growing nursery (+13.8%), requiring manual scale recalibration."
            ),
            # 6. recalibrate_ruler (unknown ruler + implausible spike, no note)
            make_triage(
                "T2-A9", "2026-05-11", 20.5, 41.2, 11.0, "unknown", 0.31, 0.83,
                False, False, "",
                "recalibrate_ruler", "high", ["uncertain"],
                "Unknown ruler detection (confidence 0.31) caused an implausible +101.0% jump that must be manually recalibrated."
            ),
            # 7. urgent_dive_inspect (genuine severe individual drop vs growing nursery, NO note!)
            make_triage(
                "C2", "2025-11-18", 40.0, 22.0, 15.0, "blue_slate", 0.95, 0.92,
                False, False, "",
                "urgent_dive_inspect", "critical", ["partial_mortality", "damaged"],
                "Sharp -45.0% individual loss while the nursery grew +15.0% with 0.95 ruler and 0.92 Re-ID confidence signals genuine acute damage or partial mortality."
            ),
            # 8. urgent_dive_inspect (missing/dislodged to 0.0 cm2, NO note!)
            make_triage(
                "E5", "2026-03-14", 36.4, 0.0, 12.6, "grid_slate", 0.94, 0.89,
                False, False, "",
                "urgent_dive_inspect", "critical", ["missing_or_dislodged"],
                "Total drop to 0.0 cm2 (-100.0%) on a high-confidence frame while the nursery expanded +12.6% indicates a missing or dislodged fragment."
            ),
            # 9. urgent_dive_inspect (active disease in optional field_note)
            make_triage(
                "R06-10", "2026-05-24", 44.0, 41.8, 9.5, "tank_banger", 0.91, 0.88,
                False, False, "active white syndrome band along central branch",
                "urgent_dive_inspect", "critical", ["diseased"],
                "Active white syndrome progression noted along the central branch demands urgent dive quarantine to stop nursery spread."
            ),
            # 10. replant_candidate (large healthy mature colony, NO note!)
            make_triage(
                "A3", "2026-07-19", 82.0, 98.4, 18.0, "grid_slate", 0.95, 0.91,
                False, False, "",
                "replant_candidate", "low", ["alive_healthy"],
                "Healthy +20.0% expansion brought colony A3 to 98.4 cm2 under high confidence, qualifying it for reef outplanting and slot replanting."
            ),
            # 11. replant_candidate (overcrowding >110 cm2 healthy colony, no note)
            make_triage(
                "R01-04", "2026-08-03", 102.0, 121.4, 16.5, "blue_slate", 0.94, 0.90,
                False, False, "",
                "replant_candidate", "medium", ["alive_healthy"],
                "Mature healthy colony at 121.4 cm2 (+19.0% growth) exceeds 110 cm2 and should be prioritized for outplanting."
            ),
            # 12. flag_recheck (MD5 duplicate export, NO note!)
            make_triage(
                "C6", "2025-11-18", 31.5, 31.5, 16.8, "blue_slate", 0.94, 0.99,
                False, True, "",
                "flag_recheck", "medium", ["uncertain"],
                "Detected MD5 duplicate export (is_duplicate=true) requires scientist confirmation before logging into the November monitoring round."
            ),
            # 13. flag_recheck (unconfirmed possible_new + low Re-ID, NO note!)
            make_triage(
                "D4", "2026-04-12", 72.0, 18.0, 14.2, "grid_slate", 0.91, 0.38,
                True, False, "",
                "flag_recheck", "medium", ["uncertain"],
                "Low Re-ID confidence (0.38) combined with is_possible_new=true indicates a potential unlogged replant cycle or slot mismatch requiring visual verification."
            ),
            # 14. flag_recheck (partial bleaching in optional field_note, stable area)
            make_triage(
                "F2", "2026-02-26", 38.0, 39.1, 7.0, "tank_banger", 0.90, 0.86,
                False, False, "slight paling on upper tips, tissue intact",
                "flag_recheck", "medium", ["partially_bleached"],
                "Early partial bleaching on upper tips without area loss (+2.9%) should be tracked and rechecked on the next dive."
            ),
        ]
    )

    # 6 dive_brief held-out test rows (2 normal, 2 elevated, 2 critical)
    rows.extend(
        [
            # 15. normal
            make_brief(
                "House Reef Rope-06", "2026-01 to 2026-04", 48, 95.8, 4.7, 2.1, 0.0,
                [], ["A2 (+24.8%)", "B5 (+22.3%)", "D3 (+20.1%)"], [],
                "House Reef Rope-06 healthy with 95.8% survival and +4.7 cm2/mo growth",
                "normal",
                [
                    {
                        "priority": "low",
                        "slot_codes": ["A2", "B5", "D3"],
                        "action": "Evaluate leading growers for upcoming reef outplanting",
                        "rationale": "Sustained >20% growth with zero anomalies signals outplant readiness."
                    }
                ],
                "House Reef Rope-06 maintained 95.8% survival across 48 active fragments with +4.7 cm2/mo growth, zero disease, and low 2.1% bleaching. No calibration or health anomalies were flagged, and top performers A2, B5, and D3 are advancing well."
            ),
            # 16. normal (with 1 routine flagged slot)
            make_brief(
                "Sunken Dawa Table-C", "2026-04 to 2026-07", 40, 92.5, 4.3, 2.5, 0.0,
                [], ["TC-03 (+21.6%)", "TC-11 (+19.4%)"], ["TC-08"],
                "Sunken Dawa Table-C performing well (92.5% survival) with one routine check",
                "normal",
                [
                    {
                        "priority": "low",
                        "slot_codes": ["TC-08"],
                        "action": "Confirm slot TC-08 match during routine maintenance dive",
                        "rationale": "Single flagged slot in an otherwise thriving structure."
                    }
                ],
                "Sunken Dawa Table-C recorded 92.5% survival and +4.3 cm2/mo mean growth across 40 fragments with zero disease and minimal 2.5% bleaching. Routine monitoring can continue with a quick verification of slot TC-08."
            ),
            # 17. elevated (systematic calibration dip!)
            make_brief(
                "Gili Galeng Rope-01", "2025-07 to 2025-09", 44, 93.2, -4.9, 2.3, 0.0,
                ["Sep-2025 systematic scale dip (-29.8% median across 13 slots, moderate ruler confidence)"],
                ["R01-09 (+3.1%)"], ["R01-02", "R01-05", "R01-11"],
                "Elevated calibration alert: systematic -29.8% September scale dip on Gili Galeng Rope-01",
                "elevated",
                [
                    {
                        "priority": "high",
                        "slot_codes": ["ALL"],
                        "action": "Recalibrate September scale bars offline using the 2-point ruler tool",
                        "rationale": "Nursery-wide -29.8% median drop despite 93.2% survival points to systematic scale bias."
                    },
                    {
                        "priority": "medium",
                        "slot_codes": ["R01-02", "R01-05", "R01-11"],
                        "action": "Verify true fragment sizes against next monitoring round",
                        "rationale": "Ensures flagged slots show normal growth once scale is corrected."
                    }
                ],
                "Gili Galeng Rope-01 shows an apparent -4.9 cm2/mo drop caused by a systematic -29.8% September calibration anomaly across 13 slots while survival remains 93.2% with zero disease. Manual scale recalibration is recommended before interpreting the dip as mortality."
            ),
            # 18. elevated (moderate bleaching + early disease)
            make_brief(
                "Teluk Nara Rope-03", "2026-02 to 2026-05", 46, 86.9, 2.4, 9.8, 2.2,
                ["Thermal paling risen to 9.8%; one early white-band lesion on slot B4"],
                ["A1 (+16.5%)", "C6 (+14.8%)"], ["B4", "D2", "E5"],
                "Elevated stress on Teluk Nara Rope-03: 9.8% bleaching and 2.2% early disease",
                "elevated",
                [
                    {
                        "priority": "high",
                        "slot_codes": ["B4"],
                        "action": "Inspect and isolate early white-band lesion on slot B4",
                        "rationale": "Containment at 2.2% disease prevents escalation to a critical outbreak."
                    },
                    {
                        "priority": "medium",
                        "slot_codes": ["D2", "E5"],
                        "action": "Monitor bleached fragments and pause pruning across rope",
                        "rationale": "9.8% bleaching indicates elevated thermal sensitivity."
                    }
                ],
                "Teluk Nara Rope-03 entered elevated alert with 9.8% bleaching, 2.2% early disease (slot B4), and survival edging down to 86.9% across 46 fragments. Divers should contain the B4 lesion promptly and track D2 and E5 while minimizing handling stress."
            ),
            # 19. critical (disease outbreak >= 5%)
            make_brief(
                "Sunken Dawa Rope-09", "2026-05 to 2026-07", 52, 78.8, 0.5, 5.8, 9.6,
                ["Rapid white-band disease cluster affecting 5 fragments (9.6% disease)"],
                ["R09-20 (+15.2%)"], ["R09-03", "R09-04", "R09-05", "R09-07", "R09-08"],
                "CRITICAL disease outbreak: 9.6% white-band surge on Sunken Dawa Rope-09",
                "critical",
                [
                    {
                        "priority": "high",
                        "slot_codes": ["R09-03", "R09-04", "R09-05", "R09-07", "R09-08"],
                        "action": "Launch emergency dive to quarantine or remove infected fragments",
                        "rationale": "Disease reached 9.6% in an adjacent cluster, far above the 5.0% critical limit."
                    },
                    {
                        "priority": "high",
                        "slot_codes": ["ALL"],
                        "action": "Inspect neighboring ropes and disinfect dive gear between lines",
                        "rationale": "Limits pathogen spread across the Sunken Dawa expansion."
                    }
                ],
                "Sunken Dawa Rope-09 is in critical alert with a 9.6% white-band disease outbreak across five clustered slots (R09-03 through R09-08) and survival falling to 78.8%. Immediate dive quarantine, tissue removal, and biosecure monitoring of adjacent ropes are required."
            ),
            # 20. critical (severe bleaching + low survival)
            make_brief(
                "House Reef Table-E", "2026-01 to 2026-03", 36, 72.2, -1.8, 22.2, 2.8,
                ["Severe thermal bleaching (22.2%) and 10 fragment losses dropping survival to 72.2%"],
                ["E-04 (+9.1%)"], ["E-01", "E-06", "E-09", "E-12"],
                "CRITICAL thermal crisis: 22.2% bleaching and 72.2% survival on House Reef Table-E",
                "critical",
                [
                    {
                        "priority": "high",
                        "slot_codes": ["E-01", "E-06", "E-09", "E-12"],
                        "action": "Perform urgent dive triage on severely bleached and dying colonies",
                        "rationale": "Survival dropped to 72.2% with 22.2% bleaching and negative growth (-1.8 cm2/mo)."
                    },
                    {
                        "priority": "high",
                        "slot_codes": ["ALL"],
                        "action": "Install temporary shading if feasible and halt all outplanting",
                        "rationale": "Reduces compounded irradiance stress during acute warm-water conditions."
                    }
                ],
                "House Reef Table-E triggered a critical alert after severe bleaching hit 22.2%, survival fell to 72.2%, and mean growth turned negative (-1.8 cm2/mo) across 36 active fragments. Urgent dive triage on flagged slots E-01, E-06, E-09, and E-12 plus thermal stress mitigation are required."
            ),
        ]
    )

    return rows


def validate_rows(rows: list[dict[str, Any]], split_name: str) -> None:
    tasks = Counter()
    decisions = Counter()
    alerts = Counter()
    empty_notes = 0
    triage_total = 0

    for idx, row in enumerate(rows):
        msgs = row["messages"]
        assert len(msgs) == 2, f"{split_name}[{idx}]: expected 2 messages"
        assert msgs[0]["role"] == "user" and msgs[1]["role"] == "assistant"
        inp = json.loads(msgs[0]["content"])
        out = json.loads(msgs[1]["content"])
        task = inp["task"]
        tasks[task] += 1

        if task == "coral_triage":
            triage_total += 1
            req_in = {
                "task", "coral_code", "dive_date", "prev_area_cm2", "curr_area_cm2",
                "growth_pct", "nursery_median_growth_pct", "ruler_type",
                "ruler_confidence", "reid_confidence", "is_possible_new",
                "is_duplicate", "field_note",
            }
            assert set(inp.keys()) == req_in, f"{split_name}[{idx}] bad input keys: {set(inp.keys()) ^ req_in}"
            assert inp["ruler_type"] in VALID_RULER_TYPES
            if inp["field_note"] == "":
                empty_notes += 1
            if inp["prev_area_cm2"] is not None:
                expected_g = round((inp["curr_area_cm2"] - inp["prev_area_cm2"]) / inp["prev_area_cm2"] * 100.0, 1)
                assert abs(inp["growth_pct"] - expected_g) <= 0.15, (
                    f"{split_name}[{idx}] growth mismatch: {inp['growth_pct']} vs {expected_g}"
                )
            assert set(out.keys()) == {"decision", "priority", "conditions", "reason"}
            assert out["decision"] in VALID_DECISIONS
            assert out["priority"] in VALID_PRIORITIES
            assert isinstance(out["conditions"], list) and len(out["conditions"]) >= 1
            assert set(out["conditions"]).issubset(VALID_CONDITIONS), f"Invalid conditions: {out['conditions']}"
            assert isinstance(out["reason"], str) and len(out["reason"]) > 15
            decisions[out["decision"]] += 1

        elif task == "dive_brief":
            req_in = {
                "task", "nursery_name", "period", "active_fragments", "survival_pct",
                "mean_growth_cm2_mo", "bleaching_pct", "disease_pct",
                "anomalies", "top_growers", "flagged_slots",
            }
            assert set(inp.keys()) == req_in, f"{split_name}[{idx}] bad brief keys"
            assert set(out.keys()) == {"headline", "alert_level", "action_items", "summary"}
            assert out["alert_level"] in VALID_ALERT_LEVELS
            assert isinstance(out["action_items"], list) and 1 <= len(out["action_items"]) <= 4
            # Check no hallucinated slot codes
            input_blob = msgs[0]["content"]
            for item in out["action_items"]:
                assert set(item.keys()) == {"priority", "slot_codes", "action", "rationale"}
                assert item["priority"] in VALID_ACTION_PRIORITIES
                assert isinstance(item["slot_codes"], list) and len(item["slot_codes"]) >= 1
                for code in item["slot_codes"]:
                    assert code == "ALL" or code in input_blob, (
                        f"{split_name}[{idx}] hallucinated slot_code '{code}' not in input!"
                    )
            alerts[out["alert_level"]] += 1
        else:
            raise AssertionError(f"Unknown task: {task}")

    print(
        f"[{split_name}] {len(rows)} rows valid | tasks={dict(tasks)} | "
        f"decisions={dict(decisions)} | alerts={dict(alerts)} | "
        f"empty_field_note={empty_notes}/{triage_total} ({empty_notes / max(1, triage_total):.0%})"
    )


def build_config() -> dict[str, Any]:
    return {
        "base": {
            "task": "question-answering",
            "student_model_name": "Qwen3-4B-Instruct-2507",
            "teacher_model_name": "zai.glm-5.3-low-thinking",
            "enable_thinking": False,
            "variable_system_prompt": False,
            "random_seed": 42,
            "llm_num_parallel_requests": 16,
        },
        "evaluation": {
            "llm_as_a_judge_model_name": "zai.glm-5.3-low-thinking",
        },
        "synthgen": {
            "train_generation_target": 768,
            "test_generation_target": 0,
            "use_traces_as_context": False,
            "generation_in_single_call": 4,
            "generation_iteration_size": 128,
            "num_positive_exemplars_per_generation": 3,
            "validation_max_total_length": 12000,
            "validation_similarity_threshold": 0.92,
            "teacher_temperature": 0.65,
            "output_is_json": True,
            "validation_instructions": VALIDATION_INSTRUCTIONS,
            "mutators": [
                {
                    "name": "scenario",
                    "description": "which SORCE task and decision/alert scenario the example represents",
                    "target_distribution": [14, 12, 8, 14, 8, 10, 12, 7, 8, 7],
                    "values": [
                        "a coral_triage measurement with field_note set to empty string showing normal healthy growth or clean baseline that yields decision accept",
                        "a coral_triage systematic calibration dip with field_note set to empty string where growth_pct is -22% to -45% alongside a similar negative nursery_median_growth_pct (-18% to -38%) and low or moderate ruler_confidence (0.55 to 0.82), yielding recalibrate_ruler",
                        "a coral_triage isolated scale calibration failure with ruler_confidence below 0.60 or unknown ruler_type and implausible area shift, yielding recalibrate_ruler",
                        "a coral_triage genuine individual coral decline with field_note set to empty string (growth_pct -28% to -65% or curr_area_cm2 0.0) while nursery_median_growth_pct is positive (+4% to +20%) and ruler_confidence is high (0.88 to 0.98), yielding urgent_dive_inspect",
                        "a coral_triage health emergency where optional field_note reports active coral disease (white band, black band, tissue sloughing) or full bleaching, yielding urgent_dive_inspect",
                        "a coral_triage mature healthy colony (curr_area_cm2 between 86 and 135 cm2, positive growth, high confidence, empty field_note) or verified cleared/dead slot ready for replanting, yielding replant_candidate",
                        "a coral_triage record needing human review (is_duplicate true, or low reid_confidence below 0.62, or unconfirmed is_possible_new true, or ambiguous -12% to -22% drop, or mild partial bleaching in field_note), yielding flag_recheck",
                        "a dive_brief ClickHouse nursery summary with survival_pct >= 90%, bleaching_pct < 4%, disease_pct 0%, positive mean_growth_cm2_mo, and no severe anomalies yielding alert_level normal",
                        "a dive_brief ClickHouse nursery summary with elevated risk (systematic calibration dip anomaly, or 6% to 14% bleaching, or 1% to 4% disease, or survival 76% to 87%, or 3+ flagged slots) yielding alert_level elevated",
                        "a dive_brief ClickHouse nursery summary with a critical emergency (disease_pct >= 6%, or bleaching_pct >= 16%, or survival_pct < 74%, or storm mooring failure) yielding alert_level critical",
                    ],
                },
                {
                    "name": "nursery_site",
                    "description": "which Lombok restoration site and scale setup is used",
                    "target_distribution": [4, 3, 3],
                    "values": [
                        "from SORCE House Reef or Gili Galeng rope nurseries using blue_slate calibration",
                        "from SORCE Sunken Dawa rope or table nurseries using grid_slate calibration",
                        "from SORCE Batu Bolong or Teluk Nara coral structures using tank_banger calibration",
                    ],
                },
            ],
        },
        "tuning": {
            "num_train_epochs": 4,
            "learning_rate": 5e-5,
            "learning_rate_scheduler": "cosine",
            "lora_r": 64,
            "lora_alpha_multiplier": 1,
            "per_device_train_batch_size": 1,
            "max_completion_length": 1024,
        },
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    train_rows = build_train_rows()
    test_rows = build_test_rows()

    validate_rows(train_rows, "train")
    validate_rows(test_rows, "test")

    # Verify zero overlap between train and test
    train_inputs = {r["messages"][0]["content"] for r in train_rows}
    test_inputs = {r["messages"][0]["content"] for r in test_rows}
    overlap = train_inputs & test_inputs
    assert not overlap, f"Overlap between train and test: {overlap}"
    assert len(train_inputs) == len(train_rows), "Duplicate input inside train!"
    assert len(test_inputs) == len(test_rows), "Duplicate input inside test!"

    (DATA_DIR / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n",
        encoding="utf-8",
    )
    (DATA_DIR / "test.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in test_rows) + "\n",
        encoding="utf-8",
    )

    job_desc = {
        "task_description": TASK_DESCRIPTION,
        "llm_as_a_judge_instructions": JUDGE_INSTRUCTIONS,
        "synthetic_data_generation_instructions": SYNTHGEN_INSTRUCTIONS,
    }
    (DATA_DIR / "job_description.json").write_text(
        json.dumps(job_desc, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    config = build_config()
    (DATA_DIR / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True, width=100),
        encoding="utf-8",
    )
    print(f"Wrote Distil Labs Dataset bundle to {DATA_DIR}")


if __name__ == "__main__":
    main()
