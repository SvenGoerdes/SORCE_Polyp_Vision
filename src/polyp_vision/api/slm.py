"""Offline Small Language Model (Distil Labs Qwen3-4B via local Ollama) with
100% offline deterministic scientific triage & dive-brief fallback.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlparse

from polyp_vision.api.config import Settings, get_settings
from polyp_vision.api.schemas import HEALTH_CONDITIONS

logger = logging.getLogger(__name__)

_VALID_CONDITIONS: frozenset[str] = frozenset(HEALTH_CONDITIONS)
_VALID_DECISIONS: frozenset[str] = frozenset(
    {
        "accept",
        "flag_recheck",
        "urgent_dive_inspect",
        "replant_candidate",
        "recalibrate_ruler",
    }
)
_VALID_PRIORITIES: frozenset[str] = frozenset({"low", "medium", "high", "critical"})
_VALID_ALERT_LEVELS: frozenset[str] = frozenset({"normal", "elevated", "critical"})
_VALID_ACTION_PRIORITIES: frozenset[str] = frozenset({"low", "medium", "high"})

_FALLBACK_OLLAMA_MODEL = "qwen3:4b"
_OFFLINE_FALLBACK_ENGINE = "offline-rules:qwen3-fallback"


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    word = singular if count == 1 else (plural or f"{singular}s")
    return f"{count} {word}"


_DOMAIN_TERM_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bgrid_slate\b", re.IGNORECASE), "Grid Slate"),
    (re.compile(r"\bblue_slate\b", re.IGNORECASE), "Blue Slate"),
    (re.compile(r"\btank_banger\b", re.IGNORECASE), "Tank Banger"),
    (re.compile(r"\bmanual_two_point\b", re.IGNORECASE), "Manual 2-Point"),
    (re.compile(r"\bgemini_fallback\b", re.IGNORECASE), "Gemini Fallback"),
    (re.compile(r"\balive_healthy\b", re.IGNORECASE), "Alive Healthy"),
    (re.compile(r"\bpartially_bleached\b", re.IGNORECASE), "Partially Bleached"),
    (re.compile(r"\bpartial_mortality\b", re.IGNORECASE), "Partial Mortality"),
    (re.compile(r"\bmissing_or_dislodged\b", re.IGNORECASE), "Missing / Dislodged"),
    (re.compile(r"\bcm2\s*/\s*(?:month|mo)\b", re.IGNORECASE), "cm²/mo"),
    (re.compile(r"\bcm2\b", re.IGNORECASE), "cm²"),
)

_HIGH_PREC_CONF_RE = re.compile(r"(\(|,\s)(0\.\d{3,})(\))")
_HIGH_PREC_PCT_RE = re.compile(r"([+−-]?)(\d+\.\d{2,})%")
_ASCII_MINUS_BEFORE_NUM_RE = re.compile(r"(^|[\s(\[:·,])-(?=\d)")
_COHORT_FRAC_PHRASE_RE = re.compile(
    r"\b(?:across|in|affecting)\s+(\d+)/(\d+)\s+(?:active\s+)?(?:corals?|fragments?)\b",
    re.IGNORECASE,
)
_BARE_COHORT_FRAC_RE = re.compile(r"\b(\d+)/(\d+)\s+(?:active\s+)?(?:corals?|fragments?)\b", re.IGNORECASE)


def _humanize_domain_text(text: str) -> str:
    """Replace raw snake_case identifiers, ASCII cm2 units, noisy decimals, and ASCII minus."""
    out = text
    for pattern, replacement in _DOMAIN_TERM_REPLACEMENTS:
        out = pattern.sub(replacement, out)
    out = _HIGH_PREC_CONF_RE.sub(
        lambda m: f"{m.group(1)}{round(float(m.group(2)) * 100)}%{m.group(3)}",
        out,
    )
    out = _HIGH_PREC_PCT_RE.sub(
        lambda m: f"{m.group(1)}{float(m.group(2)):.1f}%",
        out,
    )
    out = _ASCII_MINUS_BEFORE_NUM_RE.sub(r"\1−", out)
    return out


_SHORT_MONTHS: tuple[str, ...] = (
    "",
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)


def _short_month_label(date_str: str | None) -> str:
    parsed = _parse_iso_date_str(date_str)
    if parsed is not None and 1 <= parsed.month <= 12:
        return _SHORT_MONTHS[parsed.month]
    return str(date_str or "prior")


def _enrich_anomalies_with_recovery(overview: dict[str, Any]) -> list[dict[str, Any]]:
    """Annotate anomalies with dip/next/latest areas, jump ratio, and domain-accurate action_category."""
    anomalies_list = list(overview.get("anomalies") or [])
    if not anomalies_list:
        return []

    dates = [str(d) for d in (overview.get("dates") or []) if d]
    overview_latest_date = dates[-1] if dates else ""

    # Index series points by slot_code (preferring highest replant_cycle)
    series_by_code: dict[str, tuple[int, list[tuple[str, float]]]] = {}
    for ser in overview.get("series") or []:
        code = str(ser.get("slot_code") or "")
        if not code:
            continue
        cycle = int(ser.get("replant_cycle") or 1)
        pts = [
            (str(p.get("date") or ""), float(p["area_cm2"]))
            for p in (ser.get("points") or [])
            if p.get("date") and p.get("area_cm2") is not None
        ]
        pts.sort(key=lambda x: x[0])
        existing = series_by_code.get(code)
        if existing is None or cycle >= existing[0]:
            series_by_code[code] = (cycle, pts)

    # Index survival_matrix latest_area_cm2 by slot_code as fallback
    survival_by_code: dict[str, dict[str, Any]] = {}
    for s in overview.get("survival_matrix") or []:
        code = str(s.get("slot_code") or "")
        if code:
            survival_by_code[code] = s

    enriched: list[dict[str, Any]] = []
    for a in anomalies_list:
        a_type = str(a.get("type") or "")
        code = str(a.get("slot_code") or "")
        anom_date = str(a.get("date") or "")

        pts = series_by_code.get(code, (0, []))[1]
        prev_date: str | None = None
        prev_area: float | None = None
        dip_area: float | None = None
        next_date: str | None = None
        next_area: float | None = None
        for idx, (d, area) in enumerate(pts):
            if d == anom_date:
                dip_area = area
                if idx > 0:
                    prev_date, prev_area = pts[idx - 1]
                if idx + 1 < len(pts):
                    next_date, next_area = pts[idx + 1]
                break

        latest_date = pts[-1][0] if pts else overview_latest_date
        latest_area: float | None = pts[-1][1] if pts else None
        if latest_area is None and code in survival_by_code:
            raw_la = survival_by_code[code].get("latest_area_cm2")
            if raw_la is not None:
                latest_area = float(raw_la)

        next_jump_ratio: float | None = None
        if dip_area is not None and dip_area > 0 and next_area is not None:
            next_jump_ratio = next_area / dip_area
        overall_jump_ratio: float | None = None
        if (
            dip_area is not None
            and dip_area > 0
            and latest_area is not None
            and latest_date
            and anom_date
            and latest_date > anom_date
        ):
            overall_jump_ratio = latest_area / dip_area

        jump_ratio = next_jump_ratio if next_jump_ratio is not None else overall_jump_ratio
        possible_replant_jump = False

        if a_type == "calibration_dip":
            action_category = "software_ruler_qa"
        elif a_type == "shrinkage_alert":
            if (
                dip_area is not None
                and dip_area > 0
                and latest_date
                and anom_date
                and latest_date > anom_date
                and (
                    (next_jump_ratio is not None and next_jump_ratio >= 3.0)
                    or (overall_jump_ratio is not None and overall_jump_ratio >= 3.0)
                )
            ):
                action_category = "replant_or_recovery_verify"
                possible_replant_jump = True
            elif (
                dip_area is not None
                and dip_area > 0
                and latest_area is not None
                and latest_date
                and anom_date
                and latest_date > anom_date
                and latest_area > 2.0 * dip_area
            ):
                action_category = "biological_recovery_check"
            else:
                action_category = "urgent_field_inspect"
        else:
            action_category = "urgent_field_inspect"

        is_cal_dip = a_type == "calibration_dip"
        enriched.append(
            {
                "type": a_type,
                "severity": a.get("severity"),
                "date": anom_date,
                "slot_code": code,
                "delta_pct": a.get("delta_pct"),
                "prev_date": prev_date,
                "prev_area_cm2": round(prev_area, 2) if prev_area is not None else None,
                "dip_area_cm2": round(dip_area, 2) if dip_area is not None else None,
                "next_date": next_date,
                "next_area_cm2": round(next_area, 2) if next_area is not None else None,
                "latest_area_cm2": round(latest_area, 2) if latest_area is not None else None,
                "latest_date": latest_date or None,
                "jump_ratio": None if is_cal_dip else (round(jump_ratio, 1) if jump_ratio is not None else None),
                "next_jump_ratio": None if is_cal_dip else (round(next_jump_ratio, 1) if next_jump_ratio is not None else None),
                "overall_jump_ratio": None if is_cal_dip else (round(overall_jump_ratio, 1) if overall_jump_ratio is not None else None),
                "possible_replant_jump": possible_replant_jump,
                "action_category": action_category,
            }
        )
    return enriched


def _build_flagged_anomalies_summary(anomalies: list[dict[str, Any]]) -> str:
    """Build an exact, grounded one-line summary of flagged anomalies for SLM prompting."""
    if not anomalies:
        return "0 anomalies detected"

    parts: list[str] = []
    cal_dips = [a for a in anomalies if a.get("type") == "calibration_dip"]
    shrinks = [a for a in anomalies if a.get("type") == "shrinkage_alert"]
    bleach = [a for a in anomalies if a.get("type") == "bleaching_spike"]
    disease = [a for a in anomalies if a.get("type") == "disease_spike"]

    for a in cal_dips:
        slot = str(a.get("slot_code") or "session")
        date = str(a.get("date") or "")
        delta = a.get("delta_pct")
        delta_txt = f"{float(delta):+.1f}% vs trend" if delta is not None else "vs trend"
        delta_num = f"{float(delta):+.1f}%" if delta is not None else "below"
        date_txt = f" on {date}" if date else ""
        prev_d = a.get("prev_date")
        dip_a = a.get("dip_area_cm2")
        next_a = a.get("next_area_cm2")
        next_d = a.get("next_date")
        latest_a = a.get("latest_area_cm2")
        latest_d = a.get("latest_date")
        area_seq = ""
        if dip_a is not None and next_a is not None and prev_d and next_d:
            dip_mo_yr = f"{_short_month_label(date)} {date[:4]}" if len(date) >= 4 else _short_month_label(date)
            prev_mo = _short_month_label(prev_d)
            next_mo = _short_month_label(next_d)
            area_seq = (
                f": {dip_mo_yr} area ({float(dip_a):.2f} cm²) sits {delta_num} below the "
                f"{prev_mo}–{next_mo} trend before jumping to {float(next_a):.2f} cm² in {next_mo}"
            )
        elif dip_a is not None and latest_a is not None:
            area_seq = (
                f": {float(dip_a):.2f} cm² in {_short_month_label(date)} → "
                f"{float(latest_a):.2f} cm² in {_short_month_label(latest_d)}"
            )
        parts.append(f"1 calibration dip on {slot} ({delta_txt}{date_txt}{area_seq}) [software_ruler_qa]")

    for a in shrinks:
        slot = str(a.get("slot_code") or "coral")
        date = str(a.get("date") or "")
        delta = a.get("delta_pct")
        delta_txt = f"{float(delta):+.1f}%" if delta is not None else "shrinkage"
        date_txt = f" on {date}" if date else ""
        cat = str(a.get("action_category") or "urgent_field_inspect")
        if cat == "replant_or_recovery_verify" and a.get("latest_area_cm2") is not None:
            dip_a = a.get("dip_area_cm2")
            next_a = a.get("next_area_cm2")
            next_d = a.get("next_date")
            latest_a = float(a["latest_area_cm2"])
            latest_d = a.get("latest_date")
            jump_r = a.get("next_jump_ratio") or a.get("jump_ratio")
            jump_txt = f"{float(jump_r):.1f}×" if jump_r is not None else ">=3×"
            dip_mo = _short_month_label(date)
            dip_txt = f" to {float(dip_a):.2f} cm² in {dip_mo}" if dip_a is not None else date_txt
            if next_a is not None and next_d and abs(float(next_a) - latest_a) > 0.05:
                next_mo = _short_month_label(next_d)
                latest_mo = _short_month_label(latest_d)
                step_txt = f" to {float(next_a):.2f} cm² by {next_mo} (reaching {latest_a:.2f} cm² by {latest_mo})"
            else:
                latest_mo = _short_month_label(latest_d)
                step_txt = f" to {latest_a:.2f} cm² by {latest_mo}"
            parts.append(
                f"1 historical shrinkage alert on {slot} ({delta_txt}{dip_txt}, jumped {jump_txt}"
                f"{step_txt}) [replant_or_recovery_verify]"
            )
        elif cat == "biological_recovery_check" and a.get("latest_area_cm2") is not None:
            dip_txt = f" from {float(a['dip_area_cm2']):.2f} cm²" if a.get("dip_area_cm2") is not None else ""
            rec_date = f" by {a['latest_date']}" if a.get("latest_date") else ""
            parts.append(
                f"1 historical shrinkage alert on {slot} ({delta_txt}{date_txt}, regrown{dip_txt} to "
                f"{float(a['latest_area_cm2']):.2f} cm²{rec_date}) [biological_recovery_check]"
            )
        else:
            parts.append(f"1 shrinkage alert on {slot} ({delta_txt}{date_txt}) [urgent_field_inspect]")

    for a in bleach:
        delta = a.get("delta_pct")
        parts.append(f"1 bleaching spike ({float(delta):.1f}% affected)" if delta is not None else "1 bleaching spike")

    for a in disease:
        delta = a.get("delta_pct")
        parts.append(f"1 disease spike ({float(delta):.1f}% affected)" if delta is not None else "1 disease spike")

    if not parts:
        parts.append(_plural(len(anomalies), "anomaly"))
    return _humanize_domain_text(", ".join(parts))


_JUMP_TO_AREA_RE = re.compile(
    r"\b(?:jumped|grew|increased|rebounded|rose)\s+(?:by\s+|~|about\s+)?(\d+(?:\.\d+)?)\s*[x×]\s+to\s+(\d+(?:\.\d+)?)\s*cm²",
    re.IGNORECASE,
)
_RECOVERY_TO_AREA_RE = re.compile(
    r"(\bwith\s+a\s+|\ba\s+)?(?:~|about\s+)?(\d+(?:\.\d+)?)\s*[x×]\s+(?:recovery|rebound|jump|increase|growth|step)\s+to\s+(\d+(?:\.\d+)?)\s*cm²",
    re.IGNORECASE,
)


def _sanitize_brief_text(text: str, anomalies: list[dict[str, Any]]) -> str:
    """Humanize dive-brief prose, strip ungrounded cohort fractions, and fix misattributed jump/recovery ratios."""
    out = _humanize_domain_text(text)
    cal_count = sum(1 for a in anomalies if a.get("type") == "calibration_dip")
    total_anoms = len(anomalies)
    allowed_numerators = {cal_count, total_anoms}

    def _replace_phrase(m: re.Match[str]) -> str:
        num = int(m.group(1))
        if num in allowed_numerators or (cal_count >= 8 and num == 8):
            return m.group(0)
        return "in the flagged session"

    def _replace_bare(m: re.Match[str]) -> str:
        num = int(m.group(1))
        if num in allowed_numerators or (cal_count >= 8 and num == 8):
            return m.group(0)
        return "flagged session corals"

    out = _COHORT_FRAC_PHRASE_RE.sub(_replace_phrase, out)
    out = _BARE_COHORT_FRAC_RE.sub(_replace_bare, out)
    if cal_count < 8 and total_anoms < 8:
        out = re.sub(r"\b8/13\b", "flagged", out)

    # Guard against live LLM misattributing intermediate step ratio (e.g. Jul->Sep 2.3× or Sep->Nov 4.9×)
    # to latest_area_cm2 (e.g. Mar 107.22 cm² or 66.18 cm²) across both calibration dips and shrinkage alerts.
    step_anoms = [
        a
        for a in anomalies
        if a.get("dip_area_cm2") is not None
        and float(a["dip_area_cm2"]) > 0
        and a.get("next_area_cm2") is not None
        and a.get("latest_area_cm2") is not None
        and abs(float(a["next_area_cm2"]) - float(a["latest_area_cm2"])) > 0.05
    ]
    if step_anoms:

        def _match_step_anomaly(stated_ratio: float, stated_area: float) -> tuple[float, float, str, float, str] | None:
            for a in step_anoms:
                dip_a = float(a["dip_area_cm2"])
                next_a = float(a["next_area_cm2"])
                latest_a = float(a["latest_area_cm2"])
                next_r = round(next_a / dip_a, 1)
                overall_r = round(latest_a / dip_a, 1)
                if (
                    abs(stated_area - latest_a) <= 0.15
                    and abs(stated_ratio - next_r) <= 0.65
                    and abs(overall_r - stated_ratio) >= 0.9
                ):
                    next_mo = _short_month_label(a.get("next_date"))
                    latest_mo = _short_month_label(a.get("latest_date"))
                    return next_r, next_a, next_mo, latest_a, latest_mo
            return None

        def _fix_jump_arithmetic(m: re.Match[str]) -> str:
            hit = _match_step_anomaly(float(m.group(1)), float(m.group(2)))
            if hit is not None:
                next_r, next_a, next_mo, latest_a, latest_mo = hit
                return f"jumped {next_r:.1f}× to {next_a:.2f} cm² by {next_mo} (reaching {latest_a:.2f} cm² by {latest_mo})"
            return m.group(0)

        def _fix_recovery_arithmetic(m: re.Match[str]) -> str:
            prefix = m.group(1) or ""
            hit = _match_step_anomaly(float(m.group(2)), float(m.group(3)))
            if hit is not None:
                next_r, next_a, next_mo, latest_a, latest_mo = hit
                return f"{prefix}{next_r:.1f}× step to {next_a:.2f} cm² by {next_mo} (reaching {latest_a:.2f} cm² by {latest_mo})"
            return m.group(0)

        out = _JUMP_TO_AREA_RE.sub(_fix_jump_arithmetic, out)
        out = _RECOVERY_TO_AREA_RE.sub(_fix_recovery_arithmetic, out)

    # Strip any leaked internal snake_case prompt keys (e.g., dip_area_cm2=18.43, possible_replant_jump=true)
    out = re.sub(r"\(\s*dip_area_cm2\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*\)", r"(\1 cm²)", out)
    out = re.sub(r"\bdip_area_cm2\s*=\s*([0-9]+(?:\.[0-9]+)?)\b", r"\1 cm²", out)
    out = re.sub(r"\s*with\s+possible_replant_jump\s*=\s*true\b", " (possible replant)", out, flags=re.IGNORECASE)
    out = re.sub(r"\bpossible_replant_jump\s*=\s*true\b", "possible replant", out, flags=re.IGNORECASE)
    out = re.sub(r"\b(?:next_area_cm2|latest_area_cm2)\s*=\s*([0-9]+(?:\.[0-9]+)?)\b", r"\1 cm²", out)
    out = re.sub(r"\b(?:action_category|next_jump_ratio|overall_jump_ratio)\s*=\s*[\w.\-]+\b", "", out)
    out = re.sub(r"\s{2,}", " ", out).strip()

    return out


def _confidence_tier_word(confidence: float) -> str:
    """Map numeric confidence strictly to its canonical verbal tier."""
    if confidence >= 0.85:
        return "high"
    if confidence >= 0.60:
        return "moderate"
    return "low"


def _parse_iso_date_str(value: str | None) -> Any:
    import datetime as dt

    if not value:
        return None
    try:
        return dt.date.fromisoformat(str(value).strip()[:10])
    except ValueError:
        return None


def _compute_top_growers_velocity(overview: dict[str, Any], limit: int = 3) -> list[dict[str, Any]]:
    """Rank healthy top growers by monthly planar velocity (cm²/mo) rather than raw %."""
    survival_by_slot: dict[int, dict[str, Any]] = {
        int(s["slot_id"]): s
        for s in (overview.get("survival_matrix") or [])
        if s.get("slot_id") is not None
    }
    growers: list[dict[str, Any]] = []
    for ser in overview.get("series") or []:
        sid = ser.get("slot_id")
        s_meta = survival_by_slot.get(int(sid)) if sid is not None else None
        if s_meta is not None and s_meta.get("health_severity") != "healthy":
            continue
        pts = [
            (str(p.get("date") or ""), float(p["area_cm2"]))
            for p in (ser.get("points") or [])
            if p.get("area_cm2") is not None and float(p["area_cm2"]) > 0
        ]
        if len(pts) < 2:
            continue
        d0 = _parse_iso_date_str(pts[0][0])
        d1 = _parse_iso_date_str(pts[-1][0])
        if not d0 or not d1 or (d1 - d0).days <= 0:
            continue
        months = (d1 - d0).days / 30.4375
        first_a = pts[0][1]
        last_a = pts[-1][1]
        vel = (last_a - first_a) / months
        if vel > 0:
            growers.append(
                {
                    "slot_code": str(ser.get("slot_code") or ""),
                    "cm2_per_month": round(vel, 1),
                    "first_area": round(first_a, 1),
                    "last_area": round(last_a, 1),
                }
            )
    growers.sort(key=lambda g: g["cm2_per_month"], reverse=True)
    return growers[:limit]

_TRIAGE_SYSTEM_PROMPT = (
    "You are SORCE Polyp Vision's offline coral nursery triage assistant. "
    "Evaluate the numeric coral measurement context (and optional field_note if present) and output "
    "STRICT JSON with keys: decision (one of accept, flag_recheck, urgent_dive_inspect, "
    "replant_candidate, recalibrate_ruler), priority (low, medium, high, critical), "
    "conditions (array subset of alive_healthy, dead, missing_or_dislodged, bleached, "
    "partially_bleached, diseased, damaged, partial_mortality, uncertain), and reason (1 crisp scientific sentence)."
)

_BRIEF_SYSTEM_PROMPT = (
    "You are SORCE Polyp Vision's offline coral nursery analytics briefer. "
    "Summarize the ClickHouse chDB nursery analytics JSON into STRICT JSON with keys: "
    "headline (1 crisp summary string), alert_level (normal, elevated, or critical), "
    "action_items (array of objects with priority [high|medium|low], slot_codes [list of strings], "
    "action [string], rationale [string]), and summary (2 concise sentences, <=240 chars). "
    "STRICT GROUNDING: Cite ONLY the exact slot codes, anomaly counts, and numeric deltas given in "
    "flagged_anomalies_summary, anomalies, and kpis. Never invent cohort fractions (such as '8/13') "
    "or unprovided session medians (such as '+87.5%'). Use 'cm²/mo', 'cm²', and typographic minus '−'. "
    "RESPECT action_category ON EVERY ANOMALY: "
    "(1) 'software_ruler_qa': historical calibration_dip — frame it explicitly relative to the "
    "prev_date–next_date baseline trend (e.g. 'Jul 2025 area (18.43 cm²) sits −19.1% below the "
    "May–Sep trend before jumping to 42.20 cm² in Sep') and recommend auditing the historical photo's "
    "2-pt ruler calibration in Review Workbench (software QA only, NEVER underwater re-attachment). "
    "(2) 'replant_or_recovery_verify': historical shrinkage_alert followed by a >=3x jump "
    "(possible_replant_jump=true) — concisely instruct the biologist to verify coral identity / "
    "possible replant and subsequent regrowth before closing the historical alert (priority 'medium', "
    "NEVER recommend underwater re-attachment). ARITHMETIC RULE: NEVER conflate next_jump_ratio "
    "(dip_area_cm2 -> next_area_cm2 on next_date) with latest_area_cm2! When next_area_cm2 differs "
    "from latest_area_cm2, state the intermediate jump explicitly (e.g. 'dropped −31.0% to 7.98 cm² in "
    "Sep, then jumped 4.9× to 39.49 cm² by Nov, reaching 66.18 cm² by Mar'). "
    "(3) 'biological_recovery_check': historical shrinkage_alert whose latest_area_cm2 regrew 2x–3x "
    "above dip_area_cm2 — note the past fragmentation and confirm healthy recovery to latest_area_cm2 "
    "(NEVER instruct divers to re-attach an already regrown colony). "
    "(4) 'urgent_field_inspect': active shrinkage, bleaching, or disease requiring targeted dive inspection."
)


def _extract_conditions_from_note(field_note: str | None) -> list[str]:
    """Parse optional free-text field note into Kara's canonical 9 health condition tags."""
    if not field_note or not field_note.strip():
        return []
    text = field_note.lower()
    found: list[str] = []

    def _add(tag: str) -> None:
        if tag not in found:
            found.append(tag)

    if re.search(r"\b(missing|dislodged|gone|empty\s+slot|lost\s+frag)\b", text):
        _add("missing_or_dislodged")
    if re.search(r"\b(dead|mortality\s*100|algae\s+overgrown|fully\s+overgrown|bare\s+skeleton)\b", text):
        _add("dead")
    if re.search(r"\b(partial\s+mortality|tissue\s+loss|receding\s+base|necrotic\s+patch)\b", text):
        _add("partial_mortality")
    if re.search(r"\b(partially\s+bleached|pale\s+tips?|paling|mild\s+bleach|slight\s+bleach)\b", text):
        _add("partially_bleached")
    elif re.search(r"\b(bleached|stark\s+white|bleaching)\b", text):
        _add("bleached")
    if re.search(r"\b(diseased|disease|white\s+band|black\s+band|brown\s+band|lesion|wbd|bbd|rt[ns])\b", text):
        _add("diseased")
    if re.search(r"\b(damaged|broken|snapped|fractured|fragmented|predation|bite\s+marks?)\b", text):
        _add("damaged")
    if re.search(r"\b(uncertain|blurry|murky|turbid|out\s+of\s+focus|obscured)\b", text):
        _add("uncertain")
    if not found and re.search(r"\b(healthy|vibrant|good\s+color|growing\s+well|intact)\b", text):
        _add("alive_healthy")
    return found


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract first valid JSON object from an LLM response (handles optional markdown fences / think tags)."""
    if not text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return None
    return None


def _is_loopback_url(url: str) -> bool:
    """Enforce 100% offline local-only SLM requests (loopback or Docker host bridge only)."""
    try:
        host = (urlparse(url).hostname or "").strip().lower()
    except ValueError:
        return False
    return host in {"127.0.0.1", "localhost", "::1", "host.docker.internal"}


def _ollama_tags_url(slm_url: str) -> str:
    parsed = urlparse(slm_url)
    scheme = parsed.scheme or "http"
    netloc = parsed.netloc
    return f"{scheme}://{netloc}/api/tags"


class OfflineSLMAdapter:
    """Adapter for local Ollama Distil Labs SLM with deterministic offline scientific fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        probe_timeout_s: float = 0.6,
        infer_timeout_s: float = 15.0,
        brief_timeout_s: float = 30.0,
    ) -> None:
        self.settings = settings or get_settings()
        self.probe_timeout_s = probe_timeout_s
        self.infer_timeout_s = infer_timeout_s
        self.brief_timeout_s = brief_timeout_s

    @property
    def slm_url(self) -> str:
        return self.settings.slm_url.rstrip("/")

    @property
    def configured_model(self) -> str:
        return (self.settings.slm_model or "sorce-coral-triage").strip()

    def resolve_ollama_model(self) -> str | None:
        """Check local Ollama `/api/tags` and select configured model or `qwen3:4b` fallback."""
        if not _is_loopback_url(self.slm_url):
            logger.warning("Refusing non-loopback POLYP_SLM_URL=%s to preserve offline-first contract.", self.slm_url)
            return None

        tags_url = _ollama_tags_url(self.slm_url)
        req = urllib.request.Request(tags_url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.probe_timeout_s) as resp:
                if not (200 <= int(resp.status) < 300):
                    return None
                payload = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
            return None

        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list):
            return None

        installed = [str(m.get("name", "")).strip() for m in models if isinstance(m, dict) and m.get("name")]
        if not installed:
            return None

        wanted = self.configured_model
        for name in installed:
            if name == wanted or name.split(":")[0] == wanted:
                return name
        for name in installed:
            if name == _FALLBACK_OLLAMA_MODEL or name.startswith(f"{_FALLBACK_OLLAMA_MODEL}"):
                return name
        return None

    def _call_ollama_json(
        self,
        model_name: str,
        system_prompt: str,
        user_payload: dict[str, Any],
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any] | None:
        endpoint = f"{self.slm_url}/chat/completions"
        body = {
            "model": model_name,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        effective_timeout = self.infer_timeout_s if timeout_s is None else float(timeout_s)
        try:
            with urllib.request.urlopen(req, timeout=effective_timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            if not choices:
                return None
            content = choices[0].get("message", {}).get("content", "")
            return _extract_json_object(str(content))
        except Exception as exc:
            logger.debug("Local Ollama SLM call failed (%s); using deterministic fallback.", exc)
            return None

    def _deterministic_triage(self, ctx: dict[str, Any]) -> dict[str, Any]:
        coral_code = str(ctx.get("coral_code") or ctx.get("slot_code") or "Coral").strip()
        prev_area = ctx.get("prev_area_cm2")
        curr_area = ctx.get("curr_area_cm2")
        growth_pct = ctx.get("growth_pct")
        if growth_pct is None and prev_area and curr_area is not None and float(prev_area) > 0:
            growth_pct = ((float(curr_area) - float(prev_area)) / float(prev_area)) * 100.0
        growth_val = float(growth_pct) if growth_pct is not None else None

        med_raw = ctx.get("nursery_median_growth_pct")
        med_val = float(med_raw) if med_raw is not None else None

        ruler_type = str(ctx.get("ruler_type") or "auto").strip().lower()
        ruler_conf = float(ctx.get("ruler_confidence") if ctx.get("ruler_confidence") is not None else 0.9)
        reid_raw = ctx.get("reid_confidence")
        reid_conf = float(reid_raw) if reid_raw is not None else None
        is_possible_new = bool(ctx.get("is_possible_new", False))
        is_duplicate = bool(ctx.get("is_duplicate", False))

        field_note = str(ctx.get("field_note") or "").strip()
        note_conditions = _extract_conditions_from_note(field_note)
        existing_conditions = [
            str(c) for c in (ctx.get("conditions") or []) if str(c) in _VALID_CONDITIONS
        ]
        merged_conditions = list(dict.fromkeys([*note_conditions, *existing_conditions]))

        # 1. Byte-identical MD5 duplicate
        if is_duplicate:
            return {
                "decision": "flag_recheck",
                "priority": "medium",
                "conditions": merged_conditions or ["uncertain"],
                "reason": (
                    f"{coral_code} matches an earlier photo's MD5 hash; verify and exclude "
                    f"duplicate export before longitudinal growth analysis."
                ),
            }

        # 2. Failed ruler calibration / missing area
        if ruler_type == "failed" or curr_area is None:
            return {
                "decision": "recalibrate_ruler",
                "priority": "high",
                "conditions": merged_conditions or ["uncertain"],
                "reason": (
                    f"{coral_code} lacks a valid scale calibration (ruler_type={ruler_type}); "
                    f"perform 2-point manual ruler calibration to compute planar area."
                ),
            }

        # 3. Dead / missing fragments -> replant candidate
        if "dead" in merged_conditions or "missing_or_dislodged" in merged_conditions:
            tag = "missing_or_dislodged" if "missing_or_dislodged" in merged_conditions else "dead"
            return {
                "decision": "replant_candidate",
                "priority": "high",
                "conditions": merged_conditions,
                "reason": (
                    f"{coral_code} is recorded as {tag.replace('_', ' ')} — archive current cycle "
                    f"and schedule slot for replanting."
                ),
            }

        # 4. Systematic session-wide calibration dip (coral drops alongside negative nursery median)
        if (
            growth_val is not None
            and growth_val <= -15.0
            and med_val is not None
            and med_val <= -10.0
            and (abs(growth_val - med_val) <= 25.0 or ruler_conf < 0.85)
        ):
            return {
                "decision": "recalibrate_ruler",
                "priority": "high",
                "conditions": merged_conditions or ["uncertain"],
                "reason": (
                    f"{coral_code} dropped {growth_val:.1f}% alongside a {med_val:.1f}% nursery "
                    f"session median (ruler confidence {ruler_conf:.2f}) — systematic scale "
                    f"calibration offset likely rather than biological mortality."
                ),
            }

        # 5. Genuine individual shrinkage / mortality spike
        if growth_val is not None and growth_val <= -25.0 and (med_val is None or med_val > -10.0):
            conds = list(merged_conditions)
            if not any(c in conds for c in ("partial_mortality", "damaged", "dead", "bleached", "diseased")):
                conds.append("partial_mortality")
            med_clause = f" while nursery median grew {med_val:+.1f}%" if med_val is not None else ""
            note_clause = f" Note indicates: {field_note}." if field_note else ""
            return {
                "decision": "urgent_dive_inspect",
                "priority": "critical" if growth_val <= -40.0 else "high",
                "conditions": conds,
                "reason": (
                    f"{coral_code} lost {abs(growth_val):.1f}% planar area{med_clause} with "
                    f"ruler confidence {ruler_conf:.2f} — inspect urgently for breakage or tissue loss.{note_clause}"
                ),
            }

        # 6. Severe health alerts from field note / conditions (diseased or bleached)
        if "diseased" in merged_conditions or "bleached" in merged_conditions:
            tags_str = ", ".join(c for c in merged_conditions if c in ("diseased", "bleached"))
            return {
                "decision": "urgent_dive_inspect",
                "priority": "high",
                "conditions": merged_conditions,
                "reason": (
                    f"{coral_code} shows {tags_str} signs requiring priority dive inspection and "
                    f"nursery-wide stress monitoring."
                ),
            }

        # 7. Open-set possible new coral / replant
        if is_possible_new:
            return {
                "decision": "replant_candidate",
                "priority": "medium",
                "conditions": merged_conditions or ["uncertain"],
                "reason": (
                    f"{coral_code} triggered an open-set Re-ID flag — verify whether this is a "
                    f"newly outplanted fragment or replant cycle before confirming."
                ),
            }

        # 8. Low ruler or Re-ID confidence
        conf_tier = _confidence_tier_word(ruler_conf)
        if ruler_conf < 0.60:
            return {
                "decision": "recalibrate_ruler",
                "priority": "medium",
                "conditions": merged_conditions or ["uncertain"],
                "reason": (
                    f"{coral_code} ruler detection confidence is low ({ruler_conf:.2f} on {ruler_type}); "
                    f"verify scale ticks before accepting area."
                ),
            }
        if reid_conf is not None and reid_conf < 0.55:
            return {
                "decision": "flag_recheck",
                "priority": "medium",
                "conditions": merged_conditions or ["uncertain"],
                "reason": (
                    f"{coral_code} Re-ID match confidence is low ({reid_conf:.2f}); visually confirm "
                    f"fragment identity against prior dive photos."
                ),
            }

        # 9. Moderate decline or mild health warning conditions
        if (growth_val is not None and growth_val <= -10.0) or any(
            c in merged_conditions for c in ("partially_bleached", "damaged", "partial_mortality", "uncertain")
        ):
            conds = merged_conditions or ["uncertain"]
            growth_txt = f" ({growth_val:+.1f}% change)" if growth_val is not None else ""
            return {
                "decision": "flag_recheck",
                "priority": "medium",
                "conditions": conds,
                "reason": (
                    f"{coral_code}{growth_txt} flagged for visual recheck based on "
                    f"{', '.join(conds)} indicators."
                ),
            }

        # 10. Healthy / baseline measurement
        conds = merged_conditions or ["alive_healthy"]
        if growth_val is not None:
            reason = (
                f"{coral_code} shows healthy {growth_val:+.1f}% area progression with {conf_tier} "
                f"scale calibration confidence ({ruler_conf:.2f}) — ready to accept."
            )
        else:
            reason = (
                f"{coral_code} baseline planar area ({float(curr_area):.2f} cm²) calibrated with "
                f"{conf_tier} scale calibration confidence ({ruler_type}, {ruler_conf:.2f}) — ready to accept."
            )
        return {
            "decision": "accept",
            "priority": "low",
            "conditions": conds,
            "reason": reason,
        }

    @staticmethod
    def _enforce_triage_ruler_guardrail(result: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        """Never return `accept` / `low` when automatic ruler confidence is below 75%."""
        raw_rc = ctx.get("ruler_confidence")
        ruler_type = str(ctx.get("ruler_type") or "").strip().lower()
        is_manual = bool(ctx.get("is_ruler_manual", False)) or ruler_type == "manual_two_point"
        if raw_rc is None or is_manual:
            return result

        rc = float(raw_rc)
        if rc >= 0.75:
            return result

        priority_rank = {"low": 0, "medium": 1, "high": 2, "critical": 3}
        out = dict(result)
        was_accept = out.get("decision") == "accept"
        if was_accept:
            out["decision"] = "flag_recheck"
        if priority_rank.get(str(out.get("priority", "low")), 0) < 1:
            out["priority"] = "medium"

        reason = str(out.get("reason") or "").strip()
        pct_int = round(rc * 100)
        tier_lbl = "low" if rc < 0.60 else "medium"
        needs_reason_fix = was_accept or any(
            bad in reason.lower()
            for bad in ("acceptable ruler", "ready to accept", "high scale", "calibrated cleanly")
        ) or not any(tok in reason.lower() for tok in ("verif", "2-pt", "recalibrat", "ruler"))

        if needs_reason_fix:
            growth_pct = ctx.get("growth_pct")
            prev_area = ctx.get("prev_area_cm2")
            curr_area = ctx.get("curr_area_cm2")
            if growth_pct is None and prev_area and curr_area is not None and float(prev_area) > 0:
                growth_pct = ((float(curr_area) - float(prev_area)) / float(prev_area)) * 100.0
            if growth_pct is not None:
                med = ctx.get("nursery_median_growth_pct")
                if med is not None and abs(float(growth_pct) - float(med)) <= 35.0:
                    trend_clause = "tracks the nursery median"
                else:
                    trend_clause = "appears biologically consistent"
                out["reason"] = _humanize_domain_text(
                    f"Growth ({float(growth_pct):+.1f}%) {trend_clause}, but {tier_lbl} ruler confidence "
                    f"({pct_int}%) requires 2-pt ruler verification before export."
                )
            elif curr_area is not None:
                out["reason"] = _humanize_domain_text(
                    f"Baseline planar area ({float(curr_area):.2f} cm²) looks healthy, but {tier_lbl} "
                    f"ruler confidence ({pct_int}%) requires 2-pt ruler verification before export."
                )
            else:
                out["reason"] = _humanize_domain_text(
                    f"{tier_lbl.capitalize()} ruler confidence ({pct_int}%) requires 2-pt ruler "
                    f"verification before export."
                )
        return out

    def triage_measurement(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Run offline measurement triage (local Ollama SLM or deterministic scientific fallback).

        Works strictly from numeric measurements; ``field_note`` is always optional.
        """
        t0 = time.perf_counter()
        normalized_ctx = dict(ctx)
        normalized_ctx.setdefault("field_note", "")

        model_name = self.resolve_ollama_model()
        if model_name is not None:
            raw = self._call_ollama_json(
                model_name,
                _TRIAGE_SYSTEM_PROMPT,
                {"task": "coral_triage", **normalized_ctx},
            )
            if raw is not None:
                decision = str(raw.get("decision", "")).strip()
                priority = str(raw.get("priority", "")).strip()
                raw_conds = raw.get("conditions")
                reason = str(raw.get("reason", "")).strip()
                if (
                    decision in _VALID_DECISIONS
                    and priority in _VALID_PRIORITIES
                    and isinstance(raw_conds, list)
                    and reason
                ):
                    conds = [str(c) for c in raw_conds if str(c) in _VALID_CONDITIONS]
                    if not conds:
                        conds = ["uncertain"] if decision != "accept" else ["alive_healthy"]
                    guarded = self._enforce_triage_ruler_guardrail(
                        {
                            "engine": f"ollama:{model_name}",
                            "decision": decision,
                            "priority": priority,
                            "conditions": conds,
                            "reason": _humanize_domain_text(reason),
                            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        },
                        normalized_ctx,
                    )
                    return guarded

        result = self._deterministic_triage(normalized_ctx)
        return self._enforce_triage_ruler_guardrail(
            {
                "engine": _OFFLINE_FALLBACK_ENGINE,
                "decision": result["decision"],
                "priority": result["priority"],
                "conditions": result["conditions"],
                "reason": _humanize_domain_text(result["reason"]),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
            normalized_ctx,
        )

    def _deterministic_dive_brief(self, overview: dict[str, Any]) -> dict[str, Any]:
        kpis = overview.get("kpis") or {}
        anomalies = overview.get("anomalies") or []
        survival_matrix = overview.get("survival_matrix") or []
        dates = overview.get("dates") or []
        nursery_name = str(overview.get("nursery_name") or "Nursery")

        active = int(kpis.get("active_fragments", 0))
        survival_pct = float(kpis.get("survival_pct", 0.0))
        mean_growth = float(kpis.get("mean_growth_cm2_per_month", 0.0))
        health_alerts = int(kpis.get("health_alerts", 0))
        total_meas = int(kpis.get("total_measurements", 0))

        enriched_anomalies = _enrich_anomalies_with_recovery(overview)
        cal_dips = [a for a in enriched_anomalies if a.get("type") == "calibration_dip"]
        shrinks = [a for a in enriched_anomalies if a.get("type") == "shrinkage_alert"]
        urgent_shrinks = [
            a for a in shrinks if a.get("action_category") not in ("biological_recovery_check", "replant_or_recovery_verify")
        ]
        replant_verify_shrinks = [a for a in shrinks if a.get("action_category") == "replant_or_recovery_verify"]
        recovered_shrinks = [a for a in shrinks if a.get("action_category") == "biological_recovery_check"]
        bleach_spikes = [a for a in enriched_anomalies if a.get("type") == "bleaching_spike"]
        disease_spikes = [a for a in enriched_anomalies if a.get("type") == "disease_spike"]

        # Alert level
        has_critical = (
            any(a.get("severity") == "critical" for a in anomalies)
            or (active > 0 and survival_pct < 75.0)
            or bool(disease_spikes)
        )
        has_elevated = bool(anomalies) or health_alerts > 0 or (active > 0 and survival_pct < 90.0)
        alert_level = "critical" if has_critical else ("elevated" if has_elevated else "normal")

        action_items: list[dict[str, Any]] = []

        if cal_dips:
            dip_dates = sorted({str(a.get("date") or "") for a in cal_dips if a.get("date")})
            dip_slots = sorted({str(a.get("slot_code") or "") for a in cal_dips if a.get("slot_code")})
            lead_dip = cal_dips[0]
            lead_date = str(lead_dip.get("date") or "")
            lead_dip_a = lead_dip.get("dip_area_cm2")
            lead_next_a = lead_dip.get("next_area_cm2")
            lead_prev_d = lead_dip.get("prev_date")
            lead_next_d = lead_dip.get("next_date")
            lead_delta = lead_dip.get("delta_pct")
            if (
                lead_dip_a is not None
                and lead_next_a is not None
                and lead_prev_d
                and lead_next_d
                and lead_delta is not None
            ):
                dip_mo_yr = (
                    f"{_short_month_label(lead_date)} {lead_date[:4]}"
                    if len(lead_date) >= 4
                    else _short_month_label(lead_date)
                )
                prev_mo = _short_month_label(lead_prev_d)
                next_mo = _short_month_label(lead_next_d)
                cal_rationale = (
                    f"{dip_mo_yr} area ({float(lead_dip_a):.2f} cm²) sits {float(lead_delta):+.1f}% "
                    f"below the {prev_mo}–{next_mo} trend before jumping to {float(lead_next_a):.2f} cm² "
                    f"in {next_mo}; audit the 2-pt ruler calibration in Review Workbench."
                )
            else:
                cal_rationale = (
                    "Software QA check: systematic dip vs trend suggests historical scale "
                    "calibration offset rather than underwater mortality."
                )
            action_items.append(
                {
                    "priority": "high",
                    "slot_codes": dip_slots,
                    "action": (
                        f"Audit {', '.join(dip_dates)} 2-pt ruler calibration in Review Workbench "
                        f"before exporting growth metrics"
                    ),
                    "rationale": cal_rationale,
                }
            )

        if urgent_shrinks:
            shrink_slots = sorted({str(a.get("slot_code") or "") for a in urgent_shrinks if a.get("slot_code")})
            frag_word = "fragment" if len(shrink_slots) == 1 else "fragments"
            action_items.append(
                {
                    "priority": "high",
                    "slot_codes": shrink_slots,
                    "action": f"Inspect {frag_word} {', '.join(shrink_slots)} on next dive for breakage or partial mortality",
                    "rationale": "Individual planar area dropped >25% while the rest of the nursery remained positive.",
                }
            )

        for rv in replant_verify_shrinks:
            slot = str(rv.get("slot_code") or "")
            dip_mo = _short_month_label(rv.get("date"))
            next_mo = _short_month_label(rv.get("next_date") or rv.get("latest_date"))
            latest_mo = _short_month_label(rv.get("latest_date"))
            dip_a = rv.get("dip_area_cm2")
            next_a = rv.get("next_area_cm2")
            latest_a = rv.get("latest_area_cm2")
            delta_val = rv.get("delta_pct")
            jump_r = rv.get("next_jump_ratio") or rv.get("jump_ratio")
            delta_txt = f"{float(delta_val):+.1f}%" if delta_val is not None else "sharply"
            jump_txt = f"{float(jump_r):.1f}×" if jump_r is not None else ">=3×"

            if (
                dip_a is not None
                and next_a is not None
                and latest_a is not None
                and abs(float(next_a) - float(latest_a)) > 0.05
            ):
                action_txt = (
                    f"Verify {slot} identity & {dip_mo}→{next_mo} jump "
                    f"({float(dip_a):.2f} → {float(next_a):.2f} → {float(latest_a):.2f} cm²)"
                )
                rationale_txt = (
                    f"{slot} dropped {delta_txt} to {float(dip_a):.2f} cm² in {dip_mo}, then jumped "
                    f"{jump_txt} to {float(next_a):.2f} cm² by {next_mo} (reaching {float(latest_a):.2f} cm² "
                    f"by {latest_mo}); verify coral ID / possible replant before closing the historical alert."
                )
            else:
                span_txt = (
                    f" ({float(dip_a):.2f} → {float(latest_a):.2f} cm²)"
                    if (dip_a is not None and latest_a is not None)
                    else ""
                )
                dip_area_txt = f" to {float(dip_a):.2f} cm²" if dip_a is not None else ""
                end_area_txt = f" to {float(latest_a):.2f} cm²" if latest_a is not None else ""
                action_txt = f"Verify {slot} identity & {dip_mo}→{next_mo} regrowth{span_txt}"
                rationale_txt = (
                    f"{slot} dropped {delta_txt}{dip_area_txt} in {dip_mo}, then jumped "
                    f"{jump_txt}{end_area_txt} by {next_mo}; verify coral ID / possible replant "
                    f"before closing the historical alert."
                )
            action_items.append(
                {
                    "priority": "medium",
                    "slot_codes": [slot] if slot else [],
                    "action": action_txt,
                    "rationale": rationale_txt,
                }
            )

        for rec in recovered_shrinks:
            slot = str(rec.get("slot_code") or "")
            rec_date = str(rec.get("date") or "prior")
            latest_a = rec.get("latest_area_cm2")
            dip_a = rec.get("dip_area_cm2")
            latest_d = str(rec.get("latest_date") or "latest dive")
            area_clause = f" ({float(latest_a):.2f} cm²)" if latest_a is not None else ""
            dip_clause = f"{float(dip_a):.2f} cm² → {float(latest_a):.2f} cm²" if (dip_a is not None and latest_a is not None) else "strong regrowth"
            action_items.append(
                {
                    "priority": "medium",
                    "slot_codes": [slot] if slot else [],
                    "action": f"Log historical {rec_date} fragmentation on {slot} and confirm healthy recovery{area_clause}",
                    "rationale": (
                        f"Fragment {slot} shrank in {rec_date} but recovered strongly ({dip_clause} by {latest_d}) — "
                        f"verify tissue health rather than re-attachment."
                    ),
                }
            )

        if bleach_spikes or disease_spikes:
            affected = sorted(
                {
                    str(s.get("slot_code"))
                    for s in survival_matrix
                    if {"bleached", "partially_bleached", "diseased"} & set(s.get("conditions") or [])
                    and s.get("slot_code")
                }
            )
            action_items.append(
                {
                    "priority": "high",
                    "slot_codes": affected,
                    "action": "Conduct rapid health survey and log water temperature / shading stress",
                    "rationale": "Over 10% of active fragments exhibit bleaching or disease indicators.",
                }
            )

        dead_or_missing = sorted(
            {
                str(s.get("slot_code"))
                for s in survival_matrix
                if s.get("health_severity") in ("dead", "missing") and s.get("slot_code")
            }
        )
        if dead_or_missing:
            cycle_word = "cycle" if len(dead_or_missing) == 1 else "cycles"
            action_items.append(
                {
                    "priority": "medium",
                    "slot_codes": dead_or_missing,
                    "action": f"Close completed slot {cycle_word} and schedule replanting",
                    "rationale": f"{_plural(len(dead_or_missing), 'slot')} marked dead or dislodged in latest survey.",
                }
            )

        top_growers_vel = _compute_top_growers_velocity(overview, limit=3)
        top_grower_codes = [g["slot_code"] for g in top_growers_vel if g["slot_code"]]
        if not top_grower_codes:
            fallback_growers = sorted(
                [s for s in survival_matrix if s.get("growth_pct") is not None and s.get("health_severity") == "healthy"],
                key=lambda s: float(s["growth_pct"]),
                reverse=True,
            )[:3]
            top_grower_codes = [str(s["slot_code"]) for s in fallback_growers if s.get("slot_code")]

        if not action_items:
            action_items.append(
                {
                    "priority": "low",
                    "slot_codes": top_grower_codes,
                    "action": "Continue routine bi-monthly monitoring and assess top growers for outplanting",
                    "rationale": "No anomalies or outbreak spikes detected across current longitudinal records.",
                }
            )

        # Headline
        if total_meas == 0:
            headline = f"{nursery_name}: no measurements recorded yet — import baseline dive photos to begin tracking"
        elif cal_dips:
            headline = (
                f"{nursery_name}: {survival_pct:.1f}% survival ({mean_growth:+.2f} cm²/mo); "
                f"verify {cal_dips[0].get('date', 'session')} ruler calibration"
            )
        elif shrinks or bleach_spikes or disease_spikes:
            headline = (
                f"{nursery_name}: {_plural(len(anomalies), 'priority alert')} detected across "
                f"{_plural(active, 'active fragment')}"
            )
        else:
            headline = (
                f"{nursery_name}: strong {survival_pct:.1f}% survival averaging {mean_growth:+.2f} cm²/month"
            )

        # Concise, complete 2-sentence scientific summary (<= 240 chars, zero truncation)
        if total_meas == 0:
            summary = (
                f"{nursery_name} has no recorded measurements yet. "
                f"Import a baseline dive session to begin longitudinal growth tracking."
            )
        else:
            lead_g = top_growers_vel[0] if top_growers_vel else None
            if lead_g is not None:
                s1 = (
                    f"{nursery_name} tracks {_plural(active, 'coral')} ({survival_pct:.1f}% survival, "
                    f"{mean_growth:+.1f} cm²/mo), led by {lead_g['slot_code']} "
                    f"(+{lead_g['cm2_per_month']:.1f} cm²/mo, {lead_g['first_area']:.1f}→{lead_g['last_area']:.1f} cm²)."
                )
            else:
                s1 = (
                    f"{nursery_name} tracks {_plural(active, 'coral')} across {_plural(total_meas, 'measurement')} "
                    f"({survival_pct:.1f}% survival, {mean_growth:+.1f} cm²/mo)."
                )

            if anomalies:
                details: list[str] = []
                if cal_dips:
                    dip = cal_dips[0]
                    dip_date = str(dip.get("date") or "session")
                    dip_delta = dip.get("delta_pct")
                    if dip_delta is not None:
                        details.append(f"{dip_date} calibration dip ({float(dip_delta):.1f}% vs expected trend)")
                    else:
                        details.append(f"{dip_date} calibration dip vs expected trend")
                if shrinks:
                    s_codes = ", ".join(sorted({str(a.get("slot_code") or "") for a in shrinks if a.get("slot_code")})[:2])
                    s_delta = shrinks[0].get("delta_pct")
                    if len(shrinks) == 1 and s_delta is not None and not (bleach_spikes or disease_spikes):
                        details.append(f"{s_codes} shrinkage ({float(s_delta):.1f}%)")
                    else:
                        details.append(f"{s_codes} shrinkage")
                if bleach_spikes:
                    details.append("bleaching")
                if disease_spikes:
                    details.append("disease")

                if len(details) == 1:
                    detail_txt = details[0]
                elif len(details) == 2:
                    detail_txt = f"{details[0]} and {details[1]}"
                elif details:
                    detail_txt = f"{', '.join(details[:-1])}, and {details[-1]}"
                else:
                    detail_txt = "review flagged items"
                s2 = f"Flagged {_plural(len(anomalies), 'alert')}: {detail_txt}."
            else:
                s2 = (
                    f"No calibration dips or outbreak alerts detected "
                    f"({_plural(health_alerts, 'minor health flag')})."
                )

            summary = f"{s1} {s2}"
            if len(summary) > 240 and lead_g is not None:
                s1_compact = (
                    f"{nursery_name} tracks {_plural(active, 'coral')} ({survival_pct:.1f}% survival, "
                    f"{mean_growth:+.1f} cm²/mo), led by {lead_g['slot_code']} (+{lead_g['cm2_per_month']:.1f} cm²/mo)."
                )
                summary = f"{s1_compact} {s2}"
            if len(summary) > 240:
                s1_short = f"{_plural(active, 'coral')} tracked ({survival_pct:.1f}% survival, {mean_growth:+.1f} cm²/mo)."
                summary = f"{s1_short} {s2}"

        return {
            "headline": headline,
            "alert_level": alert_level,
            "action_items": action_items,
            "summary": summary,
        }

    def generate_dive_brief(self, overview: dict[str, Any]) -> dict[str, Any]:
        """Generate a structured offline dive-team action brief from a chDB analytics overview."""
        t0 = time.perf_counter()

        model_name = self.resolve_ollama_model()
        anomalies_list = list(overview.get("anomalies") or [])
        enriched_anomalies = _enrich_anomalies_with_recovery(overview)
        if model_name is not None:
            exact_flagged_slots = sorted(
                {str(a.get("slot_code")) for a in enriched_anomalies if a.get("slot_code")}
            )
            compact_input = {
                "task": "dive_brief",
                "nursery_name": overview.get("nursery_name", "Nursery"),
                "dates": overview.get("dates", []),
                "kpis": overview.get("kpis", {}),
                "flagged_anomalies_summary": _build_flagged_anomalies_summary(enriched_anomalies),
                "exact_flagged_slot_codes": exact_flagged_slots,
                "anomalies": enriched_anomalies,
                "flagged_slots": [
                    {
                        "slot_code": s.get("slot_code"),
                        "health_severity": s.get("health_severity"),
                        "conditions": s.get("conditions"),
                        "growth_pct": s.get("growth_pct"),
                    }
                    for s in (overview.get("survival_matrix") or [])
                    if s.get("health_severity") != "healthy"
                ][:15],
                "top_growers": _compute_top_growers_velocity(overview, limit=5),
            }
            raw = self._call_ollama_json(
                model_name,
                _BRIEF_SYSTEM_PROMPT,
                compact_input,
                timeout_s=max(self.brief_timeout_s, 30.0),
            )
            if raw is not None:
                headline = _sanitize_brief_text(str(raw.get("headline", "")).strip(), enriched_anomalies)
                alert_level = str(raw.get("alert_level", "")).strip()
                summary = _sanitize_brief_text(str(raw.get("summary", "")).strip(), enriched_anomalies)
                raw_items = raw.get("action_items")
                if (
                    headline
                    and alert_level in _VALID_ALERT_LEVELS
                    and summary
                    and isinstance(raw_items, list)
                ):
                    clean_items: list[dict[str, Any]] = []
                    for item in raw_items:
                        if not isinstance(item, dict):
                            continue
                        prio = str(item.get("priority", "medium")).strip().lower()
                        if prio not in _VALID_ACTION_PRIORITIES:
                            prio = "medium"
                        slots = [str(x) for x in (item.get("slot_codes") or []) if x]
                        action = _sanitize_brief_text(str(item.get("action", "")).strip(), enriched_anomalies)
                        rationale = _sanitize_brief_text(str(item.get("rationale", "")).strip(), enriched_anomalies)
                        if action:
                            clean_items.append(
                                {
                                    "priority": prio,
                                    "slot_codes": slots,
                                    "action": action,
                                    "rationale": rationale,
                                }
                            )
                    if clean_items:
                        return {
                            "engine": f"ollama:{model_name}",
                            "headline": headline,
                            "alert_level": alert_level,
                            "action_items": clean_items,
                            "summary": summary,
                            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        }

        result = self._deterministic_dive_brief(overview)
        sanitized_items = [
            {
                "priority": item["priority"],
                "slot_codes": item["slot_codes"],
                "action": _sanitize_brief_text(item["action"], enriched_anomalies),
                "rationale": _sanitize_brief_text(item["rationale"], enriched_anomalies),
            }
            for item in result["action_items"]
        ]
        return {
            "engine": _OFFLINE_FALLBACK_ENGINE,
            "headline": _sanitize_brief_text(result["headline"], enriched_anomalies),
            "alert_level": result["alert_level"],
            "action_items": sanitized_items,
            "summary": _sanitize_brief_text(result["summary"], enriched_anomalies),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


_slm_lock = threading.Lock()
_default_slm_adapter: OfflineSLMAdapter | None = None


def get_slm_adapter(settings: Settings | None = None) -> OfflineSLMAdapter:
    """Return process-wide lazy singleton OfflineSLMAdapter (rebuilt if settings change)."""
    global _default_slm_adapter
    with _slm_lock:
        if settings is not None:
            if _default_slm_adapter is None or _default_slm_adapter.settings is not settings:
                _default_slm_adapter = OfflineSLMAdapter(settings=settings)
            return _default_slm_adapter
        if _default_slm_adapter is None:
            _default_slm_adapter = OfflineSLMAdapter(settings=get_settings())
        return _default_slm_adapter
