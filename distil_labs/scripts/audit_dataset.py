#!/usr/bin/env python3
"""Audit and optionally clean a Distil Labs generated Dataset split (train.jsonl)."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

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


def check_row(row: dict[str, Any]) -> tuple[bool, str | None, dict[str, Any]]:
    meta: dict[str, Any] = {}
    msgs = row.get("messages", [])
    user_msgs = [m for m in msgs if m.get("role") == "user"]
    asst_msgs = [m for m in msgs if m.get("role") == "assistant"]
    if not user_msgs or not asst_msgs:
        return False, "missing user or assistant message", meta

    inp_str = user_msgs[-1]["content"]
    out_str = asst_msgs[-1]["content"]

    try:
        inp = json.loads(inp_str)
    except Exception as e:
        return False, f"invalid input JSON: {e}", meta

    try:
        out = json.loads(out_str)
    except Exception as e:
        return False, f"invalid output JSON: {e}", meta

    if not isinstance(inp, dict) or not isinstance(out, dict):
        return False, "input or output is not a JSON object", meta

    task = inp.get("task")
    meta["task"] = task

    if task == "coral_triage":
        req_in = {
            "task", "coral_code", "dive_date", "prev_area_cm2", "curr_area_cm2",
            "growth_pct", "nursery_median_growth_pct", "ruler_type",
            "ruler_confidence", "reid_confidence", "is_possible_new",
            "is_duplicate", "field_note",
        }
        missing_in = req_in - set(inp.keys())
        if missing_in:
            return False, f"missing input keys: {sorted(missing_in)}", meta
        if inp["ruler_type"] not in VALID_RULER_TYPES:
            return False, f"bad ruler_type: {inp['ruler_type']}", meta
        prev_a = inp["prev_area_cm2"]
        curr_a = inp["curr_area_cm2"]
        gpct = inp["growth_pct"]
        if isinstance(prev_a, (int, float)) and prev_a > 0:
            if not isinstance(curr_a, (int, float)) or not isinstance(gpct, (int, float)):
                return False, "non-numeric area/growth", meta
            expected = round((curr_a - prev_a) / prev_a * 100.0, 1)
            if abs(gpct - expected) > 0.5:
                return False, f"growth_pct mismatch: {gpct} vs {expected}", meta

        req_out = {"decision", "priority", "conditions", "reason"}
        if set(out.keys()) != req_out:
            return False, f"bad output keys: {sorted(out.keys())}", meta
        if out["decision"] not in VALID_DECISIONS:
            return False, f"bad decision: {out['decision']}", meta
        if out["priority"] not in VALID_PRIORITIES:
            return False, f"bad priority: {out['priority']}", meta
        conds = out["conditions"]
        if not isinstance(conds, list) or not conds or not set(conds).issubset(VALID_CONDITIONS):
            return False, f"bad conditions: {conds}", meta
        if not isinstance(out["reason"], str) or len(out["reason"].strip()) < 10:
            return False, "short/missing reason", meta

        meta["label"] = out["decision"]
        meta["priority"] = out["priority"]
        meta["empty_note"] = (inp.get("field_note", "") == "")
        return True, None, meta

    elif task == "dive_brief":
        req_in = {
            "task", "nursery_name", "period", "active_fragments", "survival_pct",
            "mean_growth_cm2_mo", "bleaching_pct", "disease_pct",
            "anomalies", "top_growers", "flagged_slots",
        }
        missing_in = req_in - set(inp.keys())
        if missing_in:
            return False, f"missing brief input keys: {sorted(missing_in)}", meta
        req_out = {"headline", "alert_level", "action_items", "summary"}
        if set(out.keys()) != req_out:
            return False, f"bad brief output keys: {sorted(out.keys())}", meta
        if out["alert_level"] not in VALID_ALERT_LEVELS:
            return False, f"bad alert_level: {out['alert_level']}", meta
        items = out["action_items"]
        if not isinstance(items, list) or not (1 <= len(items) <= 5):
            return False, "bad action_items count", meta
        for item in items:
            if not isinstance(item, dict) or set(item.keys()) != {"priority", "slot_codes", "action", "rationale"}:
                return False, "bad action_item keys", meta
            if item["priority"] not in VALID_ACTION_PRIORITIES:
                return False, f"bad action priority: {item['priority']}", meta
            if not isinstance(item["slot_codes"], list) or not item["slot_codes"]:
                return False, "empty slot_codes", meta
            for code in item["slot_codes"]:
                if code != "ALL" and str(code) not in inp_str:
                    return False, f"hallucinated slot_code: {code}", meta
        meta["label"] = out["alert_level"]
        return True, None, meta

    return False, f"unknown task: {task}", meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("--skip-first", type=int, default=0, help="Skip parent seed rows")
    parser.add_argument("--write-clean", type=Path, default=None, help="Optional path to write only valid rows")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    subset = rows[args.skip_first:]

    valid_rows = []
    reasons = Counter()
    tasks = Counter()
    triage_decisions = Counter()
    brief_alerts = Counter()
    empty_notes = 0
    triage_valid = 0

    for row in subset:
        ok, err, meta = check_row(row)
        if ok:
            valid_rows.append(row)
            tasks[meta["task"]] += 1
            if meta["task"] == "coral_triage":
                triage_valid += 1
                triage_decisions[meta["label"]] += 1
                if meta.get("empty_note"):
                    empty_notes += 1
            else:
                brief_alerts[meta["label"]] += 1
        else:
            reasons[err or "unknown"] += 1

    print(f"Audited {len(subset)} rows (skipped {args.skip_first}): {len(valid_rows)}/{len(subset)} valid ({100*len(valid_rows)/max(1,len(subset)):.1f}%)")
    print(f"  Tasks: {dict(tasks)}")
    print(f"  Triage decisions: {dict(triage_decisions)}")
    print(f"  Triage empty field_note: {empty_notes}/{triage_valid} ({100*empty_notes/max(1,triage_valid):.1f}%)")
    print(f"  Brief alerts: {dict(brief_alerts)}")
    if reasons:
        print("  Top rejection reasons:")
        for k, v in reasons.most_common(10):
            print(f"    {v:4d}x {k}")

    if args.write_clean is not None:
        all_clean = rows[:args.skip_first] + valid_rows
        args.write_clean.parent.mkdir(parents=True, exist_ok=True)
        args.write_clean.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in all_clean) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {len(all_clean)} clean rows to {args.write_clean}")


if __name__ == "__main__":
    main()
