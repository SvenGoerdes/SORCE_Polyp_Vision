#!/usr/bin/env python3
"""Offline end-to-end evaluator for SORCE Coral Triage via Ollama OpenAI-compatible API.

Queries http://127.0.0.1:11434/v1/chat/completions on distil_labs/data/test.jsonl
and reports strict JSON validity, schema compliance, decision/alert accuracy,
priority accuracy, Kara condition Jaccard/exact match, slot-code grounding, and latency.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEST_FILE = ROOT / "data" / "test.jsonl"
DEFAULT_JOB_DESC = ROOT / "data" / "job_description.json"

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
VALID_ALERT_LEVELS = {"normal", "elevated", "critical"}
VALID_ACTION_PRIORITIES = {"high", "medium", "low"}


def score_prediction(inp_str: str, gold: dict[str, Any], pred_text: str) -> dict[str, Any]:
    inp = json.loads(inp_str)
    task = inp["task"]
    res: dict[str, Any] = {
        "task": task,
        "valid_json": False,
        "schema_valid": False,
        "primary_exact": False,
        "priority_exact": None,
        "condition_jaccard": None,
        "hallucinated_slots": 0,
        "error": None,
    }

    cleaned = pred_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(line for line in lines if not line.strip().startswith("```")).strip()

    try:
        pred = json.loads(cleaned)
    except Exception as exc:
        res["error"] = f"JSON parse error: {exc}"
        return res

    if not isinstance(pred, dict):
        res["error"] = "Output is not a JSON object"
        return res

    res["valid_json"] = True

    if task == "coral_triage":
        req_keys = {"decision", "priority", "conditions", "reason"}
        schema_ok = (
            set(pred.keys()) == req_keys
            and pred.get("decision") in VALID_DECISIONS
            and pred.get("priority") in VALID_PRIORITIES
            and isinstance(pred.get("conditions"), list)
            and len(pred["conditions"]) >= 1
            and set(pred["conditions"]).issubset(VALID_CONDITIONS)
            and isinstance(pred.get("reason"), str)
            and len(pred["reason"].strip()) > 5
        )
        res["schema_valid"] = schema_ok
        res["primary_exact"] = pred.get("decision") == gold["decision"]
        res["priority_exact"] = pred.get("priority") == gold["priority"]
        if isinstance(pred.get("conditions"), list):
            p_set = set(pred["conditions"])
            g_set = set(gold["conditions"])
            res["condition_jaccard"] = len(p_set & g_set) / max(1, len(p_set | g_set))
        else:
            res["condition_jaccard"] = 0.0
        res["gold_label"] = gold["decision"]
        res["pred_label"] = pred.get("decision")

    elif task == "dive_brief":
        req_keys = {"headline", "alert_level", "action_items", "summary"}
        items = pred.get("action_items")
        items_ok = isinstance(items, list) and 1 <= len(items) <= 5
        hallucinated = 0
        if items_ok:
            for item in items:
                if not (
                    isinstance(item, dict)
                    and set(item.keys()) == {"priority", "slot_codes", "action", "rationale"}
                    and item.get("priority") in VALID_ACTION_PRIORITIES
                    and isinstance(item.get("slot_codes"), list)
                    and len(item["slot_codes"]) >= 1
                ):
                    items_ok = False
                else:
                    for code in item["slot_codes"]:
                        if code != "ALL" and str(code) not in inp_str:
                            hallucinated += 1
        schema_ok = (
            set(pred.keys()) == req_keys
            and pred.get("alert_level") in VALID_ALERT_LEVELS
            and isinstance(pred.get("headline"), str)
            and len(pred["headline"].strip()) > 5
            and isinstance(pred.get("summary"), str)
            and len(pred["summary"].strip()) > 10
            and items_ok
        )
        res["schema_valid"] = schema_ok
        res["primary_exact"] = pred.get("alert_level") == gold["alert_level"]
        res["hallucinated_slots"] = hallucinated
        res["gold_label"] = gold["alert_level"]
        res["pred_label"] = pred.get("alert_level")

    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate SORCE Coral Triage model on Ollama.")
    parser.add_argument("--model", default="sorce-coral-triage", help="Ollama model name")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1", help="OpenAI-compatible base URL")
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST_FILE)
    parser.add_argument("--job-desc", type=Path, default=DEFAULT_JOB_DESC)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report output path")
    parser.add_argument("--no-system", action="store_true", help="Omit system prompt (use Modelfile SYSTEM)")
    parser.add_argument("--no-json-mode", action="store_true", help="Omit response_format json_object")
    args = parser.parse_args()

    system_prompt = json.loads(args.job_desc.read_text(encoding="utf-8"))["task_description"]
    rows = [json.loads(line) for line in args.test_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    results: list[dict[str, Any]] = []
    latencies_ms: list[float] = []

    with httpx.Client(timeout=120.0) as client:
        for idx, row in enumerate(rows):
            inp_str = row["messages"][0]["content"]
            gold = json.loads(row["messages"][1]["content"])

            messages = []
            if not args.no_system:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": inp_str})

            payload: dict[str, Any] = {
                "model": args.model,
                "messages": messages,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
            }
            if not args.no_json_mode:
                payload["response_format"] = {"type": "json_object"}
            t0 = time.perf_counter()
            resp = client.post(f"{args.base_url}/chat/completions", json=payload)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            resp.raise_for_status()
            pred_text = resp.json()["choices"][0]["message"]["content"]

            scored = score_prediction(inp_str, gold, pred_text)
            scored["index"] = idx
            scored["latency_ms"] = round(dt_ms, 1)
            scored["prediction_raw"] = pred_text
            results.append(scored)
            latencies_ms.append(dt_ms)

            status = "PASS" if (scored["schema_valid"] and scored["primary_exact"]) else "FAIL"
            print(
                f"[{idx+1:02d}/{len(rows)}] {status} | {scored['task']:12s} | "
                f"gold={scored.get('gold_label')} pred={scored.get('pred_label')} | "
                f"schema={scored['schema_valid']} | {dt_ms:.0f} ms"
            )

    n = len(results)
    triage_rows = [r for r in results if r["task"] == "coral_triage"]
    brief_rows = [r for r in results if r["task"] == "dive_brief"]

    summary = {
        "model": args.model,
        "base_url": args.base_url,
        "total_examples": n,
        "json_valid_pct": round(100.0 * sum(r["valid_json"] for r in results) / n, 1),
        "schema_valid_pct": round(100.0 * sum(r["schema_valid"] for r in results) / n, 1),
        "overall_primary_accuracy_pct": round(100.0 * sum(r["primary_exact"] for r in results) / n, 1),
        "triage_decision_accuracy_pct": round(
            100.0 * sum(r["primary_exact"] for r in triage_rows) / max(1, len(triage_rows)), 1
        ),
        "triage_priority_accuracy_pct": round(
            100.0 * sum(bool(r["priority_exact"]) for r in triage_rows) / max(1, len(triage_rows)), 1
        ),
        "triage_condition_jaccard": round(
            sum(r["condition_jaccard"] or 0.0 for r in triage_rows) / max(1, len(triage_rows)), 3
        ),
        "brief_alert_accuracy_pct": round(
            100.0 * sum(r["primary_exact"] for r in brief_rows) / max(1, len(brief_rows)), 1
        ),
        "brief_hallucinated_slots_total": sum(r["hallucinated_slots"] for r in brief_rows),
        "median_latency_ms": round(sorted(latencies_ms)[n // 2], 1),
        "mean_latency_ms": round(sum(latencies_ms) / n, 1),
    }

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Saved report to {args.out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
