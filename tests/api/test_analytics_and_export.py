"""Comprehensive tests for chDB/SQLite analytics, offline SLM triage & brief,
CPCe Excel/CSV exporter round-trip, and real SORCE demo seed/reset.
"""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import openpyxl
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from polyp_vision.api.analytics import (
    MEASUREMENTS_PARQUET_FILENAME,
    get_analytics_overview,
    refresh_parquet_snapshot,
)
from polyp_vision.api.config import Settings
from polyp_vision.api.db import (
    get_db,
    get_or_create_default_structure,
    make_fragment_uid,
    utc_now_iso,
)
from polyp_vision.api.exporter import (
    build_export_preview,
    export_cpce_xlsx,
    export_longitudinal_csv,
)
from polyp_vision.api.main import create_app
from polyp_vision.api.slm import OfflineSLMAdapter, get_slm_adapter
from polyp_vision.dataset import load_ground_truth_excel


@pytest.fixture
def isolated_app(tmp_path: Path):
    data_dir = tmp_path / "runtime_data"
    settings = Settings(
        data_dir=data_dir,
        allowed_roots=[REPO_ROOT, REPO_ROOT / "Data", data_dir],
        api_token=None,
        gemini_api_key=None,
        slm_url="http://127.0.0.1:19998/v1",  # guaranteed closed local port -> offline fallback
        slm_model="sorce-coral-triage",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        yield client, settings


def _seed_synthetic_longitudinal_db(db_path: Path) -> dict[str, int]:
    """Populate a rich longitudinal dataset with replants, Sep calibration dip,
    individual shrinkage, bleaching/disease alerts, and a duplicate row.
    """
    now = utc_now_iso()
    with get_db(db_path) as conn:
        n_cur = conn.execute(
            "INSERT INTO nurseries (name, site, default_species, notes, created_at) VALUES (?, ?, ?, '', ?)",
            ("Lombok Test Nursery", "Sunken Dawa", "Acropora millepora", now),
        )
        nursery_id = int(n_cur.lastrowid)
        struct_id, struct_name = get_or_create_default_structure(conn, nursery_id, "Rope A")

        # Create slots: B1 cycle 1 (replanted) + B1 cycle 2 (active), B2, C2, D4, E1
        def _add_slot(code: str, cycle: int, status: str, species: str = "Acropora millepora") -> int:
            uid = make_fragment_uid(nursery_id, struct_name, code, cycle)
            cur = conn.execute(
                """
                INSERT INTO coral_slots (
                    nursery_id, structure_id, slot_code, replant_cycle, fragment_uid,
                    species, status, notes, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, '', ?, ?)
                """,
                (nursery_id, struct_id, code, cycle, uid, species, status, now, now),
            )
            return int(cur.lastrowid)

        b1_c1 = _add_slot("B1", 1, "replanted")
        b1_c2 = _add_slot("B1", 2, "active")
        b2 = _add_slot("B2", 1, "active")
        c2 = _add_slot("C2", 1, "active")
        d4 = _add_slot("D4", 1, "active", species="Pocillopora damicornis")
        e1 = _add_slot("E1", 1, "dead")

        # Create 4 monitoring sessions
        dates = ["2025-05-01", "2025-07-01", "2025-09-01", "2025-11-01"]
        session_ids: dict[str, int] = {}
        for idx, d in enumerate(dates):
            cur = conn.execute(
                """
                INSERT INTO monitoring_sessions (
                    nursery_id, dive_date, source_folder, is_new_nursery_baseline,
                    seg_model, ruler_hint, reid_engine, status, notes, created_at
                ) VALUES (?, ?, '', ?, 'isnet', 'blue_slate', 'winner_lite_89mb', 'completed', '', ?)
                """,
                (nursery_id, d, 1 if idx == 0 else 0, now),
            )
            session_ids[d] = int(cur.lastrowid)

        def _add_meas(
            date: str,
            slot_id: int,
            filename: str,
            area: float,
            *,
            review_status: str = "accepted",
            conditions: list[str] | None = None,
            is_duplicate: int = 0,
            md5: str | None = None,
            triage: dict[str, Any] | None = None,
            notes: str = "",
        ) -> int:
            cur = conn.execute(
                """
                INSERT INTO measurements (
                    session_id, nursery_id, slot_id, filename, source_path, md5_hash,
                    is_duplicate, img_width, img_height, ruler_type, px_per_cm,
                    ruler_confidence, is_ruler_manual, seg_model, area_px, area_cm2,
                    is_mask_edited, review_status, conditions_json, triage_json, notes,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1000, 800, 'blue_slate', 200.0, 0.92, 0, 'isnet', ?, ?, 0, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_ids[date],
                    nursery_id,
                    slot_id,
                    filename,
                    f"/tmp/{filename}",
                    md5 or f"md5-{date}-{slot_id}-{is_duplicate}",
                    is_duplicate,
                    int(area * 40000),
                    area,
                    review_status,
                    json.dumps(conditions if conditions is not None else ["alive_healthy"]),
                    json.dumps(triage) if triage is not None else None,
                    notes,
                    now,
                    now,
                ),
            )
            return int(cur.lastrowid)

        # May -> Jul healthy growth; Sep systematic -30% calibration dip across all corals;
        # Nov rebounds strongly except D4 which shrinks -40% individually!
        _add_meas("2025-05-01", b1_c1, "B1_may.JPG", 12.0)
        _add_meas("2025-07-01", b1_c1, "B1_jul.JPG", 20.0)
        # Replanted into B1 cycle 2 starting Sep -> Nov
        _add_meas("2025-09-01", b1_c2, "B1_sep.JPG", 8.0)
        _add_meas("2025-11-01", b1_c2, "B1_nov.JPG", 14.5)

        _add_meas("2025-05-01", b2, "B2_may.JPG", 10.0)
        _add_meas("2025-07-01", b2, "B2_jul.JPG", 16.0)
        _add_meas("2025-09-01", b2, "B2_sep.JPG", 11.0, review_status="flagged", notes="Check ruler")
        _add_meas("2025-11-01", b2, "B2_nov.JPG", 26.0, conditions=["bleached"])

        _add_meas("2025-05-01", c2, "C2_may.JPG", 9.0)
        _add_meas("2025-07-01", c2, "C2_jul.JPG", 15.0)
        _add_meas("2025-09-01", c2, "C2_sep.JPG", 10.2, review_status="flagged")
        _add_meas("2025-11-01", c2, "C2_nov.JPG", 24.0, conditions=["diseased"])

        _add_meas("2025-05-01", d4, "D4_may.JPG", 14.0)
        _add_meas("2025-07-01", d4, "D4_jul.JPG", 22.0)
        _add_meas("2025-09-01", d4, "D4_sep.JPG", 15.0, review_status="flagged")
        # Individual drop in Nov while B1#2/B2/C2 grow >80% from Sep
        _add_meas("2025-11-01", d4, "D4_nov.JPG", 9.0, conditions=["damaged", "partial_mortality"])

        _add_meas("2025-05-01", e1, "E1_may.JPG", 11.0)
        _add_meas("2025-07-01", e1, "E1_jul.JPG", 10.5, conditions=["dead"])

        # Add a duplicate measurement in Nov that should be excluded by default
        _add_meas("2025-11-01", b2, "B2_nov_dup.JPG", 11.0, is_duplicate=1, review_status="flagged")

        return {
            "nursery_id": nursery_id,
            "structure_id": struct_id,
            "b1_c1": b1_c1,
            "b1_c2": b1_c2,
        }


def test_chdb_and_sqlite_parity_replant_split_and_anomalies(isolated_app) -> None:
    client, settings = isolated_app
    ids = _seed_synthetic_longitudinal_db(settings.db_path)

    with get_db(settings.db_path) as conn:
        pq_path = refresh_parquet_snapshot(conn, settings=settings)
        assert pq_path == settings.resolved_data_dir / MEASUREMENTS_PARQUET_FILENAME
        assert pq_path.is_file()

        chdb_res = get_analytics_overview(conn, nursery_id=ids["nursery_id"], use_chdb=True, settings=settings)
        sqlite_res = get_analytics_overview(conn, nursery_id=ids["nursery_id"], use_chdb=False, settings=settings)

    assert chdb_res["engine"] == "chdb"
    assert sqlite_res["engine"] == "sqlite"

    # Both engines must return identical JSON payloads (aside from "engine")
    chdb_cmp = {k: v for k, v in chdb_res.items() if k != "engine"}
    sqlite_cmp = {k: v for k, v in sqlite_res.items() if k != "engine"}
    assert chdb_cmp == sqlite_cmp

    # Replant series split cleanly: B1#1 vs B1#2
    labels = [s["series_label"] for s in chdb_res["series"]]
    assert "B1#1" in labels
    assert "B1#2" in labels
    b1_1 = next(s for s in chdb_res["series"] if s["series_label"] == "B1#1")
    b1_2 = next(s for s in chdb_res["series"] if s["series_label"] == "B1#2")
    assert [p["date"] for p in b1_1["points"]] == ["2025-05-01", "2025-07-01"]
    assert [p["date"] for p in b1_2["points"]] == ["2025-09-01", "2025-11-01"]

    # KPIs & duplicate exclusion (18 unique measurements; 19th is duplicate)
    kpis = chdb_res["kpis"]
    assert kpis["total_measurements"] == 18
    assert kpis["active_fragments"] == 4  # b1_c2, b2, c2, d4 (b1_c1=replanted, e1=dead)
    assert kpis["survival_pct"] == 80.0  # 4 alive / 5 non-replanted tracked slots
    assert kpis["health_alerts"] >= 4  # b2 bleached, c2 diseased, d4 damaged/partial_mortality, e1 dead

    # Anomalies: Sep 2025 calibration_dip, Nov D4 shrinkage_alert, bleaching_spike, disease_spike
    anomaly_types = {a["type"] for a in chdb_res["anomalies"]}
    assert "calibration_dip" in anomaly_types
    assert "shrinkage_alert" in anomaly_types
    assert "bleaching_spike" in anomaly_types
    assert "disease_spike" in anomaly_types
    assert kpis["anomaly_count"] == len(chdb_res["anomalies"])

    cal_dip = next(a for a in chdb_res["anomalies"] if a["type"] == "calibration_dip")
    assert cal_dip["label"] == "Calibration Dip"
    assert cal_dip["date"] == "2025-09-01"
    assert cal_dip["delta_pct"] < -20.0

    shrink = next(a for a in chdb_res["anomalies"] if a["type"] == "shrinkage_alert")
    assert shrink["label"] == "Shrinkage Alert"
    assert shrink["slot_code"] == "D4"
    assert shrink["date"] == "2025-11-01"
    assert shrink["delta_pct"] <= -25.0

    # Verify HTTP endpoint GET /api/analytics/overview + species filter
    r = client.get(f"/api/analytics/overview?nursery_id={ids['nursery_id']}")
    assert r.status_code == 200
    assert r.json() == chdb_res

    r_sp = client.get(f"/api/analytics/overview?nursery_id={ids['nursery_id']}&species=Pocillopora+damicornis")
    assert r_sp.status_code == 200
    assert [s["slot_code"] for s in r_sp.json()["series"]] == ["D4"]


def test_offline_slm_triage_with_and_without_notes_and_dive_brief(isolated_app) -> None:
    client, settings = isolated_app
    ids = _seed_synthetic_longitudinal_db(settings.db_path)
    adapter = get_slm_adapter(settings)

    # 1. Systematic Sep-2025 calibration dip WITHOUT field_note -> recalibrate_ruler
    res_cal = adapter.triage_measurement(
        {
            "coral_code": "B2",
            "dive_date": "2025-09-01",
            "prev_area_cm2": 16.0,
            "curr_area_cm2": 10.4,
            "growth_pct": -35.0,
            "nursery_median_growth_pct": -31.0,
            "ruler_type": "blue_slate",
            "ruler_confidence": 0.76,
            "reid_confidence": 0.91,
            "is_possible_new": False,
            "is_duplicate": False,
        }
    )
    assert res_cal["engine"] == "offline-rules:qwen3-fallback"
    assert res_cal["decision"] == "recalibrate_ruler"
    assert res_cal["priority"] == "high"
    assert isinstance(res_cal["latency_ms"], float)

    # 2. Genuine individual loss WITHOUT field_note -> urgent_dive_inspect
    res_loss = adapter.triage_measurement(
        {
            "coral_code": "D4",
            "dive_date": "2025-11-01",
            "prev_area_cm2": 22.0,
            "curr_area_cm2": 12.1,
            "growth_pct": -45.0,
            "nursery_median_growth_pct": 15.0,
            "ruler_type": "blue_slate",
            "ruler_confidence": 0.95,
            "reid_confidence": 0.92,
            "is_possible_new": False,
            "is_duplicate": False,
            "field_note": "",
        }
    )
    assert res_loss["decision"] == "urgent_dive_inspect"
    assert res_loss["priority"] == "critical"
    assert "partial_mortality" in res_loss["conditions"]

    # 3. Duplicate photo -> flag_recheck
    res_dup = adapter.triage_measurement(
        {
            "coral_code": "C3",
            "curr_area_cm2": 18.0,
            "is_duplicate": True,
        }
    )
    assert res_dup["decision"] == "flag_recheck"

    # 4. Low Re-ID confidence -> flag_recheck
    res_low_reid = adapter.triage_measurement(
        {
            "coral_code": "C2",
            "curr_area_cm2": 20.0,
            "ruler_confidence": 0.94,
            "reid_confidence": 0.38,
        }
    )
    assert res_low_reid["decision"] == "flag_recheck"

    # 5. Healthy growth WITHOUT field_note -> accept; verify verbal confidence tier matches numeric score
    res_ok = adapter.triage_measurement(
        {
            "coral_code": "B1",
            "prev_area_cm2": 20.0,
            "curr_area_cm2": 26.0,
            "growth_pct": 30.0,
            "nursery_median_growth_pct": 22.0,
            "ruler_type": "grid_slate",
            "ruler_confidence": 0.96,
            "reid_confidence": 0.93,
        }
    )
    assert res_ok["decision"] == "accept"
    assert res_ok["priority"] == "low"
    assert res_ok["conditions"] == ["alive_healthy"]
    assert "high scale calibration confidence (0.96)" in res_ok["reason"]

    # 5b. Auto ruler confidence < 0.75 (e.g. 0.68) must enforce flag_recheck + medium priority + 2-pt verify note
    res_mod_low = adapter.triage_measurement(
        {
            "coral_code": "E2",
            "prev_area_cm2": 24.0,
            "curr_area_cm2": 31.0,
            "growth_pct": 29.2,
            "nursery_median_growth_pct": 20.0,
            "ruler_type": "grid_slate",
            "ruler_confidence": 0.68,
            "reid_confidence": 0.88,
        }
    )
    assert res_mod_low["decision"] == "flag_recheck"
    assert res_mod_low["priority"] == "medium"
    assert res_mod_low["conditions"] == ["alive_healthy"]
    assert "68%" in res_mod_low["reason"] and "2-pt ruler verification" in res_mod_low["reason"]
    assert "high scale calibration confidence" not in res_mod_low["reason"]

    # 5c. Moderate confidence >= 0.75 (e.g. 0.80) accepts cleanly and reads "moderate", NEVER "high"
    res_mod_ok = adapter.triage_measurement(
        {
            "coral_code": "E2",
            "prev_area_cm2": 24.0,
            "curr_area_cm2": 31.0,
            "growth_pct": 29.2,
            "nursery_median_growth_pct": 20.0,
            "ruler_type": "grid_slate",
            "ruler_confidence": 0.80,
            "reid_confidence": 0.88,
        }
    )
    assert res_mod_ok["decision"] == "accept"
    assert "moderate scale calibration confidence (0.80)" in res_mod_ok["reason"]
    assert "high scale calibration confidence" not in res_mod_ok["reason"]

    # 6. WITH optional field_note parsing
    res_note = adapter.triage_measurement(
        {
            "coral_code": "C6",
            "prev_area_cm2": 18.0,
            "curr_area_cm2": 17.5,
            "growth_pct": -2.8,
            "nursery_median_growth_pct": 12.0,
            "ruler_type": "blue_slate",
            "ruler_confidence": 0.95,
            "field_note": "White band disease lesion on upper branches and pale tips",
        }
    )
    assert res_note["decision"] == "urgent_dive_inspect"
    assert "diseased" in res_note["conditions"]
    assert "partially_bleached" in res_note["conditions"]

    # 7. Dive brief endpoint works 100% offline with clean singular/plural grammar & cm²/mo velocity
    r_brief = client.post("/api/analytics/brief", json={"nursery_id": ids["nursery_id"]})
    assert r_brief.status_code == 200
    brief = r_brief.json()
    assert brief["engine"] == "offline-rules:qwen3-fallback"
    assert brief["alert_level"] in ("elevated", "critical")
    assert brief["headline"]
    assert brief["summary"]
    assert len(brief["action_items"]) >= 2
    assert all(
        {"priority", "slot_codes", "action", "rationale"} <= set(item.keys())
        for item in brief["action_items"]
    )
    # Single shrinkage slot D4 -> singular "Inspect fragment D4" (not "fragments D4")
    shrink_item = next(item for item in brief["action_items"] if "D4" in item["slot_codes"])
    assert "Inspect fragment D4 " in shrink_item["action"]
    assert "Inspect fragments D4" not in shrink_item["action"]
    # Single dead slot E1 -> singular "1 slot marked dead" & "slot cycle"
    dead_item = next(item for item in brief["action_items"] if "E1" in item["slot_codes"])
    assert "slot cycle " in dead_item["action"]
    assert "1 slot marked dead" in dead_item["rationale"]
    # Top healthy growers reported via monthly velocity (cm²/mo, baseline→latest cm²), concise <= 240 chars,
    # and calibration dip explicitly phrased as "vs expected trend"
    assert len(brief["summary"]) <= 240
    assert "cm²/mo," in brief["summary"]
    assert "→" in brief["summary"]
    assert "vs expected trend" in brief["summary"]

    # Also verify plural grammar, calibration dip trend phrasing, and <= 240 char concise 2-sentence summary
    plural_brief = adapter.generate_dive_brief(
        {
            "nursery_name": "SORCE Nursery — Rope A",
            "dates": ["2025-05-01", "2026-03-01"],
            "kpis": {
                "active_fragments": 13,
                "survival_pct": 100.0,
                "mean_growth_cm2_per_month": 8.4,
                "health_alerts": 0,
                "total_measurements": 60,
            },
            "series": [
                {
                    "slot_id": 1,
                    "slot_code": "C2",
                    "points": [
                        {"date": "2025-05-01", "area_cm2": 4.6},
                        {"date": "2026-03-01", "area_cm2": 107.2},
                    ],
                }
            ],
            "survival_matrix": [
                {"slot_id": 1, "slot_code": "C2", "health_severity": "healthy", "growth_pct": 2230.4}
            ],
            "anomalies": [
                {
                    "type": "calibration_dip",
                    "severity": "warning",
                    "date": "2025-07-01",
                    "slot_code": "B1",
                    "delta_pct": -19.1,
                    "message": "Systematic dip",
                },
                {"type": "shrinkage_alert", "severity": "warning", "slot_code": "E4", "delta_pct": -28.4, "message": "E4 shrank"},
                {"type": "shrinkage_alert", "severity": "warning", "slot_code": "B2", "delta_pct": -31.0, "message": "B2 shrank"},
            ],
        }
    )
    plural_shrink = next(item for item in plural_brief["action_items"] if "E4" in item["slot_codes"])
    assert "Inspect fragments B2, E4 " in plural_shrink["action"]
    assert len(plural_brief["summary"]) <= 240
    assert "−19.1% vs expected trend" in plural_brief["summary"]
    assert "2230" not in plural_brief["summary"]
    assert "C2 (+10.3 cm²/mo, 4.6→107.2 cm²)" in plural_brief["summary"]


def test_ollama_tag_fallback_to_qwen3_4b() -> None:
    """Verify OfflineSLMAdapter selects `qwen3:4b` when `sorce-coral-triage` is absent in Ollama."""
    settings = Settings(slm_url="http://127.0.0.1:11434/v1", slm_model="sorce-coral-triage")
    adapter = OfflineSLMAdapter(settings=settings)

    class _FakeResp:
        status = 200

        def __init__(self, payload: dict[str, Any]) -> None:
            self._bytes = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._bytes

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    with patch(
        "urllib.request.urlopen",
        return_value=_FakeResp({"models": [{"name": "qwen3:4b"}]}),
    ):
        assert adapter.resolve_ollama_model() == "qwen3:4b"

    with patch(
        "urllib.request.urlopen",
        return_value=_FakeResp({"models": [{"name": "sorce-coral-triage:latest"}, {"name": "qwen3:4b"}]}),
    ):
        assert adapter.resolve_ollama_model() == "sorce-coral-triage:latest"

    # Verify generate_dive_brief uses >= 30s timeout, sends grounded flagged_anomalies_summary,
    # humanizes snake_case ruler terms & typographic minus, and strips ungrounded '8/13' phrasing
    seen_timeouts: list[float] = []
    seen_payloads: list[dict[str, Any]] = []

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeResp:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "/api/tags" in url:
            return _FakeResp({"models": [{"name": "sorce-coral-triage:latest"}]})
        seen_timeouts.append(timeout)
        body_json = json.loads(req.data.decode("utf-8"))
        user_msg = json.loads(body_json["messages"][1]["content"])
        seen_payloads.append(user_msg)
        return _FakeResp(
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "headline": "Check blue_slate and grid_slate calibration (-19.1%)",
                                    "alert_level": "elevated",
                                    "action_items": [
                                        {
                                            "priority": "high",
                                            "slot_codes": ["B1"],
                                            "action": "Verify tank_banger ruler marks",
                                            "rationale": "Offset of -19.1% across 8/13 corals on grid_slate session.",
                                        }
                                    ],
                                    "summary": "Review blue_slate scale (-31.0% on E4) before export on 2025-07-01.",
                                }
                            )
                        }
                    }
                ]
            }
        )

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        live_brief = adapter.generate_dive_brief(
            {
                "nursery_name": "Rope A",
                "kpis": {},
                "anomalies": [
                    {
                        "type": "calibration_dip",
                        "severity": "warning",
                        "date": "2025-07-01",
                        "slot_code": "B1",
                        "delta_pct": -19.1,
                        "message": "Raw verbose 8/13 message must not leak into prompt",
                    },
                    {
                        "type": "shrinkage_alert",
                        "severity": "warning",
                        "date": "2025-09-01",
                        "slot_code": "E4",
                        "delta_pct": -31.0,
                        "message": "Raw +87.5% median message must not leak into prompt",
                    },
                ],
            }
        )
    assert live_brief["engine"] == "ollama:sorce-coral-triage:latest"
    assert seen_timeouts and seen_timeouts[0] >= 30.0
    assert seen_payloads
    assert "flagged_anomalies_summary" in seen_payloads[0]
    assert "1 calibration dip on B1 (−19.1% vs trend on 2025-07-01)" in seen_payloads[0]["flagged_anomalies_summary"]
    assert "1 shrinkage alert on E4 (−31.0% on 2025-09-01)" in seen_payloads[0]["flagged_anomalies_summary"]
    assert "8/13" not in json.dumps(seen_payloads[0])
    assert "+87.5%" not in json.dumps(seen_payloads[0])
    assert "Blue Slate" in live_brief["headline"] and "Grid Slate" in live_brief["headline"]
    assert "−19.1%" in live_brief["headline"]
    assert "Tank Banger" in live_brief["action_items"][0]["action"]
    assert "Grid Slate" in live_brief["action_items"][0]["rationale"]
    assert "8/13" not in live_brief["action_items"][0]["rationale"]
    assert "Blue Slate" in live_brief["summary"]
    assert "−31.0%" in live_brief["summary"]
    assert "2025-07-01" in live_brief["summary"]  # ISO dates preserve ASCII hyphen
    assert "grid_slate" not in json.dumps(live_brief)
    assert "blue_slate" not in json.dumps(live_brief)
    assert "tank_banger" not in json.dumps(live_brief)


def test_cpce_xlsx_roundtrip_preview_and_csv(isolated_app, tmp_path: Path) -> None:
    client, settings = isolated_app
    ids = _seed_synthetic_longitudinal_db(settings.db_path)

    # 1. Preview endpoint returns all 3 sheets (matching frontend ExportPreviewResponse)
    r_prev = client.get(f"/api/exports/preview?nursery_id={ids['nursery_id']}&exclude_duplicates=true")
    assert r_prev.status_code == 200
    prev = r_prev.json()
    assert isinstance(prev["sheets"], list)
    assert [s["name"] for s in prev["sheets"]] == [
        "CPCe Growth Matrix",
        "Health & Audit Log",
        "Growth Summary",
    ]
    sheets_by_key = {s["key"]: s for s in prev["sheets"]}
    assert sheets_by_key["health_audit_log"]["total_rows"] == 18  # duplicate excluded
    assert sheets_by_key["cpce_growth_matrix"]["total_rows"] == 6  # B1#1, B1#2, B2, C2, D4, E1
    assert len(prev["cpce_matrix"]) == 6
    assert len(prev["health_audit_log"]) == 18
    assert len(prev["growth_summary"]) == 6

    # Accepted-only filter reduces rows cleanly
    with get_db(settings.db_path) as conn:
        prev_acc = build_export_preview(conn, nursery_id=ids["nursery_id"], accepted_only=True, exclude_duplicates=True)
        acc_by_key = {s["key"]: s for s in prev_acc["sheets"]}
        assert acc_by_key["health_audit_log"]["total_rows"] == 15

    # Verify per-cell metadata (`measured` / `not_surveyed` / `duplicate` + review_status)
    rows_by_code = {r["Code"]: r for r in prev["cpce_matrix"]}
    assert rows_by_code["B1#1"]["cell_meta"]["2025-05-01"] == {
        "status": "measured",
        "review_status": "accepted",
        "duplicate_of": None,
    }
    assert rows_by_code["B1#1"]["cell_meta"]["2025-11-01"] == {
        "status": "not_surveyed",
        "review_status": None,
        "duplicate_of": None,
    }
    assert rows_by_code["B2"]["cell_meta"]["2025-09-01"] == {
        "status": "measured",
        "review_status": "flagged",
        "duplicate_of": None,
    }
    assert "cell_meta" not in sheets_by_key["cpce_growth_matrix"]["columns"]

    # 2. Download .xlsx and verify 3 sheets + round-trip via load_ground_truth_excel()!
    r_xlsx = client.get(f"/api/exports/cpce.xlsx?nursery_id={ids['nursery_id']}&exclude_duplicates=true")
    assert r_xlsx.status_code == 200
    assert "spreadsheetml.sheet" in r_xlsx.headers["content-type"]

    xlsx_path = tmp_path / "exported_cpce.xlsx"
    xlsx_path.write_bytes(r_xlsx.content)

    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    assert wb.sheetnames == ["CPCe Growth Matrix", "Health & Audit Log", "Growth Summary"]
    ws1 = wb.active
    assert ws1.title == "CPCe Growth Matrix"
    assert ws1.cell(1, 1).value == "Code"
    assert ws1.cell(1, 2).value == "Projected Planar Area (cm²)"

    parsed_df = load_ground_truth_excel(xlsx_path)
    assert len(parsed_df) == 18
    # Verify replant split preserved and exact numeric area values match
    b1_1_may = parsed_df[(parsed_df["coral_id"] == "B1#1") & (parsed_df["date"] == "2025-05-01")]
    assert len(b1_1_may) == 1
    assert float(b1_1_may["gt_area_cm2"].iloc[0]) == pytest.approx(12.0, abs=1e-3)

    b1_2_nov = parsed_df[(parsed_df["coral_id"] == "B1#2") & (parsed_df["date"] == "2025-11-01")]
    assert len(b1_2_nov) == 1
    assert float(b1_2_nov["gt_area_cm2"].iloc[0]) == pytest.approx(14.5, abs=1e-3)

    b2_nov = parsed_df[(parsed_df["coral_id"] == "B2") & (parsed_df["date"] == "2025-11-01")]
    assert len(b2_nov) == 1
    assert float(b2_nov["gt_area_cm2"].iloc[0]) == pytest.approx(26.0, abs=1e-3)

    # 3. Download tidy longitudinal CSV
    r_csv = client.get(f"/api/exports/longitudinal.csv?nursery_id={ids['nursery_id']}&exclude_duplicates=true")
    assert r_csv.status_code == 200
    assert "text/csv" in r_csv.headers["content-type"]
    reader = list(csv.DictReader(io.StringIO(r_csv.text)))
    assert len(reader) == 18
    assert {"measurement_id", "dive_date", "slot_code", "replant_cycle", "area_cm2", "conditions"} <= set(
        reader[0].keys()
    )


def test_real_sorce_demo_seed_idempotent_and_reset(isolated_app, tmp_path: Path) -> None:
    """Seed 100% real SORCE photos (May–Nov 2025), verify duplicates/masks/analytics/export, then reset."""
    client, settings = isolated_app
    data_dir = REPO_ROOT / "Data"
    if not (data_dir / "1. May 2025").is_dir():
        pytest.skip("Real SORCE Data/ directory not present in workspace")

    # Seed real SORCE data in fast=true mode (real ruler.py + OpenCV segmenter on all 51 real photos)
    r_seed = client.post("/api/demo/seed?fast=true")
    assert r_seed.status_code == 200
    summary = r_seed.json()
    assert summary["nursery_name"] == "SORCE Nursery — Rope A"
    assert summary["sessions_seeded"] == 4
    assert summary["measurements_seeded"] == 51
    assert summary["enrolled_corals"] == 13
    assert summary["unimported_demo_folder"] == "Data/5. March 2026"
    assert isinstance(summary["reid_ready"], bool)

    # Idempotent second call returns identical summary without duplicating measurements
    r_seed_again = client.post("/api/demo/seed?fast=true")
    assert r_seed_again.status_code == 200
    assert r_seed_again.json() == summary

    # Verify DB contents: 4 real MD5 duplicates flagged in Nov 2025, Sep 2025 flagged, masks & crops exist
    with get_db(settings.db_path) as conn:
        dup_rows = conn.execute(
            """
            SELECT cs.slot_code, ms.dive_date, m.duplicate_of_id
            FROM measurements m
            JOIN monitoring_sessions ms ON ms.id = m.session_id
            JOIN coral_slots cs ON cs.id = m.slot_id
            WHERE m.is_duplicate = 1
            ORDER BY cs.slot_code ASC
            """
        ).fetchall()
        assert len(dup_rows) == 4
        assert [r["slot_code"] for r in dup_rows] == ["B1", "B2", "C3", "C6"]
        assert all(r["dive_date"] == "2025-11-01" and r["duplicate_of_id"] is not None for r in dup_rows)

        sep_flagged = conn.execute(
            """
            SELECT COUNT(*) AS c FROM measurements m
            JOIN monitoring_sessions ms ON ms.id = m.session_id
            WHERE ms.dive_date = '2025-09-01' AND m.review_status = 'flagged'
            """
        ).fetchone()["c"]
        assert int(sep_flagged) == 13

        sample_m = conn.execute("SELECT mask_path, crop_path, polygons_json FROM measurements LIMIT 1").fetchone()
        assert sample_m is not None
        assert Path(sample_m["mask_path"]).is_file()
        assert Path(sample_m["crop_path"]).is_file()
        polys = json.loads(sample_m["polygons_json"])
        assert "outer" in polys and "holes" in polys

    # Analytics overview, export preview cell_meta (MD5 duplicates), & CPCe Excel round-trip on real seeded SORCE nursery
    r_ov = client.get(f"/api/analytics/overview?nursery_id={summary['nursery_id']}")
    assert r_ov.status_code == 200
    ov = r_ov.json()
    assert ov["engine"] == "chdb"
    assert ov["kpis"]["active_fragments"] == 13
    assert ov["kpis"]["total_measurements"] == 47  # 51 minus 4 Nov MD5 duplicates!
    assert ov["dates"] == ["2025-05-01", "2025-07-01", "2025-09-01", "2025-11-01"]

    r_prev_real = client.get(f"/api/exports/preview?nursery_id={summary['nursery_id']}&exclude_duplicates=true")
    assert r_prev_real.status_code == 200
    real_rows = {r["Code"]: r for r in r_prev_real.json()["cpce_matrix"]}
    # Nov 2025 B1 is an excluded MD5 duplicate of Sep 2025; Nov 2025 C2 is genuinely not surveyed!
    assert real_rows["B1"]["2025-11-01"] is None
    assert real_rows["B1"]["cell_meta"]["2025-11-01"]["status"] == "duplicate"
    assert real_rows["B1"]["cell_meta"]["2025-11-01"]["duplicate_of"] is not None
    assert "2025-09-01" in real_rows["B1"]["cell_meta"]["2025-11-01"]["duplicate_of"]
    assert real_rows["C2"]["2025-11-01"] is None
    assert real_rows["C2"]["cell_meta"]["2025-11-01"]["status"] == "not_surveyed"
    assert real_rows["C2"]["cell_meta"]["2025-11-01"]["duplicate_of"] is None

    r_xlsx = client.get(f"/api/exports/cpce.xlsx?nursery_id={summary['nursery_id']}")
    assert r_xlsx.status_code == 200
    out_xlsx = tmp_path / "sorce_real_cpce.xlsx"
    out_xlsx.write_bytes(r_xlsx.content)
    rt_df = load_ground_truth_excel(out_xlsx)
    assert len(rt_df) == 47
    assert sorted(rt_df["coral_id"].unique().tolist()) == [
        "B1", "B2", "C2", "C3", "C6", "D4", "E1", "E2", "E3", "E4", "E5", "F1", "F2",
    ]

    # Reset wipes runtime DB & cached artifacts cleanly without touching Data/
    r_reset = client.post("/api/demo/reset")
    assert r_reset.status_code == 200
    assert r_reset.json() == {"status": "reset"}
    assert (data_dir / "1. May 2025").is_dir()

    with get_db(settings.db_path) as conn:
        assert int(conn.execute("SELECT COUNT(*) AS c FROM nurseries").fetchone()["c"]) == 0
        assert int(conn.execute("SELECT COUNT(*) AS c FROM measurements").fetchone()["c"]) == 0
