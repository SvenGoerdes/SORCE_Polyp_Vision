"""Longitudinal nursery analytics engine powered by embedded ClickHouse (chDB) over Parquet
with an automatic identical-schema SQLite fallback.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import math
import os
import sqlite3
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from polyp_vision.api.config import Settings, get_settings

logger = logging.getLogger(__name__)

MEASUREMENTS_PARQUET_FILENAME = "analytics_measurements.parquet"
SLOTS_PARQUET_FILENAME = "analytics_slots.parquet"

_MEASUREMENTS_ARROW_SCHEMA = pa.schema(
    [
        ("measurement_id", pa.int64()),
        ("nursery_id", pa.int64()),
        ("nursery_name", pa.string()),
        ("session_id", pa.int64()),
        ("dive_date", pa.string()),
        ("slot_id", pa.int64()),
        ("slot_code", pa.string()),
        ("replant_cycle", pa.int64()),
        ("slot_status", pa.string()),
        ("species", pa.string()),
        ("structure_id", pa.int64()),
        ("structure_name", pa.string()),
        ("filename", pa.string()),
        ("area_cm2", pa.float64()),
        ("area_px", pa.int64()),
        ("px_per_cm", pa.float64()),
        ("ruler_type", pa.string()),
        ("ruler_confidence", pa.float64()),
        ("is_ruler_manual", pa.int64()),
        ("is_mask_edited", pa.int64()),
        ("is_duplicate", pa.int64()),
        ("review_status", pa.string()),
        ("conditions_json", pa.string()),
        ("notes", pa.string()),
    ]
)

_SLOTS_ARROW_SCHEMA = pa.schema(
    [
        ("slot_id", pa.int64()),
        ("nursery_id", pa.int64()),
        ("structure_id", pa.int64()),
        ("structure_name", pa.string()),
        ("slot_code", pa.string()),
        ("replant_cycle", pa.int64()),
        ("fragment_uid", pa.string()),
        ("species", pa.string()),
        ("status", pa.string()),
    ]
)


def _escape_sql_literal(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def _parse_conditions(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw if x]
    if not raw or not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(x) for x in parsed if x]
    except (json.JSONDecodeError, TypeError):
        pass
    return []


def _parse_iso_date(date_str: str) -> dt.date | None:
    if not date_str:
        return None
    raw = str(date_str).strip()[:10]
    try:
        return dt.date.fromisoformat(raw)
    except ValueError:
        return None


_ANOMALY_LABELS: dict[str, str] = {
    "calibration_dip": "Calibration Dip",
    "shrinkage_alert": "Shrinkage Alert",
    "bleaching_spike": "Bleaching Spike",
    "disease_spike": "Disease Spike",
}


def _anomaly_label(anomaly_type: str) -> str:
    return _ANOMALY_LABELS.get(anomaly_type, anomaly_type.replace("_", " ").title())


def _compute_health_severity(slot_status: str | None, conditions: list[str]) -> str:
    st = (slot_status or "active").strip().lower()
    cond_set = {c.strip().lower() for c in conditions}
    if st == "dead" or "dead" in cond_set:
        return "dead"
    if st == "missing" or "missing_or_dislodged" in cond_set:
        return "missing"
    if cond_set & {"bleached", "diseased", "partial_mortality"}:
        return "critical"
    if cond_set & {"partially_bleached", "damaged", "uncertain"}:
        return "warning"
    return "healthy"


def _atomic_write_parquet(table: pa.Table, dest_path: Path) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".parquet", dir=str(dest_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        pq.write_table(table, tmp_path)
        os.replace(tmp_path, dest_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest_path


def _parquet_paths(settings: Settings | None = None, parquet_path: Path | None = None) -> tuple[Path, Path]:
    if parquet_path is not None:
        m_path = Path(parquet_path).expanduser().resolve()
        s_path = m_path.parent / SLOTS_PARQUET_FILENAME
        return m_path, s_path
    cfg = settings or get_settings()
    base = cfg.resolved_data_dir
    return base / MEASUREMENTS_PARQUET_FILENAME, base / SLOTS_PARQUET_FILENAME


def refresh_parquet_snapshot(
    conn: sqlite3.Connection,
    parquet_path: Path | None = None,
    settings: Settings | None = None,
) -> Path:
    """Export current SQLite measurements and slots into local Parquet snapshots on demand."""
    meas_path, slots_path = _parquet_paths(settings=settings, parquet_path=parquet_path)

    m_rows = conn.execute(
        """
        SELECT
            m.id AS measurement_id,
            m.nursery_id AS nursery_id,
            COALESCE(n.name, '') AS nursery_name,
            m.session_id AS session_id,
            COALESCE(ms.dive_date, '') AS dive_date,
            m.slot_id AS slot_id,
            cs.slot_code AS slot_code,
            cs.replant_cycle AS replant_cycle,
            cs.status AS slot_status,
            cs.species AS species,
            cs.structure_id AS structure_id,
            COALESCE(st.name, 'Default') AS structure_name,
            m.filename AS filename,
            m.area_cm2 AS area_cm2,
            m.area_px AS area_px,
            m.px_per_cm AS px_per_cm,
            m.ruler_type AS ruler_type,
            m.ruler_confidence AS ruler_confidence,
            m.is_ruler_manual AS is_ruler_manual,
            m.is_mask_edited AS is_mask_edited,
            m.is_duplicate AS is_duplicate,
            m.review_status AS review_status,
            m.conditions_json AS conditions_json,
            m.notes AS notes
        FROM measurements m
        JOIN monitoring_sessions ms ON ms.id = m.session_id
        JOIN nurseries n ON n.id = m.nursery_id
        LEFT JOIN coral_slots cs ON cs.id = m.slot_id
        LEFT JOIN structures st ON st.id = cs.structure_id
        ORDER BY ms.dive_date ASC, m.id ASC
        """
    ).fetchall()

    m_cols: dict[str, list[Any]] = {field.name: [] for field in _MEASUREMENTS_ARROW_SCHEMA}
    for r in m_rows:
        m_cols["measurement_id"].append(int(r["measurement_id"]))
        m_cols["nursery_id"].append(int(r["nursery_id"]))
        m_cols["nursery_name"].append(str(r["nursery_name"]))
        m_cols["session_id"].append(int(r["session_id"]))
        m_cols["dive_date"].append(str(r["dive_date"]))
        m_cols["slot_id"].append(int(r["slot_id"]) if r["slot_id"] is not None else None)
        m_cols["slot_code"].append(str(r["slot_code"]) if r["slot_code"] is not None else None)
        m_cols["replant_cycle"].append(int(r["replant_cycle"]) if r["replant_cycle"] is not None else None)
        m_cols["slot_status"].append(str(r["slot_status"]) if r["slot_status"] is not None else None)
        m_cols["species"].append(str(r["species"]) if r["species"] is not None else None)
        m_cols["structure_id"].append(int(r["structure_id"]) if r["structure_id"] is not None else None)
        m_cols["structure_name"].append(str(r["structure_name"]) if r["structure_name"] is not None else "Default")
        m_cols["filename"].append(str(r["filename"]))
        m_cols["area_cm2"].append(float(r["area_cm2"]) if r["area_cm2"] is not None else None)
        m_cols["area_px"].append(int(r["area_px"] or 0))
        m_cols["px_per_cm"].append(float(r["px_per_cm"]) if r["px_per_cm"] is not None else None)
        m_cols["ruler_type"].append(str(r["ruler_type"] or "failed"))
        m_cols["ruler_confidence"].append(float(r["ruler_confidence"] or 0.0))
        m_cols["is_ruler_manual"].append(int(r["is_ruler_manual"] or 0))
        m_cols["is_mask_edited"].append(int(r["is_mask_edited"] or 0))
        m_cols["is_duplicate"].append(int(r["is_duplicate"] or 0))
        m_cols["review_status"].append(str(r["review_status"] or "pending"))
        m_cols["conditions_json"].append(str(r["conditions_json"] or "[]"))
        m_cols["notes"].append(str(r["notes"] or ""))

    m_table = pa.table(m_cols, schema=_MEASUREMENTS_ARROW_SCHEMA)
    _atomic_write_parquet(m_table, meas_path)

    s_rows = conn.execute(
        """
        SELECT
            cs.id AS slot_id,
            cs.nursery_id AS nursery_id,
            cs.structure_id AS structure_id,
            COALESCE(st.name, 'Default') AS structure_name,
            cs.slot_code AS slot_code,
            cs.replant_cycle AS replant_cycle,
            cs.fragment_uid AS fragment_uid,
            cs.species AS species,
            cs.status AS status
        FROM coral_slots cs
        LEFT JOIN structures st ON st.id = cs.structure_id
        ORDER BY COALESCE(st.name, 'Default') ASC, cs.slot_code ASC, cs.replant_cycle ASC
        """
    ).fetchall()

    s_cols: dict[str, list[Any]] = {field.name: [] for field in _SLOTS_ARROW_SCHEMA}
    for r in s_rows:
        s_cols["slot_id"].append(int(r["slot_id"]))
        s_cols["nursery_id"].append(int(r["nursery_id"]))
        s_cols["structure_id"].append(int(r["structure_id"]) if r["structure_id"] is not None else None)
        s_cols["structure_name"].append(str(r["structure_name"] or "Default"))
        s_cols["slot_code"].append(str(r["slot_code"]))
        s_cols["replant_cycle"].append(int(r["replant_cycle"]))
        s_cols["fragment_uid"].append(str(r["fragment_uid"]))
        s_cols["species"].append(str(r["species"] or "Acropora sp."))
        s_cols["status"].append(str(r["status"] or "active"))

    s_table = pa.table(s_cols, schema=_SLOTS_ARROW_SCHEMA)
    _atomic_write_parquet(s_table, slots_path)
    return meas_path


def _parse_chdb_json_each_row(raw: bytes | str) -> list[dict[str, Any]]:
    text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
    out: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _query_via_chdb(
    meas_path: Path,
    slots_path: Path,
    *,
    nursery_id: int | None,
    structure_id: int | None,
    species: str | None,
    include_duplicates: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    import chdb  # type: ignore[import-untyped]

    m_clauses = ["review_status != 'excluded'"]
    s_clauses = ["1 = 1"]
    if not include_duplicates:
        m_clauses.append("is_duplicate = 0")
    if nursery_id is not None:
        nid = int(nursery_id)
        m_clauses.append(f"nursery_id = {nid}")
        s_clauses.append(f"nursery_id = {nid}")
    if structure_id is not None:
        sid = int(structure_id)
        m_clauses.append(f"structure_id = {sid}")
        s_clauses.append(f"structure_id = {sid}")
    if species:
        sp = _escape_sql_literal(species.strip())
        m_clauses.append(f"species = '{sp}'")
        s_clauses.append(f"species = '{sp}'")

    m_where = " AND ".join(m_clauses)
    s_where = " AND ".join(s_clauses)
    m_file = _escape_sql_literal(str(meas_path))
    s_file = _escape_sql_literal(str(slots_path))

    kpi_sql = (
        f"SELECT count() AS total_measurements, "
        f"countIf(review_status = 'accepted') AS reviewed_count "
        f"FROM file('{m_file}', Parquet) WHERE {m_where} FORMAT JSONEachRow"
    )
    kpi_res = chdb.query(kpi_sql)
    kpi_rows = _parse_chdb_json_each_row(kpi_res.bytes())
    kpi_agg = {
        "total_measurements": int(kpi_rows[0]["total_measurements"]) if kpi_rows else 0,
        "reviewed_count": int(kpi_rows[0]["reviewed_count"]) if kpi_rows else 0,
    }

    meas_sql = (
        f"SELECT measurement_id, nursery_id, nursery_name, session_id, dive_date, "
        f"slot_id, slot_code, replant_cycle, slot_status, species, structure_id, "
        f"structure_name, filename, area_cm2, area_px, px_per_cm, ruler_type, "
        f"ruler_confidence, is_ruler_manual, is_mask_edited, is_duplicate, "
        f"review_status, conditions_json, notes "
        f"FROM file('{m_file}', Parquet) "
        f"WHERE {m_where} "
        f"ORDER BY dive_date ASC, slot_code ASC, replant_cycle ASC, measurement_id ASC "
        f"FORMAT JSONEachRow"
    )
    meas_rows = _parse_chdb_json_each_row(chdb.query(meas_sql).bytes())

    slots_sql = (
        f"SELECT slot_id, nursery_id, structure_id, structure_name, slot_code, "
        f"replant_cycle, fragment_uid, species, status "
        f"FROM file('{s_file}', Parquet) "
        f"WHERE {s_where} "
        f"ORDER BY structure_name ASC, slot_code ASC, replant_cycle ASC "
        f"FORMAT JSONEachRow"
    )
    slot_rows = _parse_chdb_json_each_row(chdb.query(slots_sql).bytes())
    return meas_rows, slot_rows, kpi_agg


def _query_via_sqlite(
    conn: sqlite3.Connection,
    *,
    nursery_id: int | None,
    structure_id: int | None,
    species: str | None,
    include_duplicates: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    m_clauses = ["m.review_status != 'excluded'"]
    m_params: list[Any] = []
    s_clauses = ["1 = 1"]
    s_params: list[Any] = []

    if not include_duplicates:
        m_clauses.append("m.is_duplicate = 0")
    if nursery_id is not None:
        m_clauses.append("m.nursery_id = ?")
        m_params.append(int(nursery_id))
        s_clauses.append("cs.nursery_id = ?")
        s_params.append(int(nursery_id))
    if structure_id is not None:
        m_clauses.append("cs.structure_id = ?")
        m_params.append(int(structure_id))
        s_clauses.append("cs.structure_id = ?")
        s_params.append(int(structure_id))
    if species:
        sp = species.strip()
        m_clauses.append("cs.species = ?")
        m_params.append(sp)
        s_clauses.append("cs.species = ?")
        s_params.append(sp)

    m_where = " AND ".join(m_clauses)
    s_where = " AND ".join(s_clauses)

    meas_rows = [
        dict(r)
        for r in conn.execute(
            f"""
            SELECT
                m.id AS measurement_id,
                m.nursery_id AS nursery_id,
                COALESCE(n.name, '') AS nursery_name,
                m.session_id AS session_id,
                COALESCE(ms.dive_date, '') AS dive_date,
                m.slot_id AS slot_id,
                cs.slot_code AS slot_code,
                cs.replant_cycle AS replant_cycle,
                cs.status AS slot_status,
                cs.species AS species,
                cs.structure_id AS structure_id,
                COALESCE(st.name, 'Default') AS structure_name,
                m.filename AS filename,
                m.area_cm2 AS area_cm2,
                m.area_px AS area_px,
                m.px_per_cm AS px_per_cm,
                m.ruler_type AS ruler_type,
                m.ruler_confidence AS ruler_confidence,
                m.is_ruler_manual AS is_ruler_manual,
                m.is_mask_edited AS is_mask_edited,
                m.is_duplicate AS is_duplicate,
                m.review_status AS review_status,
                m.conditions_json AS conditions_json,
                m.notes AS notes
            FROM measurements m
            JOIN monitoring_sessions ms ON ms.id = m.session_id
            JOIN nurseries n ON n.id = m.nursery_id
            LEFT JOIN coral_slots cs ON cs.id = m.slot_id
            LEFT JOIN structures st ON st.id = cs.structure_id
            WHERE {m_where}
            ORDER BY ms.dive_date ASC, cs.slot_code ASC, cs.replant_cycle ASC, m.id ASC
            """,
            m_params,
        ).fetchall()
    ]

    slot_rows = [
        dict(r)
        for r in conn.execute(
            f"""
            SELECT
                cs.id AS slot_id,
                cs.nursery_id AS nursery_id,
                cs.structure_id AS structure_id,
                COALESCE(st.name, 'Default') AS structure_name,
                cs.slot_code AS slot_code,
                cs.replant_cycle AS replant_cycle,
                cs.fragment_uid AS fragment_uid,
                cs.species AS species,
                cs.status AS status
            FROM coral_slots cs
            LEFT JOIN structures st ON st.id = cs.structure_id
            WHERE {s_where}
            ORDER BY COALESCE(st.name, 'Default') ASC, cs.slot_code ASC, cs.replant_cycle ASC
            """,
            s_params,
        ).fetchall()
    ]

    kpi_agg = {
        "total_measurements": len(meas_rows),
        "reviewed_count": sum(1 for r in meas_rows if r.get("review_status") == "accepted"),
    }
    return meas_rows, slot_rows, kpi_agg


def _normalize_meas_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "measurement_id": int(row["measurement_id"]),
        "nursery_id": int(row["nursery_id"]),
        "nursery_name": str(row.get("nursery_name") or ""),
        "session_id": int(row["session_id"]),
        "dive_date": str(row.get("dive_date") or ""),
        "slot_id": int(row["slot_id"]) if row.get("slot_id") is not None else None,
        "slot_code": str(row["slot_code"]) if row.get("slot_code") is not None else None,
        "replant_cycle": int(row["replant_cycle"]) if row.get("replant_cycle") is not None else 1,
        "slot_status": str(row.get("slot_status") or "active"),
        "species": str(row.get("species") or "Acropora sp."),
        "structure_id": int(row["structure_id"]) if row.get("structure_id") is not None else None,
        "structure_name": str(row.get("structure_name") or "Default"),
        "filename": str(row.get("filename") or ""),
        "area_cm2": float(row["area_cm2"]) if row.get("area_cm2") is not None else None,
        "ruler_confidence": float(row.get("ruler_confidence") or 0.0),
        "review_status": str(row.get("review_status") or "pending"),
        "conditions": _parse_conditions(row.get("conditions_json")),
        "notes": str(row.get("notes") or ""),
    }


def _build_overview_payload(
    engine: str,
    raw_meas_rows: list[dict[str, Any]],
    raw_slot_rows: list[dict[str, Any]],
    kpi_agg: dict[str, int],
) -> dict[str, Any]:
    meas_rows = [_normalize_meas_row(r) for r in raw_meas_rows]
    dates = sorted({r["dive_date"] for r in meas_rows if r["dive_date"]})

    # Index slots (include all filtered slots, plus any referenced by measurements)
    slots_by_id: dict[int, dict[str, Any]] = {}
    for s in raw_slot_rows:
        sid = int(s["slot_id"])
        slots_by_id[sid] = {
            "slot_id": sid,
            "structure_name": str(s.get("structure_name") or "Default"),
            "slot_code": str(s["slot_code"]),
            "replant_cycle": int(s["replant_cycle"]),
            "species": str(s.get("species") or "Acropora sp."),
            "status": str(s.get("status") or "active"),
        }

    # Group measurements by slot_id and deduplicate same-date measurements (prefer accepted, then latest id)
    slot_date_best: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    for m in meas_rows:
        sid = m["slot_id"]
        if sid is None:
            continue
        if sid not in slots_by_id:
            slots_by_id[sid] = {
                "slot_id": sid,
                "structure_name": m["structure_name"],
                "slot_code": m["slot_code"] or f"S{sid}",
                "replant_cycle": m["replant_cycle"],
                "species": m["species"],
                "status": m["slot_status"],
            }
        d = m["dive_date"]
        existing = slot_date_best[sid].get(d)
        if existing is None:
            slot_date_best[sid][d] = m
        else:
            # Prefer accepted > non-excluded > higher measurement_id
            prev_rank = (1 if existing["review_status"] == "accepted" else 0, existing["measurement_id"])
            curr_rank = (1 if m["review_status"] == "accepted" else 0, m["measurement_id"])
            if curr_rank >= prev_rank:
                slot_date_best[sid][d] = m

    # Build series cleanly split by (slot_code, replant_cycle)
    series: list[dict[str, Any]] = []
    # Track per-date step deltas and V-dip residuals for anomaly detection
    date_step_deltas: dict[str, list[dict[str, Any]]] = defaultdict(list)
    date_vdip_deltas: dict[str, list[dict[str, Any]]] = defaultdict(list)
    point_lookup: dict[tuple[int, str], dict[str, Any]] = {}

    sorted_slots = sorted(
        slots_by_id.values(),
        key=lambda x: (x["structure_name"], x["slot_code"], x["replant_cycle"]),
    )

    growth_rates_cm2_per_month: list[float] = []
    survival_matrix: list[dict[str, Any]] = []

    for s in sorted_slots:
        sid = s["slot_id"]
        by_date = slot_date_best.get(sid, {})
        ordered_dates = sorted(by_date.keys())
        points: list[dict[str, Any]] = []
        valid_area_points: list[tuple[str, float, int]] = []

        for d in ordered_dates:
            m = by_date[d]
            area = float(m["area_cm2"]) if m["area_cm2"] is not None else None
            pt = {
                "date": d,
                "area_cm2": area,
                "measurement_id": m["measurement_id"],
                "conditions": list(m["conditions"]),
                "is_anomaly": False,
            }
            points.append(pt)
            point_lookup[(sid, d)] = pt
            if area is not None and area > 0:
                valid_area_points.append((d, area, m["measurement_id"]))

        if points:
            series.append(
                {
                    "slot_id": sid,
                    "series_label": f"{s['slot_code']}#{s['replant_cycle']}",
                    "slot_code": s["slot_code"],
                    "replant_cycle": s["replant_cycle"],
                    "structure_name": s["structure_name"],
                    "species": s["species"],
                    "points": points,
                }
            )

        # Consecutive deltas for calibration dip / shrinkage detection
        for i in range(1, len(valid_area_points)):
            prev_d, prev_a, _ = valid_area_points[i - 1]
            curr_d, curr_a, curr_mid = valid_area_points[i]
            if prev_a > 0:
                delta_pct = ((curr_a - prev_a) / prev_a) * 100.0
                date_step_deltas[curr_d].append(
                    {
                        "slot_id": sid,
                        "slot_code": s["slot_code"],
                        "replant_cycle": s["replant_cycle"],
                        "measurement_id": curr_mid,
                        "prev_date": prev_d,
                        "date": curr_d,
                        "delta_pct": delta_pct,
                    }
                )

        # V-dip check against linear time interpolation between prev & next dive
        for i in range(1, len(valid_area_points) - 1):
            d_prev, a_prev, _ = valid_area_points[i - 1]
            d_curr, a_curr, mid_curr = valid_area_points[i]
            d_next, a_next, _ = valid_area_points[i + 1]
            t0 = _parse_iso_date(d_prev)
            t1 = _parse_iso_date(d_curr)
            t2 = _parse_iso_date(d_next)
            if t0 and t1 and t2 and (t2 - t0).days > 0:
                frac = (t1 - t0).days / float((t2 - t0).days)
                expected = a_prev + frac * (a_next - a_prev)
                if expected > 0:
                    resid_pct = ((a_curr - expected) / expected) * 100.0
                    date_vdip_deltas[d_curr].append(
                        {
                            "slot_id": sid,
                            "slot_code": s["slot_code"],
                            "replant_cycle": s["replant_cycle"],
                            "measurement_id": mid_curr,
                            "date": d_curr,
                            "delta_pct": resid_pct,
                        }
                    )

        # Growth rate cm²/month & total growth %
        latest_m = by_date[ordered_dates[-1]] if ordered_dates else None
        latest_area = float(latest_m["area_cm2"]) if (latest_m and latest_m["area_cm2"] is not None) else None
        latest_conditions = list(latest_m["conditions"]) if latest_m else []
        latest_mid = latest_m["measurement_id"] if latest_m else None

        growth_pct: float | None = None
        if len(valid_area_points) >= 2:
            first_d, first_a, _ = valid_area_points[0]
            last_d, last_a, _ = valid_area_points[-1]
            if first_a > 0:
                growth_pct = round(((last_a - first_a) / first_a) * 100.0, 1)
            dt_first = _parse_iso_date(first_d)
            dt_last = _parse_iso_date(last_d)
            if dt_first and dt_last and (dt_last - dt_first).days > 0:
                months = (dt_last - dt_first).days / 30.4375
                growth_rates_cm2_per_month.append((last_a - first_a) / months)

        health_severity = _compute_health_severity(s["status"], latest_conditions)
        survival_matrix.append(
            {
                "slot_id": sid,
                "structure_name": s["structure_name"],
                "slot_code": s["slot_code"],
                "replant_cycle": s["replant_cycle"],
                "status": s["status"],
                "latest_area_cm2": latest_area,
                "growth_pct": growth_pct,
                "conditions": latest_conditions,
                "health_severity": health_severity,
                "latest_measurement_id": latest_mid,
            }
        )

    # Anomaly Detection
    anomalies: list[dict[str, Any]] = []
    calibration_dip_dates: set[str] = set()

    for d in sorted(set(date_step_deltas.keys()) | set(date_vdip_deltas.keys())):
        step_items = date_step_deltas.get(d, [])
        vdip_items = date_vdip_deltas.get(d, [])

        # 1a. Direct systematic session-wide drop (multiple corals drop together)
        if len(step_items) >= 2:
            deltas = [item["delta_pct"] for item in step_items]
            med = statistics.median(deltas)
            dipped = [item for item in step_items if item["delta_pct"] <= -10.0]
            if med <= -10.0 and len(dipped) >= max(2, math.ceil(len(step_items) * 0.5)):
                calibration_dip_dates.add(d)
                for item in dipped:
                    pt = point_lookup.get((item["slot_id"], d))
                    if pt is not None:
                        pt["is_anomaly"] = True
                worst = min(dipped, key=lambda x: x["delta_pct"])
                anomalies.append(
                    {
                        "type": "calibration_dip",
                        "label": _anomaly_label("calibration_dip"),
                        "severity": "critical" if med <= -25.0 else "warning",
                        "date": d,
                        "slot_code": worst["slot_code"],
                        "measurement_id": worst["measurement_id"],
                        "delta_pct": round(med, 1),
                        "message": (
                            f"Systematic {med:.1f}% median drop on {d} across "
                            f"{len(dipped)}/{len(step_items)} corals (worst: {worst['slot_code']} "
                            f"{worst['delta_pct']:.1f}%) — inspect ruler calibration."
                        ),
                    }
                )
                continue

        # 1b. V-shaped under-calibration dip (e.g., Sep 2025 CPCe systematic under-scaling)
        if len(vdip_items) >= 3:
            resids = [item["delta_pct"] for item in vdip_items]
            med_resid = statistics.median(resids)
            under = [item for item in vdip_items if item["delta_pct"] <= -18.0]
            if med_resid <= -18.0 and len(under) >= max(3, math.ceil(len(vdip_items) * 0.5)):
                calibration_dip_dates.add(d)
                for item in under:
                    pt = point_lookup.get((item["slot_id"], d))
                    if pt is not None:
                        pt["is_anomaly"] = True
                worst = min(under, key=lambda x: x["delta_pct"])
                anomalies.append(
                    {
                        "type": "calibration_dip",
                        "label": _anomaly_label("calibration_dip"),
                        "severity": "warning",
                        "date": d,
                        "slot_code": worst["slot_code"],
                        "measurement_id": worst["measurement_id"],
                        "delta_pct": round(med_resid, 1),
                        "message": (
                            f"Systematic {med_resid:.1f}% session-wide under-scaling dip on {d} "
                            f"across {len(under)}/{len(vdip_items)} corals relative to longitudinal "
                            f"trend — inspect ruler calibration."
                        ),
                    }
                )
                continue

        # 2. Individual shrinkage/mortality spikes (>25% drop while session median is positive)
        if step_items:
            med = statistics.median([item["delta_pct"] for item in step_items])
            for item in step_items:
                if item["delta_pct"] <= -25.0 and (med > 0.0 or len(step_items) == 1):
                    pt = point_lookup.get((item["slot_id"], d))
                    if pt is not None:
                        pt["is_anomaly"] = True
                    anomalies.append(
                        {
                            "type": "shrinkage_alert",
                            "label": _anomaly_label("shrinkage_alert"),
                            "severity": "critical" if item["delta_pct"] <= -40.0 else "warning",
                            "date": d,
                            "slot_code": item["slot_code"],
                            "measurement_id": item["measurement_id"],
                            "delta_pct": round(item["delta_pct"], 1),
                            "message": (
                                f"{item['slot_code']} shrank {item['delta_pct']:.1f}% on {d} "
                                f"while session median was {med:+.1f}% — inspect for breakage or mortality."
                            ),
                        }
                    )

    # 3. Bleaching / Disease outbreak spikes (>10% of active/tracked fragments)
    tracked_slots = [s for s in survival_matrix if s["status"] != "replanted"]
    n_tracked = len(tracked_slots)
    latest_date = dates[-1] if dates else ""

    if n_tracked > 0:
        bleached_slots = [
            s for s in tracked_slots if {"bleached", "partially_bleached"} & set(s["conditions"])
        ]
        bleaching_frac = len(bleached_slots) / float(n_tracked)
        if bleaching_frac > 0.10:
            pct = round(bleaching_frac * 100.0, 1)
            lead = bleached_slots[0]
            codes = ", ".join(s["slot_code"] for s in bleached_slots[:5])
            anomalies.append(
                {
                    "type": "bleaching_spike",
                    "label": _anomaly_label("bleaching_spike"),
                    "severity": "critical" if pct >= 25.0 else "warning",
                    "date": latest_date,
                    "slot_code": lead["slot_code"],
                    "measurement_id": int(lead["latest_measurement_id"] or 0),
                    "delta_pct": pct,
                    "message": (
                        f"Bleaching alert: {len(bleached_slots)}/{n_tracked} active fragments "
                        f"({pct:.1f}%) affected ({codes})."
                    ),
                }
            )

        diseased_slots = [s for s in tracked_slots if "diseased" in set(s["conditions"])]
        disease_frac = len(diseased_slots) / float(n_tracked)
        if disease_frac > 0.10:
            pct = round(disease_frac * 100.0, 1)
            lead = diseased_slots[0]
            codes = ", ".join(s["slot_code"] for s in diseased_slots[:5])
            anomalies.append(
                {
                    "type": "disease_spike",
                    "label": _anomaly_label("disease_spike"),
                    "severity": "critical" if pct >= 25.0 else "warning",
                    "date": latest_date,
                    "slot_code": lead["slot_code"],
                    "measurement_id": int(lead["latest_measurement_id"] or 0),
                    "delta_pct": pct,
                    "message": (
                        f"Disease alert: {len(diseased_slots)}/{n_tracked} active fragments "
                        f"({pct:.1f}%) show disease signs ({codes})."
                    ),
                }
            )

    # KPIs
    active_fragments = sum(1 for s in survival_matrix if s["status"] == "active")
    alive_count = sum(1 for s in tracked_slots if s["health_severity"] not in ("dead", "missing"))
    survival_pct = round((alive_count / float(n_tracked)) * 100.0, 1) if n_tracked > 0 else 0.0
    mean_growth = (
        round(sum(growth_rates_cm2_per_month) / len(growth_rates_cm2_per_month), 2)
        if growth_rates_cm2_per_month
        else 0.0
    )
    health_alerts = sum(
        1 for s in tracked_slots if s["health_severity"] in ("warning", "critical", "dead", "missing")
    )

    return {
        "engine": engine,
        "kpis": {
            "active_fragments": active_fragments,
            "survival_pct": survival_pct,
            "mean_growth_cm2_per_month": mean_growth,
            "health_alerts": health_alerts,
            "anomaly_count": len(anomalies),
            "reviewed_count": int(kpi_agg["reviewed_count"]),
            "total_measurements": int(kpi_agg["total_measurements"]),
        },
        "dates": dates,
        "series": series,
        "survival_matrix": survival_matrix,
        "anomalies": anomalies,
    }


def get_analytics_overview(
    conn: sqlite3.Connection,
    *,
    nursery_id: int | None = None,
    structure_id: int | None = None,
    species: str | None = None,
    include_duplicates: bool = False,
    use_chdb: bool | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Compute longitudinal KPIs, replant-split growth series, survival matrix, and anomalies.

    Uses embedded ClickHouse ``chDB`` querying the local Parquet snapshot by default,
    falling back seamlessly to SQLite with an identical JSON schema when ``chdb`` is
    unavailable or ``use_chdb=False``.
    """
    cfg = settings or get_settings()
    try_chdb = True if use_chdb is None else bool(use_chdb)

    if try_chdb:
        try:
            meas_path = refresh_parquet_snapshot(conn, settings=cfg)
            slots_path = meas_path.parent / SLOTS_PARQUET_FILENAME
            meas_rows, slot_rows, kpi_agg = _query_via_chdb(
                meas_path,
                slots_path,
                nursery_id=nursery_id,
                structure_id=structure_id,
                species=species,
                include_duplicates=include_duplicates,
            )
            return _build_overview_payload("chdb", meas_rows, slot_rows, kpi_agg)
        except Exception as exc:
            logger.warning("chDB analytics query failed (%s); falling back to SQLite.", exc)

    meas_rows, slot_rows, kpi_agg = _query_via_sqlite(
        conn,
        nursery_id=nursery_id,
        structure_id=structure_id,
        species=species,
        include_duplicates=include_duplicates,
    )
    return _build_overview_payload("sqlite", meas_rows, slot_rows, kpi_agg)
