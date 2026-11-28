"""CPCe-compatible Excel (.xlsx) workbook and tidy longitudinal CSV exporter."""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import sqlite3
from collections import defaultdict
from typing import Any

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


def _parse_json_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        val = json.loads(raw)
        if isinstance(val, list):
            return [str(x) for x in val if x]
    except (json.JSONDecodeError, TypeError):
        pass
    return []


def _parse_json_dict(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        val = json.loads(raw)
        if isinstance(val, dict):
            return val
    except (json.JSONDecodeError, TypeError):
        pass
    return {}


def _parse_iso_date(date_str: str) -> dt.date | None:
    if not date_str:
        return None
    try:
        return dt.date.fromisoformat(str(date_str).strip()[:10])
    except ValueError:
        return None


def _fetch_export_rows(
    conn: sqlite3.Connection,
    *,
    nursery_id: int | None = None,
    accepted_only: bool = False,
    exclude_duplicates: bool = True,
) -> list[dict[str, Any]]:
    clauses = ["m.review_status != 'excluded'"]
    params: list[Any] = []
    if nursery_id is not None:
        clauses.append("m.nursery_id = ?")
        params.append(int(nursery_id))
    if accepted_only:
        clauses.append("m.review_status = 'accepted'")
    if exclude_duplicates:
        clauses.append("m.is_duplicate = 0")

    where_sql = " AND ".join(clauses)
    rows = conn.execute(
        f"""
        SELECT
            m.id AS measurement_id,
            m.nursery_id AS nursery_id,
            COALESCE(n.name, '') AS nursery_name,
            m.session_id AS session_id,
            COALESCE(ms.dive_date, '') AS dive_date,
            m.slot_id AS slot_id,
            COALESCE(cs.slot_code, 'UNASSIGNED') AS slot_code,
            COALESCE(cs.replant_cycle, 1) AS replant_cycle,
            COALESCE(cs.fragment_uid, '') AS fragment_uid,
            COALESCE(cs.species, 'Acropora sp.') AS species,
            COALESCE(cs.status, 'active') AS slot_status,
            COALESCE(st.name, 'Default') AS structure_name,
            m.filename AS filename,
            m.md5_hash AS md5_hash,
            m.is_duplicate AS is_duplicate,
            m.duplicate_of_id AS duplicate_of_id,
            m.area_cm2 AS area_cm2,
            m.area_px AS area_px,
            m.px_per_cm AS px_per_cm,
            m.ruler_type AS ruler_type,
            m.ruler_confidence AS ruler_confidence,
            m.is_ruler_manual AS is_ruler_manual,
            m.seg_model AS seg_model,
            m.is_mask_edited AS is_mask_edited,
            m.review_status AS review_status,
            m.conditions_json AS conditions_json,
            m.triage_json AS triage_json,
            m.notes AS notes
        FROM measurements m
        JOIN monitoring_sessions ms ON ms.id = m.session_id
        JOIN nurseries n ON n.id = m.nursery_id
        LEFT JOIN coral_slots cs ON cs.id = m.slot_id
        LEFT JOIN structures st ON st.id = cs.structure_id
        WHERE {where_sql}
        ORDER BY ms.dive_date ASC, COALESCE(cs.slot_code, m.filename) ASC, COALESCE(cs.replant_cycle, 1) ASC, m.id ASC
        """,
        params,
    ).fetchall()
    return [dict(r) for r in rows]


def _fetch_duplicate_cell_lookup(
    conn: sqlite3.Connection,
    *,
    nursery_id: int | None = None,
) -> dict[tuple[str, int, str], dict[str, Any]]:
    """Index duplicate measurements by `(slot_code, replant_cycle, dive_date)` with origin details."""
    clauses = ["m.is_duplicate = 1", "m.review_status != 'excluded'"]
    params: list[Any] = []
    if nursery_id is not None:
        clauses.append("m.nursery_id = ?")
        params.append(int(nursery_id))

    where_sql = " AND ".join(clauses)
    rows = conn.execute(
        f"""
        SELECT
            COALESCE(cs.slot_code, 'UNASSIGNED') AS slot_code,
            COALESCE(cs.replant_cycle, 1) AS replant_cycle,
            COALESCE(ms.dive_date, '') AS dive_date,
            m.review_status AS review_status,
            orig_ms.dive_date AS orig_dive_date,
            orig.filename AS orig_filename
        FROM measurements m
        JOIN monitoring_sessions ms ON ms.id = m.session_id
        LEFT JOIN coral_slots cs ON cs.id = m.slot_id
        LEFT JOIN measurements orig ON orig.id = m.duplicate_of_id
        LEFT JOIN monitoring_sessions orig_ms ON orig_ms.id = orig.session_id
        WHERE {where_sql}
        ORDER BY m.id ASC
        """,
        params,
    ).fetchall()

    lookup: dict[tuple[str, int, str], dict[str, Any]] = {}
    for r in rows:
        orig_date = str(r["orig_dive_date"]) if r["orig_dive_date"] else ""
        orig_file = str(r["orig_filename"]) if r["orig_filename"] else ""
        if orig_date and orig_file:
            dup_of: str | None = f"{orig_date} ({orig_file})"
        elif orig_date:
            dup_of = orig_date
        elif orig_file:
            dup_of = orig_file
        else:
            dup_of = None
        key = (str(r["slot_code"]), int(r["replant_cycle"]), str(r["dive_date"]))
        lookup[key] = {
            "review_status": str(r["review_status"]) if r["review_status"] else None,
            "duplicate_of": dup_of,
        }
    return lookup


def _assemble_export_tables(
    conn: sqlite3.Connection,
    *,
    nursery_id: int | None = None,
    accepted_only: bool = False,
    exclude_duplicates: bool = True,
) -> dict[str, Any]:
    rows = _fetch_export_rows(
        conn,
        nursery_id=nursery_id,
        accepted_only=accepted_only,
        exclude_duplicates=exclude_duplicates,
    )
    dup_lookup = _fetch_duplicate_cell_lookup(conn, nursery_id=nursery_id)
    dates = sorted({str(r["dive_date"]) for r in rows if r.get("dive_date")})

    # Detect which slot_codes have >1 replant_cycle so single-cycle corals stay "B1"
    # (matching Data/CPCE Result Growth Rate.xlsx 1:1) while multi-cycle slots become "B1#1", "B1#2".
    cycles_per_code: dict[str, set[int]] = defaultdict(set)
    for r in rows:
        if r.get("slot_id") is not None:
            cycles_per_code[str(r["slot_code"])].add(int(r["replant_cycle"]))

    def _matrix_code(slot_code: str, replant_cycle: int) -> str:
        if len(cycles_per_code.get(slot_code, {1})) > 1 or replant_cycle > 1:
            return f"{slot_code}#{replant_cycle}"
        return slot_code

    # Group by (slot_id or filename, matrix_code) for Sheet 1 & Sheet 3
    grouped: dict[tuple[str, int, int], dict[str, Any]] = {}
    for r in rows:
        code = str(r["slot_code"])
        cycle = int(r["replant_cycle"])
        sid = int(r["slot_id"]) if r.get("slot_id") is not None else -int(r["measurement_id"])
        key = (code, cycle, sid)
        entry = grouped.setdefault(
            key,
            {
                "matrix_code": _matrix_code(code, cycle),
                "nursery_name": str(r["nursery_name"]),
                "structure_name": str(r["structure_name"]),
                "slot_code": code,
                "replant_cycle": cycle,
                "fragment_uid": str(r["fragment_uid"]),
                "species": str(r["species"]),
                "slot_status": str(r["slot_status"]),
                "by_date": {},
            },
        )
        d = str(r["dive_date"])
        existing = entry["by_date"].get(d)
        if existing is None or (
            (1 if r["review_status"] == "accepted" else 0, int(r["measurement_id"]))
            >= (1 if existing["review_status"] == "accepted" else 0, int(existing["measurement_id"]))
        ):
            entry["by_date"][d] = r

    sorted_groups = sorted(grouped.values(), key=lambda g: (g["slot_code"], g["replant_cycle"], g["matrix_code"]))

    # Sheet 1: CPCe Growth Matrix (plus lightweight per-date cell_meta for UI preview)
    matrix_columns = ["Code", *dates]
    matrix_rows: list[dict[str, Any]] = []
    for g in sorted_groups:
        row_obj: dict[str, Any] = {"Code": g["matrix_code"]}
        cell_meta: dict[str, dict[str, Any]] = {}
        for d in dates:
            m = g["by_date"].get(d)
            dup_info = dup_lookup.get((g["slot_code"], g["replant_cycle"], d))
            area = float(m["area_cm2"]) if (m and m.get("area_cm2") is not None) else None
            row_obj[d] = area
            if m is not None:
                is_dup = bool(m.get("is_duplicate"))
                if is_dup:
                    cell_meta[d] = {
                        "status": "duplicate",
                        "review_status": str(m["review_status"]) if m.get("review_status") else None,
                        "duplicate_of": dup_info["duplicate_of"] if dup_info else None,
                    }
                elif area is not None:
                    cell_meta[d] = {
                        "status": "measured",
                        "review_status": str(m["review_status"]) if m.get("review_status") else None,
                        "duplicate_of": None,
                    }
                else:
                    cell_meta[d] = {
                        "status": "not_surveyed",
                        "review_status": str(m["review_status"]) if m.get("review_status") else None,
                        "duplicate_of": None,
                    }
            elif dup_info is not None:
                cell_meta[d] = {
                    "status": "duplicate",
                    "review_status": dup_info["review_status"],
                    "duplicate_of": dup_info["duplicate_of"],
                }
            else:
                cell_meta[d] = {
                    "status": "not_surveyed",
                    "review_status": None,
                    "duplicate_of": None,
                }
        row_obj["cell_meta"] = cell_meta
        matrix_rows.append(row_obj)

    # Sheet 2: Health & Audit Log
    audit_columns = [
        "measurement_id",
        "nursery",
        "structure",
        "dive_date",
        "slot_code",
        "replant_cycle",
        "fragment_uid",
        "species",
        "filename",
        "area_cm2",
        "area_px",
        "px_per_cm",
        "ruler_type",
        "ruler_confidence",
        "is_ruler_manual",
        "seg_model",
        "is_mask_edited",
        "is_duplicate",
        "review_status",
        "conditions",
        "triage_decision",
        "triage_priority",
        "notes",
    ]
    audit_rows: list[dict[str, Any]] = []
    for r in rows:
        conds = _parse_json_list(r.get("conditions_json"))
        triage = _parse_json_dict(r.get("triage_json"))
        audit_rows.append(
            {
                "measurement_id": int(r["measurement_id"]),
                "nursery": str(r["nursery_name"]),
                "structure": str(r["structure_name"]),
                "dive_date": str(r["dive_date"]),
                "slot_code": str(r["slot_code"]),
                "replant_cycle": int(r["replant_cycle"]),
                "fragment_uid": str(r["fragment_uid"]),
                "species": str(r["species"]),
                "filename": str(r["filename"]),
                "area_cm2": float(r["area_cm2"]) if r.get("area_cm2") is not None else None,
                "area_px": int(r["area_px"] or 0),
                "px_per_cm": round(float(r["px_per_cm"]), 2) if r.get("px_per_cm") is not None else None,
                "ruler_type": str(r["ruler_type"]),
                "ruler_confidence": round(float(r["ruler_confidence"] or 0.0), 3),
                "is_ruler_manual": bool(r["is_ruler_manual"]),
                "seg_model": str(r["seg_model"]),
                "is_mask_edited": bool(r["is_mask_edited"]),
                "is_duplicate": bool(r["is_duplicate"]),
                "review_status": str(r["review_status"]),
                "conditions": ", ".join(conds),
                "triage_decision": str(triage.get("decision") or ""),
                "triage_priority": str(triage.get("priority") or ""),
                "notes": str(r["notes"] or ""),
            }
        )

    # Sheet 3: Growth Summary
    summary_columns = [
        "nursery",
        "structure",
        "slot_code",
        "replant_cycle",
        "fragment_uid",
        "species",
        "status",
        "n_dives",
        "baseline_date",
        "baseline_area_cm2",
        "latest_date",
        "latest_area_cm2",
        "net_growth_cm2",
        "growth_pct",
        "growth_cm2_per_month",
        "latest_conditions",
    ]
    summary_rows: list[dict[str, Any]] = []
    for g in sorted_groups:
        ordered_dates = sorted(g["by_date"].keys())
        valid_pts = [
            (d, float(g["by_date"][d]["area_cm2"]))
            for d in ordered_dates
            if g["by_date"][d].get("area_cm2") is not None
        ]
        baseline_date = valid_pts[0][0] if valid_pts else (ordered_dates[0] if ordered_dates else None)
        baseline_area = float(valid_pts[0][1]) if valid_pts else None
        latest_date = valid_pts[-1][0] if valid_pts else (ordered_dates[-1] if ordered_dates else None)
        latest_area = float(valid_pts[-1][1]) if valid_pts else None

        net_growth_cm2: float | None = None
        growth_pct: float | None = None
        cm2_per_month: float | None = None
        if len(valid_pts) >= 2 and baseline_area is not None and latest_area is not None:
            net_growth_cm2 = round(latest_area - baseline_area, 3)
            if baseline_area > 0:
                growth_pct = round(((latest_area - baseline_area) / baseline_area) * 100.0, 2)
            d0 = _parse_iso_date(valid_pts[0][0])
            d1 = _parse_iso_date(valid_pts[-1][0])
            if d0 and d1 and (d1 - d0).days > 0:
                months = (d1 - d0).days / 30.4375
                cm2_per_month = round((latest_area - baseline_area) / months, 3)

        latest_m = g["by_date"][ordered_dates[-1]] if ordered_dates else None
        latest_conds = _parse_json_list(latest_m.get("conditions_json")) if latest_m else []

        summary_rows.append(
            {
                "nursery": g["nursery_name"],
                "structure": g["structure_name"],
                "slot_code": g["slot_code"],
                "replant_cycle": g["replant_cycle"],
                "fragment_uid": g["fragment_uid"],
                "species": g["species"],
                "status": g["slot_status"],
                "n_dives": len(ordered_dates),
                "baseline_date": baseline_date,
                "baseline_area_cm2": baseline_area,
                "latest_date": latest_date,
                "latest_area_cm2": latest_area,
                "net_growth_cm2": net_growth_cm2,
                "growth_pct": growth_pct,
                "growth_cm2_per_month": cm2_per_month,
                "latest_conditions": ", ".join(latest_conds),
            }
        )

    return {
        "dates": dates,
        "matrix_columns": matrix_columns,
        "matrix_rows": matrix_rows,
        "audit_columns": audit_columns,
        "audit_rows": audit_rows,
        "summary_columns": summary_columns,
        "summary_rows": summary_rows,
    }


def build_export_preview(
    conn: sqlite3.Connection,
    *,
    nursery_id: int | None = None,
    accepted_only: bool = False,
    exclude_duplicates: bool = True,
) -> dict[str, Any]:
    """Return structured JSON previews of all 3 workbook sheets for the Export UI."""
    data = _assemble_export_tables(
        conn,
        nursery_id=nursery_id,
        accepted_only=accepted_only,
        exclude_duplicates=exclude_duplicates,
    )
    return {
        "nursery_id": nursery_id,
        "accepted_only": accepted_only,
        "exclude_duplicates": exclude_duplicates,
        "dates": data["dates"],
        "sheets": [
            {
                "name": "CPCe Growth Matrix",
                "key": "cpce_growth_matrix",
                "columns": data["matrix_columns"],
                "rows": data["matrix_rows"],
                "total_rows": len(data["matrix_rows"]),
            },
            {
                "name": "Health & Audit Log",
                "key": "health_audit_log",
                "columns": data["audit_columns"],
                "rows": data["audit_rows"],
                "total_rows": len(data["audit_rows"]),
            },
            {
                "name": "Growth Summary",
                "key": "growth_summary",
                "columns": data["summary_columns"],
                "rows": data["summary_rows"],
                "total_rows": len(data["summary_rows"]),
            },
        ],
        "cpce_matrix": data["matrix_rows"],
        "health_audit_log": data["audit_rows"],
        "growth_summary": data["summary_rows"],
    }


def _style_header_row(ws: Any, row_idx: int, col_count: int) -> None:
    fill = PatternFill(start_color="0F2942", end_color="0F2942", fill_type="solid")
    font = Font(bold=True, color="FFFFFF")
    for col in range(1, col_count + 1):
        cell = ws.cell(row=row_idx, column=col)
        cell.fill = fill
        cell.font = font
        cell.alignment = Alignment(horizontal="center", vertical="center")


def _auto_fit_columns(ws: Any, min_width: int = 12, max_width: int = 36) -> None:
    for col_idx in range(1, ws.max_column + 1):
        letter = get_column_letter(col_idx)
        longest = min_width
        for row_idx in range(1, min(ws.max_row, 200) + 1):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is not None:
                longest = max(longest, min(max_width, len(str(val)) + 3))
        ws.column_dimensions[letter].width = longest


def export_cpce_xlsx(
    conn: sqlite3.Connection,
    *,
    nursery_id: int | None = None,
    accepted_only: bool = False,
    exclude_duplicates: bool = True,
) -> bytes:
    """Build a 3-sheet CPCe-compatible `.xlsx` workbook in memory.

    Sheet 1 (`CPCe Growth Matrix`) matches `Data/CPCE Result Growth Rate.xlsx` so it
    round-trips cleanly through `polyp_vision.dataset.load_ground_truth_excel()`.
    """
    data = _assemble_export_tables(
        conn,
        nursery_id=nursery_id,
        accepted_only=accepted_only,
        exclude_duplicates=exclude_duplicates,
    )
    dates: list[str] = data["dates"]

    wb = openpyxl.Workbook()

    # ------------------------------------------------------------------
    # Sheet 1: CPCe Growth Matrix (must remain active / first worksheet!)
    # ------------------------------------------------------------------
    ws1 = wb.active
    ws1.title = "CPCe Growth Matrix"

    # Row 0 (Excel Row 1): ["Code", "Projected Planar Area (cm²)", None, ...]
    ws1.cell(row=1, column=1, value="Code")
    ws1.cell(row=1, column=2, value="Projected Planar Area (cm²)")
    if len(dates) >= 2:
        ws1.merge_cells(start_row=1, start_column=2, end_row=1, end_column=1 + len(dates))
    _style_header_row(ws1, 1, max(2, 1 + len(dates)))

    # Row 1 (Excel Row 2): [None, datetime(date1), datetime(date2), ...]
    ws1.cell(row=2, column=1, value=None)
    sub_fill = PatternFill(start_color="E6F1F8", end_color="E6F1F8", fill_type="solid")
    sub_font = Font(bold=True, color="0F2942")
    for idx, date_str in enumerate(dates, start=2):
        parsed = _parse_iso_date(date_str)
        cell = ws1.cell(
            row=2,
            column=idx,
            value=dt.datetime(parsed.year, parsed.month, parsed.day) if parsed else date_str,
        )
        cell.number_format = "yyyy-mm-dd"
        cell.fill = sub_fill
        cell.font = sub_font
        cell.alignment = Alignment(horizontal="center")

    # Row 2+ (Excel Row 3+): [coral_code, area1, area2, ...]
    for r_idx, row_obj in enumerate(data["matrix_rows"], start=3):
        ws1.cell(row=r_idx, column=1, value=row_obj["Code"])
        for c_idx, date_str in enumerate(dates, start=2):
            val = row_obj.get(date_str)
            cell = ws1.cell(row=r_idx, column=c_idx, value=float(val) if val is not None else None)
            if val is not None:
                cell.number_format = "0.000"
    _auto_fit_columns(ws1)

    # ------------------------------------------------------------------
    # Sheet 2: Health & Audit Log
    # ------------------------------------------------------------------
    ws2 = wb.create_sheet(title="Health & Audit Log")
    audit_cols = data["audit_columns"]
    for c_idx, col_name in enumerate(audit_cols, start=1):
        ws2.cell(row=1, column=c_idx, value=col_name)
    _style_header_row(ws2, 1, len(audit_cols))

    for r_idx, row_obj in enumerate(data["audit_rows"], start=2):
        for c_idx, col_name in enumerate(audit_cols, start=1):
            ws2.cell(row=r_idx, column=c_idx, value=row_obj.get(col_name))
    _auto_fit_columns(ws2)

    # ------------------------------------------------------------------
    # Sheet 3: Growth Summary
    # ------------------------------------------------------------------
    ws3 = wb.create_sheet(title="Growth Summary")
    sum_cols = data["summary_columns"]
    for c_idx, col_name in enumerate(sum_cols, start=1):
        ws3.cell(row=1, column=c_idx, value=col_name)
    _style_header_row(ws3, 1, len(sum_cols))

    for r_idx, row_obj in enumerate(data["summary_rows"], start=2):
        for c_idx, col_name in enumerate(sum_cols, start=1):
            ws3.cell(row=r_idx, column=c_idx, value=row_obj.get(col_name))
    _auto_fit_columns(ws3)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def export_longitudinal_csv(
    conn: sqlite3.Connection,
    *,
    nursery_id: int | None = None,
    accepted_only: bool = False,
    exclude_duplicates: bool = True,
) -> str:
    """Export clean tidy long-format CSV containing all filtered measurements & audit fields."""
    data = _assemble_export_tables(
        conn,
        nursery_id=nursery_id,
        accepted_only=accepted_only,
        exclude_duplicates=exclude_duplicates,
    )
    cols = data["audit_columns"]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    writer.writeheader()
    for row_obj in data["audit_rows"]:
        writer.writerow(row_obj)
    return buf.getvalue()
