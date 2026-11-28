"""Nursery and coral slot management routes (including replant cycle preservation)."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from polyp_vision.api.config import Settings, get_settings
from polyp_vision.api.db import (
    get_db,
    get_or_create_default_structure,
    make_fragment_uid,
    utc_now_iso,
)

router = APIRouter(prefix="/api", tags=["nursery"])


def _get_settings(request: Request) -> Settings:
    return getattr(request.app.state, "settings", None) or get_settings()


class CreateNurseryRequest(BaseModel):
    name: str
    site: str = ""
    structure_name: str = "Rope A"
    default_species: str = "Acropora sp."
    notes: str = ""


class NurseryResponse(BaseModel):
    id: int
    name: str
    site: str
    notes: str
    enrolled_corals: int
    sessions_count: int
    reid_ready: bool
    reid_last_trained_at: str | None = None
    created_at: str


class CoralSlotResponse(BaseModel):
    id: int
    nursery_id: int
    structure_id: int | None = None
    structure_name: str
    slot_code: str
    replant_cycle: int
    fragment_uid: str
    species: str
    status: str
    latest_measurement_id: int | None = None
    latest_date: str | None = None
    latest_area_cm2: float | None = None
    latest_conditions: list[str] = Field(default_factory=list)
    latest_review_status: str | None = None


class UpdateSlotRequest(BaseModel):
    species: str | None = None
    status: str | None = None
    slot_code: str | None = None
    notes: str | None = None


class ReplantSlotRequest(BaseModel):
    species: str | None = None
    notes: str = ""
    replant_date: str | None = None


def _build_nursery_response(conn: sqlite3.Connection, row: sqlite3.Row) -> NurseryResponse:
    nid = int(row["id"])
    enrolled_corals = int(
        conn.execute(
            "SELECT COUNT(*) FROM coral_slots WHERE nursery_id = ? AND status = 'active'",
            (nid,),
        ).fetchone()[0]
    )
    sessions_count = int(
        conn.execute(
            "SELECT COUNT(*) FROM monitoring_sessions WHERE nursery_id = ?",
            (nid,),
        ).fetchone()[0]
    )
    adapter_row = conn.execute(
        "SELECT trained_at, n_classes FROM reid_adapters WHERE nursery_id = ? ORDER BY trained_at DESC LIMIT 1",
        (nid,),
    ).fetchone()
    emb_count = int(
        conn.execute(
            "SELECT COUNT(*) FROM coral_embeddings WHERE nursery_id = ?",
            (nid,),
        ).fetchone()[0]
    )
    reid_ready = bool((adapter_row is not None and int(adapter_row["n_classes"]) > 0) or emb_count > 0)
    reid_last_trained_at = str(adapter_row["trained_at"]) if adapter_row is not None else None

    return NurseryResponse(
        id=nid,
        name=str(row["name"]),
        site=str(row["site"] or ""),
        notes=str(row["notes"] or ""),
        enrolled_corals=enrolled_corals,
        sessions_count=sessions_count,
        reid_ready=reid_ready,
        reid_last_trained_at=reid_last_trained_at,
        created_at=str(row["created_at"]),
    )


def _build_slot_response(conn: sqlite3.Connection, row: sqlite3.Row) -> CoralSlotResponse:
    slot_id = int(row["id"])
    latest = conn.execute(
        """
        SELECT m.id, s.dive_date, m.area_cm2, m.conditions_json, m.review_status
        FROM measurements m
        JOIN monitoring_sessions s ON s.id = m.session_id
        WHERE m.slot_id = ?
        ORDER BY m.is_duplicate ASC, s.dive_date DESC, m.id DESC
        LIMIT 1
        """,
        (slot_id,),
    ).fetchone()

    latest_conditions: list[str] = []
    if latest is not None and latest["conditions_json"]:
        try:
            latest_conditions = list(json.loads(latest["conditions_json"]))
        except json.JSONDecodeError:
            latest_conditions = []

    return CoralSlotResponse(
        id=slot_id,
        nursery_id=int(row["nursery_id"]),
        structure_id=int(row["structure_id"]) if row["structure_id"] is not None else None,
        structure_name=str(row["structure_name"] or "Rope A"),
        slot_code=str(row["slot_code"]),
        replant_cycle=int(row["replant_cycle"]),
        fragment_uid=str(row["fragment_uid"]),
        species=str(row["species"] or "Acropora sp."),
        status=str(row["status"]),
        latest_measurement_id=int(latest["id"]) if latest is not None else None,
        latest_date=str(latest["dive_date"]) if latest is not None else None,
        latest_area_cm2=round(float(latest["area_cm2"]), 4)
        if (latest is not None and latest["area_cm2"] is not None)
        else None,
        latest_conditions=latest_conditions,
        latest_review_status=str(latest["review_status"]) if latest is not None else None,
    )


@router.get("/nurseries", response_model=list[NurseryResponse])
def list_nurseries(request: Request) -> list[NurseryResponse]:
    """List all nurseries with enrolled coral counts, session counts, and Re-ID readiness."""
    settings = _get_settings(request)
    with get_db(settings.db_path) as conn:
        rows = conn.execute("SELECT * FROM nurseries ORDER BY id ASC").fetchall()
        return [_build_nursery_response(conn, r) for r in rows]


@router.post("/nurseries", response_model=NurseryResponse, status_code=201)
def create_nursery(req: CreateNurseryRequest, request: Request) -> NurseryResponse:
    """Create a new coral nursery with its initial structure."""
    name = req.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Nursery name must not be empty.")

    settings = _get_settings(request)
    now = utc_now_iso()
    with get_db(settings.db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO nurseries (name, site, default_species, notes, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                name,
                req.site.strip(),
                req.default_species.strip() or "Acropora sp.",
                req.notes.strip(),
                now,
            ),
        )
        nursery_id = int(cur.lastrowid)
        struct_name = req.structure_name.strip() or "Rope A"
        conn.execute(
            """
            INSERT INTO structures (nursery_id, name, structure_type, notes, created_at)
            VALUES (?, ?, 'rope', '', ?)
            """,
            (nursery_id, struct_name, now),
        )
        row = conn.execute("SELECT * FROM nurseries WHERE id = ?", (nursery_id,)).fetchone()
        assert row is not None
        return _build_nursery_response(conn, row)


@router.get("/nurseries/{nursery_id}/slots", response_model=list[CoralSlotResponse])
def list_nursery_slots(nursery_id: int, request: Request) -> list[CoralSlotResponse]:
    """Return all coral slots (active + historical replant cycles) with latest measurement summary."""
    settings = _get_settings(request)
    with get_db(settings.db_path) as conn:
        nrow = conn.execute("SELECT id FROM nurseries WHERE id = ?", (nursery_id,)).fetchone()
        if nrow is None:
            raise HTTPException(status_code=404, detail=f"Nursery {nursery_id} not found.")

        rows = conn.execute(
            """
            SELECT cs.*, COALESCE(st.name, 'Rope A') AS structure_name
            FROM coral_slots cs
            LEFT JOIN structures st ON st.id = cs.structure_id
            WHERE cs.nursery_id = ?
            ORDER BY cs.slot_code ASC, cs.replant_cycle ASC
            """,
            (nursery_id,),
        ).fetchall()
        return [_build_slot_response(conn, r) for r in rows]


@router.patch("/slots/{slot_id}", response_model=CoralSlotResponse)
def update_slot(slot_id: int, req: UpdateSlotRequest, request: Request) -> CoralSlotResponse:
    """Update coral slot species, status, slot_code, or notes."""
    settings = _get_settings(request)
    with get_db(settings.db_path) as conn:
        existing = conn.execute(
            """
            SELECT cs.*, COALESCE(st.name, 'Rope A') AS structure_name
            FROM coral_slots cs
            LEFT JOIN structures st ON st.id = cs.structure_id
            WHERE cs.id = ?
            """,
            (slot_id,),
        ).fetchone()
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Coral slot {slot_id} not found.")

        updates: list[str] = ["updated_at = ?"]
        params: list[Any] = [utc_now_iso()]

        if req.species is not None:
            updates.append("species = ?")
            params.append(req.species.strip())
        if req.status is not None:
            updates.append("status = ?")
            params.append(req.status.strip())
        if req.notes is not None:
            updates.append("notes = ?")
            params.append(req.notes)
        if req.slot_code is not None:
            new_code = req.slot_code.strip().upper()
            if not new_code:
                raise HTTPException(status_code=400, detail="slot_code must not be empty.")
            updates.append("slot_code = ?")
            params.append(new_code)
            new_uid = make_fragment_uid(
                int(existing["nursery_id"]),
                str(existing["structure_name"]),
                new_code,
                int(existing["replant_cycle"]),
            )
            updates.append("fragment_uid = ?")
            params.append(new_uid)

        params.append(slot_id)
        try:
            conn.execute(f"UPDATE coral_slots SET {', '.join(updates)} WHERE id = ?", params)
        except sqlite3.IntegrityError as exc:
            raise HTTPException(
                status_code=409,
                detail=f"Slot update conflicts with an existing slot code/cycle: {exc}",
            ) from exc

        updated = conn.execute(
            """
            SELECT cs.*, COALESCE(st.name, 'Rope A') AS structure_name
            FROM coral_slots cs
            LEFT JOIN structures st ON st.id = cs.structure_id
            WHERE cs.id = ?
            """,
            (slot_id,),
        ).fetchone()
        assert updated is not None
        return _build_slot_response(conn, updated)


@router.post("/slots/{slot_id}/replant", response_model=CoralSlotResponse)
def replant_slot(
    slot_id: int,
    request: Request,
    req: ReplantSlotRequest | None = None,
) -> CoralSlotResponse:
    """Mark prior cycle as `replanted` (preserving ALL historical measurements) and create cycle + 1."""
    body = req or ReplantSlotRequest()
    settings = _get_settings(request)
    now = utc_now_iso()

    with get_db(settings.db_path) as conn:
        old_slot = conn.execute(
            """
            SELECT cs.*, COALESCE(st.name, 'Rope A') AS structure_name
            FROM coral_slots cs
            LEFT JOIN structures st ON st.id = cs.structure_id
            WHERE cs.id = ?
            """,
            (slot_id,),
        ).fetchone()
        if old_slot is None:
            raise HTTPException(status_code=404, detail=f"Coral slot {slot_id} not found.")

        nursery_id = int(old_slot["nursery_id"])
        code = str(old_slot["slot_code"]).strip().upper()
        struct_id = (
            int(old_slot["structure_id"])
            if old_slot["structure_id"] is not None
            else get_or_create_default_structure(conn, nursery_id)[0]
        )
        struct_name = str(old_slot["structure_name"] or "Rope A")

        # Mark existing active cycle(s) for this slot_code as replanted — never deletes measurements!
        conn.execute(
            """
            UPDATE coral_slots
            SET status = 'replanted', updated_at = ?
            WHERE nursery_id = ? AND UPPER(slot_code) = ? AND (status = 'active' OR id = ?)
            """,
            (now, nursery_id, code, slot_id),
        )

        max_row = conn.execute(
            "SELECT MAX(replant_cycle) AS max_c FROM coral_slots WHERE nursery_id = ? AND UPPER(slot_code) = ?",
            (nursery_id, code),
        ).fetchone()
        next_cycle = int(max_row["max_c"] or 0) + 1

        species = (body.species or "").strip() or str(old_slot["species"] or "Acropora sp.")
        notes = body.notes.strip()
        if body.replant_date:
            prefix = f"Replanted {body.replant_date}"
            notes = f"{prefix}: {notes}" if notes else prefix

        uid = make_fragment_uid(nursery_id, struct_name, code, next_cycle)
        cur = conn.execute(
            """
            INSERT INTO coral_slots (
                nursery_id, structure_id, slot_code, replant_cycle, fragment_uid,
                species, status, notes, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?, ?)
            """,
            (nursery_id, struct_id, code, next_cycle, uid, species, notes, now, now),
        )
        new_id = int(cur.lastrowid)
        new_row = conn.execute(
            """
            SELECT cs.*, COALESCE(st.name, 'Rope A') AS structure_name
            FROM coral_slots cs
            LEFT JOIN structures st ON st.id = cs.structure_id
            WHERE cs.id = ?
            """,
            (new_id,),
        ).fetchone()
        assert new_row is not None
        return _build_slot_response(conn, new_row)
