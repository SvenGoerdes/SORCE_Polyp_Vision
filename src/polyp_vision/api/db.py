"""SQLite WAL persistence layer with full 9-table schema for SORCE Polyp Vision."""

from __future__ import annotations

import datetime as dt
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from polyp_vision.api.config import get_settings

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS nurseries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    site TEXT NOT NULL DEFAULT '',
    default_species TEXT NOT NULL DEFAULT 'Acropora sp.',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS structures (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    nursery_id INTEGER NOT NULL REFERENCES nurseries(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    structure_type TEXT NOT NULL DEFAULT 'rope',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    UNIQUE(nursery_id, name)
);

CREATE TABLE IF NOT EXISTS coral_slots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    nursery_id INTEGER NOT NULL REFERENCES nurseries(id) ON DELETE CASCADE,
    structure_id INTEGER REFERENCES structures(id) ON DELETE SET NULL,
    slot_code TEXT NOT NULL,
    replant_cycle INTEGER NOT NULL DEFAULT 1,
    fragment_uid TEXT NOT NULL UNIQUE,
    species TEXT NOT NULL DEFAULT 'Acropora sp.',
    status TEXT NOT NULL DEFAULT 'active',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(nursery_id, slot_code, replant_cycle)
);

CREATE TABLE IF NOT EXISTS monitoring_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    nursery_id INTEGER NOT NULL REFERENCES nurseries(id) ON DELETE CASCADE,
    dive_date TEXT NOT NULL,
    source_folder TEXT NOT NULL DEFAULT '',
    is_new_nursery_baseline INTEGER NOT NULL DEFAULT 0,
    seg_model TEXT NOT NULL DEFAULT 'isnet',
    ruler_hint TEXT NOT NULL DEFAULT 'auto',
    reid_engine TEXT NOT NULL DEFAULT 'winner_lite_89mb',
    status TEXT NOT NULL DEFAULT 'created',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS measurements (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES monitoring_sessions(id) ON DELETE CASCADE,
    nursery_id INTEGER NOT NULL REFERENCES nurseries(id) ON DELETE CASCADE,
    slot_id INTEGER REFERENCES coral_slots(id) ON DELETE SET NULL,
    filename TEXT NOT NULL,
    source_path TEXT NOT NULL,
    md5_hash TEXT NOT NULL,
    is_duplicate INTEGER NOT NULL DEFAULT 0,
    duplicate_of_id INTEGER REFERENCES measurements(id) ON DELETE SET NULL,
    img_width INTEGER NOT NULL DEFAULT 0,
    img_height INTEGER NOT NULL DEFAULT 0,
    ruler_type TEXT NOT NULL DEFAULT 'failed',
    px_per_cm REAL,
    ruler_confidence REAL NOT NULL DEFAULT 0.0,
    is_ruler_manual INTEGER NOT NULL DEFAULT 0,
    seg_model TEXT NOT NULL DEFAULT 'isnet',
    area_px INTEGER NOT NULL DEFAULT 0,
    area_cm2 REAL,
    is_mask_edited INTEGER NOT NULL DEFAULT 0,
    mask_path TEXT,
    auto_mask_path TEXT,
    ruler_mask_path TEXT,
    crop_path TEXT,
    polygons_json TEXT,
    review_status TEXT NOT NULL DEFAULT 'pending',
    conditions_json TEXT NOT NULL DEFAULT '[]',
    notes TEXT NOT NULL DEFAULT '',
    gemini_json TEXT,
    triage_json TEXT,
    ruler_ms REAL NOT NULL DEFAULT 0.0,
    seg_ms REAL NOT NULL DEFAULT 0.0,
    reid_ms REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    job_type TEXT NOT NULL DEFAULT 'batch_measure_and_match',
    session_id INTEGER REFERENCES monitoring_sessions(id) ON DELETE SET NULL,
    status TEXT NOT NULL DEFAULT 'queued',
    total INTEGER NOT NULL DEFAULT 0,
    processed INTEGER NOT NULL DEFAULT 0,
    current_file TEXT,
    stage TEXT NOT NULL DEFAULT 'queued',
    timings_json TEXT NOT NULL DEFAULT '{}',
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS coral_embeddings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    nursery_id INTEGER NOT NULL REFERENCES nurseries(id) ON DELETE CASCADE,
    slot_id INTEGER NOT NULL REFERENCES coral_slots(id) ON DELETE CASCADE,
    measurement_id INTEGER NOT NULL REFERENCES measurements(id) ON DELETE CASCADE,
    engine TEXT NOT NULL DEFAULT 'winner_lite_89mb',
    dive_date TEXT NOT NULL DEFAULT '',
    area_cm2 REAL,
    embed_dim INTEGER NOT NULL DEFAULT 384,
    n_views INTEGER NOT NULL DEFAULT 1,
    embedding_fp16 BLOB NOT NULL,
    patch_tokens_fp16 BLOB,
    created_at TEXT NOT NULL,
    UNIQUE(measurement_id, engine)
);

CREATE TABLE IF NOT EXISTS reid_adapters (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    nursery_id INTEGER NOT NULL REFERENCES nurseries(id) ON DELETE CASCADE,
    engine TEXT NOT NULL DEFAULT 'winner_lite_89mb',
    adapter_path TEXT NOT NULL,
    slot_ids_json TEXT NOT NULL DEFAULT '[]',
    n_samples INTEGER NOT NULL DEFAULT 0,
    n_classes INTEGER NOT NULL DEFAULT 0,
    train_ms REAL NOT NULL DEFAULT 0.0,
    trained_at TEXT NOT NULL,
    UNIQUE(nursery_id, engine)
);

CREATE TABLE IF NOT EXISTS measurement_match_proposals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES monitoring_sessions(id) ON DELETE CASCADE,
    measurement_id INTEGER NOT NULL UNIQUE REFERENCES measurements(id) ON DELETE CASCADE,
    reid_engine TEXT NOT NULL DEFAULT 'winner_lite_89mb',
    suggested_slot_id INTEGER REFERENCES coral_slots(id) ON DELETE SET NULL,
    confidence REAL NOT NULL DEFAULT 0.0,
    confidence_tier TEXT NOT NULL DEFAULT 'needs_check',
    is_possible_new INTEGER NOT NULL DEFAULT 0,
    reference_measurement_id INTEGER REFERENCES measurements(id) ON DELETE SET NULL,
    candidates_json TEXT NOT NULL DEFAULT '[]',
    confirmed_slot_id INTEGER REFERENCES coral_slots(id) ON DELETE SET NULL,
    resolution_action TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_structures_nursery ON structures(nursery_id);
CREATE INDEX IF NOT EXISTS idx_slots_nursery_status ON coral_slots(nursery_id, status);
CREATE INDEX IF NOT EXISTS idx_slots_nursery_code ON coral_slots(nursery_id, slot_code);
CREATE INDEX IF NOT EXISTS idx_sessions_nursery_date ON monitoring_sessions(nursery_id, dive_date);
CREATE INDEX IF NOT EXISTS idx_measurements_session ON measurements(session_id);
CREATE INDEX IF NOT EXISTS idx_measurements_nursery ON measurements(nursery_id);
CREATE INDEX IF NOT EXISTS idx_measurements_slot ON measurements(slot_id);
CREATE INDEX IF NOT EXISTS idx_measurements_md5 ON measurements(md5_hash);
CREATE INDEX IF NOT EXISTS idx_measurements_review ON measurements(review_status);
CREATE INDEX IF NOT EXISTS idx_jobs_session ON jobs(session_id);
CREATE INDEX IF NOT EXISTS idx_embeddings_nursery_engine ON coral_embeddings(nursery_id, engine);
CREATE INDEX IF NOT EXISTS idx_embeddings_slot ON coral_embeddings(slot_id);
CREATE INDEX IF NOT EXISTS idx_proposals_session ON measurement_match_proposals(session_id);
"""


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format with trailing Z."""
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_db_path(db_path: Path | str | None = None) -> Path:
    """Resolve explicit db_path or fall back to active Settings.db_path."""
    if db_path is not None:
        return Path(db_path).expanduser().resolve()
    return get_settings().db_path


def connect_db(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Open a configured SQLite connection with WAL mode and foreign keys enabled."""
    path = resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 10000;")
    return conn


def init_db(db_path: Path | str | None = None) -> Path:
    """Initialize SQLite WAL database and create all 9 tables + indexes."""
    path = resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = connect_db(path)
    try:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()
    return path


@contextmanager
def get_db(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a transactional SQLite WAL connection."""
    conn = connect_db(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def make_fragment_uid(
    nursery_id: int,
    structure_name: str,
    slot_code: str,
    replant_cycle: int = 1,
) -> str:
    """Build deterministic fragment UID matching `.docs/api_contract.md` (e.g. `N1-RopeA-B1-C1`)."""
    clean_struct = re.sub(r"[^A-Za-z0-9]+", "", structure_name or "Default") or "Default"
    clean_code = re.sub(r"[^A-Za-z0-9_-]+", "", slot_code.strip().upper()) or "CORAL"
    return f"N{nursery_id}-{clean_struct}-{clean_code}-C{replant_cycle}"


def get_or_create_default_structure(
    conn: sqlite3.Connection,
    nursery_id: int,
    default_name: str = "Rope A",
) -> tuple[int, str]:
    """Return the first structure for a nursery, creating a default one if none exists."""
    row = conn.execute(
        "SELECT id, name FROM structures WHERE nursery_id = ? ORDER BY id ASC LIMIT 1",
        (nursery_id,),
    ).fetchone()
    if row is not None:
        return int(row["id"]), str(row["name"])
    now = utc_now_iso()
    cur = conn.execute(
        "INSERT INTO structures (nursery_id, name, structure_type, notes, created_at) VALUES (?, ?, 'rope', '', ?)",
        (nursery_id, default_name, now),
    )
    return int(cur.lastrowid), default_name


def get_or_create_active_slot(
    conn: sqlite3.Connection,
    nursery_id: int,
    slot_code: str,
    species: str | None = None,
    structure_id: int | None = None,
) -> int:
    """Return active coral_slot ID for (nursery_id, slot_code), creating cycle 1 if absent."""
    code = slot_code.strip().upper()
    row = conn.execute(
        """
        SELECT id FROM coral_slots
        WHERE nursery_id = ? AND UPPER(slot_code) = ? AND status = 'active'
        ORDER BY replant_cycle DESC LIMIT 1
        """,
        (nursery_id, code),
    ).fetchone()
    if row is not None:
        return int(row["id"])

    # Determine next replant_cycle in case previous cycles exist as replanted/dead
    max_row = conn.execute(
        "SELECT MAX(replant_cycle) AS max_c FROM coral_slots WHERE nursery_id = ? AND UPPER(slot_code) = ?",
        (nursery_id, code),
    ).fetchone()
    next_cycle = int(max_row["max_c"] or 0) + 1

    if structure_id is None:
        structure_id, struct_name = get_or_create_default_structure(conn, nursery_id)
    else:
        srow = conn.execute("SELECT name FROM structures WHERE id = ?", (structure_id,)).fetchone()
        struct_name = str(srow["name"]) if srow is not None else "RopeA"

    if not species:
        nrow = conn.execute("SELECT default_species FROM nurseries WHERE id = ?", (nursery_id,)).fetchone()
        species = str(nrow["default_species"]) if nrow is not None and nrow["default_species"] else "Acropora sp."

    now = utc_now_iso()
    uid = make_fragment_uid(nursery_id, struct_name, code, next_cycle)
    cur = conn.execute(
        """
        INSERT INTO coral_slots (
            nursery_id, structure_id, slot_code, replant_cycle, fragment_uid,
            species, status, notes, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, 'active', '', ?, ?)
        """,
        (nursery_id, structure_id, code, next_cycle, uid, species, now, now),
    )
    return int(cur.lastrowid)
