"""Comprehensive tests for SORCE Polyp Vision backend core, scanning, batch queue, SSE, and auth."""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from polyp_vision.api.config import Settings
from polyp_vision.api.db import get_db, utc_now_iso
from polyp_vision.api.main import create_app
from polyp_vision.api.mask_io import encode_preview_jpeg, load_binary_mask, mask_to_polygons
from polyp_vision.dataset import load_image_bgr


def _create_synthetic_coral_photo(
    path: Path,
    *,
    width: int = 800,
    height: int = 600,
    with_hole: bool = True,
    exif_orientation: int | None = None,
    exif_date: str | None = "2026:03:24 14:30:00",
) -> Path:
    """Create a realistic synthetic underwater slate + blue ticks + branching coral JPEG."""
    # Bright white underwater slate background
    img = np.full((height, width, 3), (225, 228, 222), dtype=np.uint8)  # BGR

    # Draw crisp blue 0.5 cm / 1.0 cm ticks along top band (so blue_slate calibrator locks cleanly!)
    spacing_half_cm = 50  # 100 px/cm? Wait: detect_blue_slate_ruler expects 40..340 px half-cm -> 100 px/cm is 50px half-cm -> 100 px/cm; wait valid range is 120..900 px/cm!
    # So use spacing_half_cm = 80 -> 160 px/cm (squarely in [120, 900] px/cm!)
    spacing_half_cm = 80
    for k in range(9):
        x = 60 + k * spacing_half_cm
        if x + 6 >= width:
            break
        tick_h = 56 if (k % 2 == 0) else 34
        # Crisp blue ink in BGR: high B, low R
        cv2.rectangle(img, (x, 22), (x + 5, 22 + tick_h), (200, 95, 20), -1)

    # Draw central warm-brown branching coral with an interior hole
    cx, cy = width // 2, int(height * 0.56)
    cv2.circle(img, (cx, cy), 115, (52, 82, 138), -1)
    cv2.circle(img, (cx - 70, cy - 55), 52, (48, 78, 132), -1)
    cv2.circle(img, (cx + 75, cy - 45), 48, (56, 86, 142), -1)
    if with_hole:
        # Bright slate hole inside coral branches
        cv2.circle(img, (cx, cy), 34, (225, 228, 222), -1)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_im = Image.fromarray(rgb)
    exif = pil_im.getexif()
    if exif_orientation is not None:
        exif[274] = exif_orientation
    if exif_date is not None:
        exif[306] = exif_date
    path.parent.mkdir(parents=True, exist_ok=True)
    pil_im.save(path, format="JPEG", quality=92, exif=exif.tobytes())
    return path


def _insert_nursery(db_path: Path, name: str = "Test Nursery Rope A") -> int:
    with get_db(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO nurseries (name, site, default_species, notes, created_at) VALUES (?, 'Lombok', 'Acropora sp.', '', ?)",
            (name, utc_now_iso()),
        )
        return int(cur.lastrowid)


@pytest.fixture
def isolated_env(tmp_path: Path):
    data_dir = tmp_path / "runtime_data"
    scan_root = tmp_path / "allowed_photos"
    scan_root.mkdir(parents=True, exist_ok=True)

    settings = Settings(
        data_dir=data_dir,
        allowed_roots=[REPO_ROOT, REPO_ROOT / "Data", scan_root, data_dir],
        api_token=None,
        gemini_api_key=None,
        slm_url="http://127.0.0.1:19999/v1",  # guaranteed closed port -> fast offline check
    )
    app = create_app(settings)
    with TestClient(app) as client:
        yield client, settings, scan_root


def test_health_and_models_status_offline(isolated_env) -> None:
    client, settings, _ = isolated_env

    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["offline_ready"] is True
    assert body["gemini_configured"] is False
    assert body["slm_engine"] == f"ollama:{settings.slm_model}"
    assert body["slm_online"] is False
    assert body["data_dir"] == str(settings.resolved_data_dir)
    assert body["version"] == "0.1.0"
    assert isinstance(body["chdb_available"], bool)

    r2 = client.get("/api/models/status")
    assert r2.status_code == 200
    ms = r2.json()
    expected_keys = {"ruler", "isnet", "birefnet", "sam2", "dinov2_reid", "gemini", "chdb", "slm"}
    assert set(ms.keys()) == expected_keys
    assert ms["ruler"]["available"] is True
    assert ms["gemini"]["available"] is False
    for key in expected_keys:
        assert set(ms[key].keys()) == {"available", "size_mb", "device", "note"}


def test_scan_path_traversal_rejected_and_md5_duplicates_flagged(isolated_env, tmp_path: Path) -> None:
    client, settings, scan_root = isolated_env
    nursery_id = _insert_nursery(settings.db_path)

    # 1. Path traversal with '..' MUST be rejected with HTTP 400
    for bad_path in ["../etc", "Data/../../etc", str(scan_root / ".." / "escape")]:
        resp = client.post("/api/imports/scan", json={"folder_path": bad_path, "nursery_id": nursery_id})
        assert resp.status_code == 400, f"Expected 400 for traversal path {bad_path}, got {resp.status_code}"

    # 2. Outside allowed roots MUST be rejected with HTTP 400
    outside_dir = tmp_path / "outside_secret"
    outside_dir.mkdir(parents=True, exist_ok=True)
    resp_out = client.post("/api/imports/scan", json={"folder_path": str(outside_dir), "nursery_id": nursery_id})
    assert resp_out.status_code == 400

    # 3. Valid folder with intra-batch duplicate + DB duplicate
    batch_folder = scan_root / "5. March 2026"
    p1 = _create_synthetic_coral_photo(batch_folder / "B1 2026.JPG", exif_date="2026:03:24 10:00:00")
    p2 = _create_synthetic_coral_photo(batch_folder / "C2 2026.JPG", with_hole=False, exif_date="2026:03:24 10:05:00")
    # Byte-identical duplicate of p1 inside the same folder
    p1_dup = batch_folder / "B1_copy 2026.JPG"
    p1_dup.write_bytes(p1.read_bytes())

    resp_ok = client.post("/api/imports/scan", json={"folder_path": str(batch_folder), "nursery_id": nursery_id})
    assert resp_ok.status_code == 200
    data = resp_ok.json()
    assert data["inferred_date"] == "2026-03-01"
    assert len(data["files"]) == 3

    by_name = {f["filename"]: f for f in data["files"]}
    assert by_name["B1 2026.JPG"]["inferred_coral_code"] == "B1"
    assert by_name["B1 2026.JPG"]["exif_date"] == "2026-03-24"
    assert by_name["B1 2026.JPG"]["is_duplicate"] is False
    assert by_name["B1_copy 2026.JPG"]["is_duplicate"] is True
    assert by_name["B1_copy 2026.JPG"]["md5_hash"] == by_name["B1 2026.JPG"]["md5_hash"]
    assert by_name["B1_copy 2026.JPG"]["duplicate_of"] is not None
    assert by_name["C2 2026.JPG"]["is_duplicate"] is False

    # Seed p2 into DB, then re-scan -> p2 MUST now be flagged as duplicate against DB!
    with get_db(settings.db_path) as conn:
        now = utc_now_iso()
        cur_s = conn.execute(
            "INSERT INTO monitoring_sessions (nursery_id, dive_date, created_at) VALUES (?, '2025-11-01', ?)",
            (nursery_id, now),
        )
        sess_id = int(cur_s.lastrowid)
        conn.execute(
            """
            INSERT INTO measurements (
                session_id, nursery_id, filename, source_path, md5_hash, created_at, updated_at
            ) VALUES (?, ?, 'C2_nov.JPG', ?, ?, ?, ?)
            """,
            (sess_id, nursery_id, str(p2), by_name["C2 2026.JPG"]["md5_hash"], now, now),
        )

    resp_rescan = client.post("/api/imports/scan", json={"folder_path": str(batch_folder), "nursery_id": nursery_id})
    assert resp_rescan.status_code == 200
    by_name2 = {f["filename"]: f for f in resp_rescan.json()["files"]}
    assert by_name2["C2 2026.JPG"]["is_duplicate"] is True
    assert "2025-11-01" in (by_name2["C2 2026.JPG"]["duplicate_of"] or "")


def test_upload_photos_returns_scan_schema_and_detects_duplicates(isolated_env, tmp_path: Path) -> None:
    client, settings, _ = isolated_env
    nursery_id = _insert_nursery(settings.db_path)

    src1 = _create_synthetic_coral_photo(tmp_path / "src_E1.JPG", exif_date="2026:03:20 09:00:00")
    img_bytes = src1.read_bytes()

    resp = client.post(
        "/api/imports/upload",
        data={"nursery_id": str(nursery_id)},
        files=[
            ("files", ("E1 2026.JPG", img_bytes, "image/jpeg")),
            ("files", ("E1_dup 2026.JPG", img_bytes, "image/jpeg")),
        ],
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["inferred_date"] == "2026-03-20"
    assert len(payload["files"]) == 2
    by_name = {f["filename"]: f for f in payload["files"]}
    assert by_name["E1 2026.JPG"]["is_duplicate"] is False
    assert by_name["E1_dup 2026.JPG"]["is_duplicate"] is True
    assert Path(by_name["E1 2026.JPG"]["source_path"]).is_file()


def test_batch_job_opencv_exif_orientation_and_sse_stream(isolated_env) -> None:
    client, settings, scan_root = isolated_env
    nursery_id = _insert_nursery(settings.db_path)

    # Photo 1: synthetic horizontal photo with spurious Olympus TG-7 EXIF Orientation=8 and interior branch hole
    p_exif8 = _create_synthetic_coral_photo(
        scan_root / "D4 2026.JPG",
        width=800,
        height=600,
        with_hole=True,
        exif_orientation=8,
    )
    # Photo 2: second photo
    p2 = _create_synthetic_coral_photo(
        scan_root / "E5 2026.JPG",
        width=800,
        height=600,
        with_hole=False,
        exif_orientation=1,
    )

    resp = client.post(
        "/api/jobs/batch",
        json={
            "nursery_id": nursery_id,
            "is_new_nursery_baseline": True,
            "dive_date": "2026-03-01",
            "source_folder": str(scan_root),
            "seg_model": "opencv",
            "ruler_hint": "blue_slate",
            "reid_engine": "manual",
            "run_gemini": False,
            "skip_duplicates": False,
            "files": [
                {"source_path": str(p_exif8), "coral_code": "D4"},
                {"source_path": str(p2), "coral_code": None},
            ],
        },
    )
    assert resp.status_code == 202
    created = resp.json()
    job_id = created["job_id"]
    session_id = created["session_id"]
    assert created["total"] == 2

    # Consume SSE stream until terminal state
    sse_events: list[dict] = []
    with client.stream("GET", f"/api/jobs/{job_id}/events") as stream:
        assert stream.status_code == 200
        assert "text/event-stream" in stream.headers["content-type"]
        for line in stream.iter_lines():
            if line.startswith("data: "):
                sse_events.append(json.loads(line[len("data: ") :]))

    assert len(sse_events) >= 1
    final_sse = sse_events[-1]
    assert final_sse["status"] == "completed", f"Job failed: {final_sse}"
    assert final_sse["processed"] == 2
    assert final_sse["total"] == 2
    assert final_sse["timings_ms"]["avg_ruler"] > 0
    assert final_sse["timings_ms"]["avg_seg"] > 0

    # Polling endpoint matches completed status
    poll = client.get(f"/api/jobs/{job_id}")
    assert poll.status_code == 200
    assert poll.json()["status"] == "completed"

    # Verify DB rows, EXIF-stripped 1:1 dimensions, masks, polygons (outer + holes!), and crops
    with get_db(settings.db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM measurements WHERE session_id = ? ORDER BY filename ASC",
            (session_id,),
        ).fetchall()
        slots = conn.execute(
            "SELECT * FROM coral_slots WHERE nursery_id = ? ORDER BY slot_code ASC",
            (nursery_id,),
        ).fetchall()

    assert len(rows) == 2
    assert {r["slot_code"] for r in slots} == {"D4", "E5"}

    d4 = rows[0]
    assert d4["filename"] == "D4 2026.JPG"
    # Raw shape MUST stay 800x600 (NOT rotated to 600x800 despite EXIF Orientation=8!)
    assert d4["img_width"] == 800
    assert d4["img_height"] == 600
    assert d4["ruler_type"] == "blue_slate"
    assert d4["px_per_cm"] is not None and 145.0 <= d4["px_per_cm"] <= 175.0
    assert d4["area_px"] > 10_000
    assert d4["area_cm2"] is not None and d4["area_cm2"] > 0.5

    # Verify mask PNG dimensions match image 1:1
    mask = load_binary_mask(d4["mask_path"])
    assert mask.shape == (600, 800)
    assert Path(d4["auto_mask_path"]).is_file()
    assert Path(d4["crop_path"]).is_file()
    crop_im = Image.open(d4["crop_path"])
    assert crop_im.size == (384, 384)

    # Verify outer + interior hole polygons were extracted via RETR_CCOMP
    polys = json.loads(d4["polygons_json"])
    assert len(polys["outer"]) >= 1
    assert len(polys["holes"]) >= 1

    # Verify EXIF-stripped JPEG preview matches native orientation 1:1 and has NO EXIF orientation tag
    jpeg_bytes, pw, ph = encode_preview_jpeg(p_exif8, max_side=1440)
    assert (pw, ph) == (800, 600)
    preview_im = Image.open(io.BytesIO(jpeg_bytes))
    assert preview_im.size == (800, 600)
    assert preview_im.getexif().get(274) is None


def test_real_sorce_exif_orientation8_alignment_if_present() -> None:
    """If real Data/5. March 2026/D4 2026.JPG exists, verify EXIF-stripped preview aligns 1:1."""
    real_d4 = REPO_ROOT / "Data" / "5. March 2026" / "D4 2026.JPG"
    if not real_d4.is_file():
        pytest.skip("Real SORCE dataset not present in this checkout")

    bgr = load_image_bgr(real_d4)
    h, w = bgr.shape[:2]
    assert w > h, "load_image_bgr must ignore spurious Olympus TG-7 Orientation=8"

    jpeg_bytes, pw, ph = encode_preview_jpeg(real_d4, max_side=1440)
    assert pw == 1440
    assert abs((pw / ph) - (w / h)) < 0.002
    im = Image.open(io.BytesIO(jpeg_bytes))
    assert im.size == (pw, ph)
    assert im.getexif().get(274) is None


def test_optional_api_token_auth_middleware(tmp_path: Path) -> None:
    data_dir = tmp_path / "auth_data"
    scan_root = tmp_path / "auth_photos"
    scan_root.mkdir(parents=True, exist_ok=True)
    _create_synthetic_coral_photo(scan_root / "B1.JPG")

    settings = Settings(
        data_dir=data_dir,
        allowed_roots=[scan_root, data_dir],
        api_token="super-secret-sorce-token",
        gemini_api_key=None,
        slm_url="http://127.0.0.1:19999/v1",
    )
    app = create_app(settings)

    with TestClient(app) as client:
        # GET endpoints stay accessible without token
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/models/status").status_code == 200

        # Mutating POST without token -> 401
        r_no_tok = client.post("/api/imports/scan", json={"folder_path": str(scan_root)})
        assert r_no_tok.status_code == 401

        # Mutating POST with wrong token -> 401
        r_bad_tok = client.post(
            "/api/imports/scan",
            json={"folder_path": str(scan_root)},
            headers={"X-Polyp-Token": "wrong-token"},
        )
        assert r_bad_tok.status_code == 401

        # Mutating POST with valid token -> 200
        r_ok = client.post(
            "/api/imports/scan",
            json={"folder_path": str(scan_root)},
            headers={"X-Polyp-Token": "super-secret-sorce-token"},
        )
        assert r_ok.status_code == 200
        assert len(r_ok.json()["files"]) == 1


def test_mask_to_polygons_outer_and_hole_geometry() -> None:
    mask = np.zeros((200, 200), dtype=bool)
    mask[30:170, 30:170] = True
    mask[75:125, 75:125] = False  # interior branch gap hole
    polys = mask_to_polygons(mask)
    assert len(polys["outer"]) == 1
    assert len(polys["holes"]) == 1


def test_db_schema_all_9_tables_wal_and_u2net_home(isolated_env) -> None:
    import os

    _, settings, _ = isolated_env
    expected_tables = {
        "nurseries",
        "structures",
        "coral_slots",
        "monitoring_sessions",
        "measurements",
        "jobs",
        "coral_embeddings",
        "reid_adapters",
        "measurement_match_proposals",
    }
    with get_db(settings.db_path) as conn:
        tables = {
            r["name"]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        journal = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        fk = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
    assert expected_tables.issubset(tables)
    assert str(journal).lower() == "wal"
    assert int(fk) == 1
    assert Path(os.environ["U2NET_HOME"]).resolve() == (settings.resolved_models_dir / "rembg").resolve()


def test_scan_relative_data_symlink_and_reid_hooks(isolated_env, monkeypatch) -> None:
    client, settings, scan_root = isolated_env
    nursery_id = _insert_nursery(settings.db_path)

    # Verify relative "Data/5. March 2026" works even when Data is an Orca symlink
    real_mar = REPO_ROOT / "Data" / "5. March 2026"
    if real_mar.is_dir():
        r_scan = client.post(
            "/api/imports/scan",
            json={"folder_path": "Data/5. March 2026", "nursery_id": nursery_id},
        )
        assert r_scan.status_code == 200
        body = r_scan.json()
        assert body["inferred_date"] == "2026-03-01"
        assert len(body["files"]) == 13

    # Verify pluggable reid_service hooks for both baseline enroll & non-baseline auto-match
    calls: list[tuple[str, int, str | None]] = []

    class _FakeReidService:
        @staticmethod
        def enroll_session_and_train(session_id: int) -> None:
            calls.append(("enroll", session_id, None))

        @staticmethod
        def auto_match_session(session_id: int, engine: str = "winner_lite_89mb") -> None:
            calls.append(("match", session_id, engine))

    import polyp_vision.api.jobs as jobs_mod

    monkeypatch.setattr(jobs_mod, "_try_import_reid_service", lambda: _FakeReidService())

    p1 = _create_synthetic_coral_photo(scan_root / "B1.JPG")
    # 1. Baseline batch -> calls enroll_session_and_train
    r1 = client.post(
        "/api/jobs/batch",
        json={
            "nursery_id": nursery_id,
            "is_new_nursery_baseline": True,
            "dive_date": "2025-05-01",
            "seg_model": "opencv",
            "ruler_hint": "blue_slate",
            "reid_engine": "winner_lite_89mb",
            "files": [{"source_path": str(p1), "coral_code": "B1"}],
        },
    )
    assert r1.status_code == 202
    j1 = r1.json()["job_id"]
    s1 = r1.json()["session_id"]
    with client.stream("GET", f"/api/jobs/{j1}/events") as s:
        list(s.iter_lines())
    assert client.get(f"/api/jobs/{j1}").json()["status"] == "completed"

    # 2. Follow-up batch -> calls auto_match_session
    p2 = _create_synthetic_coral_photo(scan_root / "IMG_001.JPG", with_hole=False)
    r2 = client.post(
        "/api/jobs/batch",
        json={
            "nursery_id": nursery_id,
            "is_new_nursery_baseline": False,
            "dive_date": "2025-07-01",
            "seg_model": "opencv",
            "ruler_hint": "blue_slate",
            "reid_engine": "winner_lite_89mb",
            "files": [{"source_path": str(p2), "coral_code": None}],
        },
    )
    assert r2.status_code == 202
    j2 = r2.json()["job_id"]
    s2 = r2.json()["session_id"]
    with client.stream("GET", f"/api/jobs/{j2}/events") as s:
        list(s.iter_lines())
    assert client.get(f"/api/jobs/{j2}").json()["status"] == "completed"

    assert calls == [("enroll", s1, None), ("match", s2, "winner_lite_89mb")]


def test_import_thumbnail_valid_exif_stripped_and_traversal_rejected(isolated_env, tmp_path: Path) -> None:
    client, settings, scan_root = isolated_env
    nursery_id = _insert_nursery(settings.db_path)

    photo_dir = scan_root / "thumb_batch"
    p_exif8 = _create_synthetic_coral_photo(
        photo_dir / "B1 2026.JPG",
        width=800,
        height=600,
        exif_orientation=8,
    )

    # 1. Scan populates thumbnail_url and fetching it returns 200 EXIF-stripped JPEG
    scan_resp = client.post(
        "/api/imports/scan",
        json={"folder_path": str(photo_dir), "nursery_id": nursery_id},
    )
    assert scan_resp.status_code == 200
    scanned_file = scan_resp.json()["files"][0]
    thumb_url = scanned_file["thumbnail_url"]
    assert thumb_url is not None
    assert thumb_url.startswith("/api/imports/thumbnail?path=")
    assert thumb_url.endswith("&max_side=120")

    r_thumb = client.get(thumb_url)
    assert r_thumb.status_code == 200
    assert r_thumb.headers["content-type"] == "image/jpeg"
    assert r_thumb.headers["cache-control"] == "public, max-age=3600"
    im = Image.open(io.BytesIO(r_thumb.content))
    assert im.size == (120, 90)
    assert im.getexif().get(274) is None

    # 2. Upload also populates thumbnail_url and returns 200 JPEG
    up_resp = client.post(
        "/api/imports/upload",
        data={"nursery_id": str(nursery_id)},
        files=[("files", ("B2 2026.JPG", p_exif8.read_bytes(), "image/jpeg"))],
    )
    assert up_resp.status_code == 200
    up_thumb_url = up_resp.json()["files"][0]["thumbnail_url"]
    assert up_thumb_url is not None
    r_up_thumb = client.get(up_thumb_url)
    assert r_up_thumb.status_code == 200
    assert r_up_thumb.headers["content-type"] == "image/jpeg"

    # 3. Path traversal & outside-root & non-image files MUST be rejected with HTTP 400
    for bad_path in ["../etc/passwd", "Data/../../etc/passwd", str(scan_root / ".." / "escape.jpg")]:
        r_bad = client.get("/api/imports/thumbnail", params={"path": bad_path, "max_side": 120})
        assert r_bad.status_code == 400

    outside_img = _create_synthetic_coral_photo(tmp_path / "outside_secret" / "secret.jpg")
    r_out = client.get("/api/imports/thumbnail", params={"path": str(outside_img), "max_side": 120})
    assert r_out.status_code == 400

    non_img = photo_dir / "notes.txt"
    non_img.write_text("not an image")
    r_txt = client.get("/api/imports/thumbnail", params={"path": str(non_img), "max_side": 120})
    assert r_txt.status_code == 400


def test_ui_crop_endpoint_defaults_to_deep_ocean_navy_and_preserves_gray_reid_crop(isolated_env) -> None:
    client, settings, scan_root = isolated_env
    nursery_id = _insert_nursery(settings.db_path)
    p = _create_synthetic_coral_photo(scan_root / "B1_navy.JPG", width=800, height=600, with_hole=False)

    resp = client.post(
        "/api/jobs/batch",
        json={
            "nursery_id": nursery_id,
            "is_new_nursery_baseline": True,
            "dive_date": "2026-03-01",
            "seg_model": "opencv",
            "ruler_hint": "blue_slate",
            "reid_engine": "manual",
            "files": [{"source_path": str(p), "coral_code": "B1"}],
        },
    )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]
    session_id = resp.json()["session_id"]
    with client.stream("GET", f"/api/jobs/{job_id}/events") as st:
        list(st.iter_lines())

    with get_db(settings.db_path) as conn:
        mrow = conn.execute("SELECT id, crop_path FROM measurements WHERE session_id = ?", (session_id,)).fetchone()
    mid = int(mrow["id"])

    # 1. Internal Re-ID crop on disk stays neutral gray (128, 128, 128)
    disk_crop = np.array(Image.open(mrow["crop_path"]).convert("RGB"))
    assert abs(int(disk_crop[2, 2, 0]) - 128) <= 4
    assert abs(int(disk_crop[2, 2, 1]) - 128) <= 4
    assert abs(int(disk_crop[2, 2, 2]) - 128) <= 4

    # 2. UI endpoint defaults to Deep Ocean Navy #050C16 (RGB 5, 12, 22)
    r_navy = client.get(f"/api/measurements/{mid}/crop.jpg")
    assert r_navy.status_code == 200
    assert r_navy.headers["content-type"] == "image/jpeg"
    navy_arr = np.array(Image.open(io.BytesIO(r_navy.content)).convert("RGB"))
    assert navy_arr.shape == (384, 384, 3)
    # Corner background pixels match #050C16 within JPEG quantization tolerance
    assert abs(int(navy_arr[2, 2, 0]) - 5) <= 4
    assert abs(int(navy_arr[2, 2, 1]) - 12) <= 4
    assert abs(int(navy_arr[2, 2, 2]) - 22) <= 4
    # Center coral pixels remain warm brown (R > B)
    center = navy_arr[192, 192]
    assert int(center[0]) > int(center[2]) + 30

    # 3. Explicit ?bg=gray returns neutral-gray Re-ID crop
    r_gray = client.get(f"/api/measurements/{mid}/crop.jpg?bg=gray")
    assert r_gray.status_code == 200
    gray_arr = np.array(Image.open(io.BytesIO(r_gray.content)).convert("RGB"))
    assert abs(int(gray_arr[2, 2, 0]) - 128) <= 4
    assert abs(int(gray_arr[2, 2, 1]) - 128) <= 4
    assert abs(int(gray_arr[2, 2, 2]) - 128) <= 4

    # 4. Transparent RGBA PNG cutout via /crop.png and /crop.jpg?bg=transparent
    for url in (f"/api/measurements/{mid}/crop.png", f"/api/measurements/{mid}/crop.jpg?bg=transparent"):
        r_png = client.get(url)
        assert r_png.status_code == 200
        assert r_png.headers["content-type"] == "image/png"
        im_rgba = Image.open(io.BytesIO(r_png.content))
        assert im_rgba.mode == "RGBA"
        rgba_arr = np.array(im_rgba)
        assert rgba_arr.shape == (384, 384, 4)
        assert int(rgba_arr[2, 2, 3]) == 0  # corners strictly transparent
        assert int(rgba_arr[192, 192, 3]) == 255  # coral center opaque
        assert int(rgba_arr[192, 192, 0]) > int(rgba_arr[192, 192, 2]) + 30




