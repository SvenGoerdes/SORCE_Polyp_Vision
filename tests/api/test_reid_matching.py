"""End-to-end tests for Offline Individual Coral Re-ID (baseline enroll -> auto-match ->
Top-3 swap -> new coral -> replant -> confirm -> reload persistence + real Winner-Lite DINOv2)."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from polyp_vision.api import reid_service
from polyp_vision.api.config import Settings
from polyp_vision.api.db import get_db
from polyp_vision.api.main import create_app


def _make_distinct_coral(
    path: Path,
    *,
    kind: str,
    scale: float = 1.0,
    angle_deg: float = 0.0,
) -> Path:
    """Generate distinct synthetic corals (different morphology + color + area) on a blue-tick slate."""
    w, h = 800, 600
    img = np.full((h, w, 3), (226, 229, 224), dtype=np.uint8)

    # Blue slate scale bar at top (80px half-cm -> 160 px/cm)
    for k in range(9):
        x = 60 + k * 80
        if x + 6 >= w:
            break
        tick_h = 56 if (k % 2 == 0) else 34
        cv2.rectangle(img, (x, 22), (x + 5, 22 + tick_h), (200, 95, 20), -1)

    # Draw coral shape on centered patch then rotate cleanly
    canvas = np.full((h, w, 3), (226, 229, 224), dtype=np.uint8)
    cx, cy = w // 2, int(h * 0.56)

    if kind == "b1_staghorn":
        # Elongated 3-prong golden-brown staghorn
        col = (40, 95, 165)  # warm golden-brown BGR
        cv2.ellipse(canvas, (cx, cy), (int(135 * scale), int(34 * scale)), 0, 0, 360, col, -1)
        cv2.ellipse(canvas, (cx - int(40 * scale), cy - int(55 * scale)), (int(28 * scale), int(70 * scale)), -20, 0, 360, col, -1)
        cv2.ellipse(canvas, (cx + int(50 * scale), cy - int(50 * scale)), (int(26 * scale), int(65 * scale)), 22, 0, 360, col, -1)
    elif kind == "c2_compact_purple":
        # Compact round violet-brown mound
        col = (125, 65, 115)  # purple-brown BGR
        cv2.circle(canvas, (cx, cy), int(78 * scale), col, -1)
    elif kind == "d4_star_green":
        # 5-lobe olive-green rosette with interior hole
        col = (55, 120, 82)  # olive-green BGR
        cv2.circle(canvas, (cx, cy), int(95 * scale), col, -1)
        for deg in range(0, 360, 72):
            rad = np.deg2rad(deg)
            px = int(cx + np.cos(rad) * 85 * scale)
            py = int(cy + np.sin(rad) * 85 * scale)
            cv2.circle(canvas, (px, py), int(42 * scale), col, -1)
        cv2.circle(canvas, (cx, cy), int(30 * scale), (226, 229, 224), -1)
    else:
        # Brand new distinct coral (narrow vertical dark-reddish blade)
        col = (35, 45, 155)
        cv2.rectangle(
            canvas,
            (cx - int(32 * scale), cy - int(115 * scale)),
            (cx + int(32 * scale), cy + int(115 * scale)),
            col,
            -1,
        )

    if angle_deg != 0.0:
        M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
        canvas = cv2.warpAffine(
            canvas, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(226, 229, 224)
        )

    # Composite coral region below ruler strip
    img[110:, :] = canvas[110:, :]

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path, format="JPEG", quality=92)
    return path


def _submit_and_wait(client: TestClient, payload: dict) -> int:
    resp = client.post("/api/jobs/batch", json=payload)
    assert resp.status_code == 202, resp.text
    job_id = resp.json()["job_id"]
    session_id = resp.json()["session_id"]
    with client.stream("GET", f"/api/jobs/{job_id}/events") as stream:
        assert stream.status_code == 200
        list(stream.iter_lines())
    st = client.get(f"/api/jobs/{job_id}").json()
    assert st["status"] == "completed", f"Batch job failed: {st}"
    return session_id


@pytest.fixture
def reid_env(tmp_path: Path):
    data_dir = tmp_path / "reid_data"
    photos_dir = tmp_path / "reid_photos"
    photos_dir.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        data_dir=data_dir,
        allowed_roots=[REPO_ROOT, REPO_ROOT / "Data", photos_dir, data_dir],
        api_token=None,
        gemini_api_key=None,
        slm_url="http://127.0.0.1:19999/v1",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        yield client, settings, photos_dir


def test_end_to_end_reid_baseline_automatch_swap_new_replant_confirm_reload(reid_env) -> None:
    """Full offline Re-ID workflow: enroll -> auto-match -> Top-3 swap -> new coral -> replant -> confirm -> reload."""
    client, settings, photos_dir = reid_env

    # 1. Create new nursery
    n_resp = client.post(
        "/api/nurseries",
        json={"name": "Re-ID Rope A", "site": "Lombok", "structure_name": "Rope A"},
    )
    assert n_resp.status_code == 201
    nid = n_resp.json()["id"]
    assert n_resp.json()["reid_ready"] is False
    assert n_resp.json()["enrolled_corals"] == 0

    # 2. Import baseline dive (3 distinct corals: B1, C2, D4) and enroll using fast deterministic engine
    b1_t1 = _make_distinct_coral(photos_dir / "t1" / "B1.JPG", kind="b1_staghorn", scale=1.0)
    c2_t1 = _make_distinct_coral(photos_dir / "t1" / "C2.JPG", kind="c2_compact_purple", scale=1.0)
    d4_t1 = _make_distinct_coral(photos_dir / "t1" / "D4.JPG", kind="d4_star_green", scale=1.0)

    s1 = _submit_and_wait(
        client,
        {
            "nursery_id": nid,
            "is_new_nursery_baseline": True,
            "dive_date": "2025-05-01",
            "seg_model": "opencv",
            "ruler_hint": "blue_slate",
            "reid_engine": "manual",
            "files": [
                {"source_path": str(b1_t1), "coral_code": "B1"},
                {"source_path": str(c2_t1), "coral_code": "C2"},
                {"source_path": str(d4_t1), "coral_code": "D4"},
            ],
        },
    )
    enroll_res = reid_service.enroll_session_and_train(s1, engine="test_fast", settings=settings)
    assert enroll_res["enrolled"] == 3
    assert enroll_res["retrained"] is True
    assert enroll_res["n_classes"] == 3

    # Verify FP16 embeddings + <1 MB adapter file persisted on disk and in DB
    adapter_file = settings.adapters_dir / f"nursery_{nid}.pt"
    assert adapter_file.is_file()
    assert adapter_file.stat().st_size < 1_000_000  # strictly < 1 MB!

    nurseries = client.get("/api/nurseries").json()
    assert nurseries[0]["reid_ready"] is True
    assert nurseries[0]["enrolled_corals"] == 3
    assert nurseries[0]["reid_last_trained_at"] is not None

    slots_before = {s["slot_code"]: s for s in client.get(f"/api/nurseries/{nid}/slots").json()}
    assert set(slots_before.keys()) == {"B1", "C2", "D4"}

    # Historical/baseline session with pre-assigned slots and no match proposals must report
    # summary.confirmed == summary.total (0 unconfirmed phantom badge count!)
    s1_matches = client.get(f"/api/sessions/{s1}/matches").json()
    assert s1_matches["summary"]["total"] == 3
    assert s1_matches["summary"]["confirmed"] == 3
    assert s1_matches["summary"]["needs_check"] == 0
    assert s1_matches["summary"]["possible_new"] == 0
    for p in s1_matches["proposals"]:
        assert p["confirmed_slot_id"] is not None
        assert p["resolution_action"] == "match"

    # 3. Import unlabeled follow-up dive (4 photos: B1/C2/D4 rotated+grown + 1 extra new coral!)
    q_b1 = _make_distinct_coral(photos_dir / "t2" / "IMG_001.JPG", kind="b1_staghorn", scale=1.08, angle_deg=90.0)
    q_c2 = _make_distinct_coral(photos_dir / "t2" / "IMG_002.JPG", kind="c2_compact_purple", scale=1.06, angle_deg=45.0)
    q_d4 = _make_distinct_coral(photos_dir / "t2" / "IMG_003.JPG", kind="d4_star_green", scale=1.07, angle_deg=30.0)
    q_new = _make_distinct_coral(photos_dir / "t2" / "IMG_004.JPG", kind="g1_new_blade", scale=1.0)

    s2 = _submit_and_wait(
        client,
        {
            "nursery_id": nid,
            "is_new_nursery_baseline": False,
            "dive_date": "2025-07-01",
            "seg_model": "opencv",
            "ruler_hint": "blue_slate",
            "reid_engine": "manual",
            "files": [
                {"source_path": str(q_b1), "coral_code": None},
                {"source_path": str(q_c2), "coral_code": None},
                {"source_path": str(q_d4), "coral_code": None},
                {"source_path": str(q_new), "coral_code": None},
            ],
        },
    )

    # 4. Run offline auto-match via HTTP endpoint
    am_resp = client.post(f"/api/sessions/{s2}/auto-match", json={"reid_engine": "test_fast"})
    assert am_resp.status_code == 200, am_resp.text
    matches = am_resp.json()
    assert matches["session_id"] == s2
    assert matches["summary"]["total"] == 4
    assert matches["summary"]["possible_new"] >= 1
    assert len(matches["proposals"]) == 4

    by_file = {p["filename"]: p for p in matches["proposals"]}
    # Verify Top-3 candidates, reference thumbnails, and growth_pct populated
    for fname in ("IMG_001.JPG", "IMG_002.JPG", "IMG_003.JPG"):
        prop = by_file[fname]
        assert len(prop["candidates"]) == 3
        assert prop["new_crop_url"].endswith("/crop.jpg")
        assert prop["new_image_url"].endswith("max_side=640")
    # Hungarian 1:1 with 4 queries and 3 gallery slots leaves 1 unassigned as possible_new
    possible_new_files = [p["filename"] for p in matches["proposals"] if p["is_possible_new"]]
    assert len(possible_new_files) >= 1

    # 5. Confirm with 1:1 swap (IMG_001 -> C2, IMG_002 -> B1), replant (IMG_003 -> replant D4), and new_coral (IMG_004 -> G1)
    confirm_resp = client.post(
        f"/api/sessions/{s2}/matches/confirm",
        json={
            "assignments": [
                {
                    "measurement_id": by_file["IMG_001.JPG"]["measurement_id"],
                    "action": "match",
                    "slot_id": slots_before["C2"]["id"],
                },
                {
                    "measurement_id": by_file["IMG_002.JPG"]["measurement_id"],
                    "action": "match",
                    "slot_id": slots_before["B1"]["id"],
                },
                {
                    "measurement_id": by_file["IMG_003.JPG"]["measurement_id"],
                    "action": "replant",
                    "slot_id": slots_before["D4"]["id"],
                    "species": "Acropora millepora",
                },
                {
                    "measurement_id": by_file["IMG_004.JPG"]["measurement_id"],
                    "action": "new_coral",
                    "new_slot_code": "G1",
                    "species": "Acropora tenuis",
                },
            ],
            "retrain_adapter": True,
        },
    )
    assert confirm_resp.status_code == 200, confirm_resp.text
    cres = confirm_resp.json()
    assert cres["confirmed_count"] == 4
    assert cres["new_slots_created"] == 1
    assert cres["replants_created"] == 1
    assert cres["retrained"] is True
    assert cres["retrain_ms"] >= 0.0

    # 6. Reload persistence checks (matches, measurements, slots, historical replant preservation)
    reloaded = client.get(f"/api/sessions/{s2}/matches").json()
    assert reloaded["summary"]["confirmed"] == 4
    r_by_file = {p["filename"]: p for p in reloaded["proposals"]}
    assert r_by_file["IMG_001.JPG"]["confirmed_slot_id"] == slots_before["C2"]["id"]
    assert r_by_file["IMG_002.JPG"]["confirmed_slot_id"] == slots_before["B1"]["id"]
    assert r_by_file["IMG_003.JPG"]["resolution_action"] == "replant"
    assert r_by_file["IMG_004.JPG"]["resolution_action"] == "new_coral"

    slots_after = client.get(f"/api/nurseries/{nid}/slots").json()
    # B1 (active), C2 (active), D4 cycle 1 (replanted), D4 cycle 2 (active), G1 (active) = 5 total
    assert len(slots_after) == 5
    d4_cycles = {s["replant_cycle"]: s for s in slots_after if s["slot_code"] == "D4"}
    assert d4_cycles[1]["status"] == "replanted"
    assert d4_cycles[2]["status"] == "active"
    assert any(s["slot_code"] == "G1" and s["status"] == "active" for s in slots_after)

    # Historical D4 cycle 1 baseline measurement MUST still be preserved!
    d4_c1_meas = client.get(f"/api/measurements?slot_id={d4_cycles[1]['id']}").json()
    assert len(d4_c1_meas) == 1
    assert d4_c1_meas[0]["dive_date"] == "2025-05-01"

    # Explicit retrain endpoint
    retrain_resp = client.post(
        f"/api/nurseries/{nid}/reid/retrain",
        json={"reid_engine": "test_fast"},
    )
    assert retrain_resp.status_code == 200
    rt = retrain_resp.json()
    assert rt["nursery_id"] == nid
    assert rt["n_classes"] == 4  # 4 active slots: B1, C2, D4#2, G1
    assert rt["n_samples"] >= 6
    assert rt["status"] == "ok"


def test_real_winner_lite_89mb_dinov2_on_sorce_corals(reid_env) -> None:
    """Verify real Single-89MB Winner-Lite (DINOv2-S @ 336px + 12-rot+persp TTA + patch Chamfer + <1 MB head)."""
    may_dir = REPO_ROOT / "Data" / "1. May 2025"
    jul_dir = REPO_ROOT / "Data" / "2. July 2025"
    if not (may_dir / "B1.JPG").is_file() or not (jul_dir / "B1.JPG").is_file():
        pytest.skip("Real SORCE dataset not present in this checkout")

    client, settings, _ = reid_env
    nid = client.post(
        "/api/nurseries",
        json={"name": "Real SORCE Winner-Lite", "site": "Lombok"},
    ).json()["id"]

    # Baseline enroll 3 real SORCE corals from May 2025 using real ISNet + winner_lite_89mb via batch job!
    s1 = _submit_and_wait(
        client,
        {
            "nursery_id": nid,
            "is_new_nursery_baseline": True,
            "dive_date": "2025-05-01",
            "seg_model": "isnet",
            "ruler_hint": "auto",
            "reid_engine": "winner_lite_89mb",
            "files": [
                {"source_path": str(may_dir / "B1.JPG"), "coral_code": "B1"},
                {"source_path": str(may_dir / "C3.JPG"), "coral_code": "C3"},
                {"source_path": str(may_dir / "D4.JPG"), "coral_code": "D4"},
            ],
        },
    )
    assert s1 > 0

    # Verify FP16 embeddings (embed_dim=384, n_views=16 for rot12_persp) & patch tokens saved
    with get_db(settings.db_path) as conn:
        embs = conn.execute(
            "SELECT embed_dim, n_views, LENGTH(embedding_fp16) AS elen, LENGTH(patch_tokens_fp16) AS plen "
            "FROM coral_embeddings WHERE nursery_id = ? AND engine = 'winner_lite_89mb'",
            (nid,),
        ).fetchall()
    assert len(embs) == 3
    for e in embs:
        assert int(e["embed_dim"]) == 384
        assert int(e["n_views"]) == 16  # 12 rotations + 4 perspective warps
        assert int(e["elen"]) == 16 * 384 * 2  # FP16 bytes
        assert e["plen"] is not None and int(e["plen"]) > 0

    # Verify `<1 MB` CosineMetricHead saved to POLYP_DATA_DIR/adapters/nursery_{id}.pt
    # AND uses NOAA 240-coral public hard-negative bank when cached in models/.cache/public_corals/!
    adapter_path = settings.adapters_dir / f"nursery_{nid}.pt"
    assert adapter_path.is_file()
    assert adapter_path.stat().st_size < 1_000_000
    noaa_bank = settings.resolved_models_dir / ".cache" / "public_corals" / "noaa_hardneg_dinov2s_336.npy"
    if noaa_bank.is_file():
        import torch

        ckpt = torch.load(adapter_path, map_location="cpu", weights_only=True)
        assert ckpt.get("used_noaa_hard_negatives") is True

    # Follow-up July 2025 batch auto-matched automatically by jobs.py -> reid_service!
    s2 = _submit_and_wait(
        client,
        {
            "nursery_id": nid,
            "is_new_nursery_baseline": False,
            "dive_date": "2025-07-01",
            "seg_model": "isnet",
            "ruler_hint": "auto",
            "reid_engine": "winner_lite_89mb",
            "files": [
                {"source_path": str(jul_dir / "B1.JPG"), "coral_code": None},
                {"source_path": str(jul_dir / "C3.JPG"), "coral_code": None},
                {"source_path": str(jul_dir / "D4.JPG"), "coral_code": None},
            ],
        },
    )

    m_resp = client.get(f"/api/sessions/{s2}/matches")
    assert m_resp.status_code == 200
    body = m_resp.json()
    assert body["reid_engine"] == "winner_lite_89mb"
    assert body["summary"]["total"] == 3
    assert len(body["proposals"]) == 3
    # Hungarian 1:1 must assign 3 distinct slots across the 3 queries
    assigned_slots = {p["suggested_slot_code"] for p in body["proposals"]}
    assert assigned_slots == {"B1", "C3", "D4"}
    # Known corals with >= 0.50 calibrated confidence must NOT be falsely flagged as possible_new!
    assert body["summary"]["possible_new"] == 0
    service_body = reid_service.get_session_matches(s2, settings=settings)
    assert service_body["open_set_threshold"] == 0.5
    s2_meas_areas = {
        m["id"]: m["area_cm2"]
        for m in client.get(f"/api/measurements?session_id={s2}").json()
    }
    for p in body["proposals"]:
        assert 0.50 <= p["confidence"] <= 0.99
        assert p["is_possible_new"] is False
        assert p["new_area_cm2"] == s2_meas_areas[p["measurement_id"]]
        assert len(p["candidates"]) == 3
        assert p["reference_date"] == "2025-05-01"
        scores = [c["score"] for c in p["candidates"]]
        assert scores == sorted(scores, reverse=True)

    # Also test opt-in zero-extra-MB multi-scale engine (`winner_lite_multiscale_90mb`: 336px + 448px)
    ms_resp = client.post(
        f"/api/sessions/{s2}/auto-match",
        json={"reid_engine": "winner_lite_multiscale_90mb"},
    )
    assert ms_resp.status_code == 200, ms_resp.text
    ms_body = ms_resp.json()
    assert ms_body["reid_engine"] == "winner_lite_multiscale_90mb"
    assert {p["suggested_slot_code"] for p in ms_body["proposals"]} == {"B1", "C3", "D4"}
    ms_adapter = settings.adapters_dir / f"nursery_{nid}_winner_lite_multiscale_90mb.pt"
    assert ms_adapter.is_file()
    assert ms_adapter.stat().st_size < 1_000_000

    # Verify cached query feature reuse when re-running auto-match (zero redundant backbone extraction!)
    extract_calls = {"count": 0}
    orig_get_matcher = reid_service.get_matcher

    def _counting_matcher(engine: str = "winner_lite_89mb", registry=None):
        m = orig_get_matcher(engine, registry=registry)
        orig_extract = m.extract_features

        def _wrapped(crops, masks):
            extract_calls["count"] += 1
            return orig_extract(crops, masks)

        m.extract_features = _wrapped  # type: ignore[method-assign]
        return m

    reid_service.get_matcher = _counting_matcher  # type: ignore[assignment]
    try:
        cached_resp = client.post(
            f"/api/sessions/{s2}/auto-match",
            json={"reid_engine": "winner_lite_multiscale_90mb"},
        )
        assert cached_resp.status_code == 200
        assert extract_calls["count"] == 0, "Cached query embeddings should be reused without re-extracting"
    finally:
        reid_service.get_matcher = orig_get_matcher  # type: ignore[assignment]
