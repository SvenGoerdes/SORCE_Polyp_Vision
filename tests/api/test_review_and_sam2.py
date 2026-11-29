"""Tests for Interactive Review API: SAM 2.1 click refinement, 2-pt ruler, multi-label review,
replant preservation, offline SLM triage, and opt-in Gemini 4 Carbon assist."""

from __future__ import annotations

import io
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from polyp_vision.api.config import Settings
from polyp_vision.api.db import get_db
from polyp_vision.api.main import create_app
from polyp_vision.api.mask_io import load_binary_mask
from polyp_vision.cloud_and_sam3 import GeminiAnalysisResult
from polyp_vision.segmenters import SegmentationResult


def _create_coral_photo(
    path: Path,
    *,
    width: int = 800,
    height: int = 600,
    radius: int = 110,
    with_hole: bool = True,
    with_second_piece: bool = False,
    exif_orientation: int | None = None,
) -> Path:
    """Create a realistic underwater slate + blue ticks + warm-brown coral JPEG."""
    img = np.full((height, width, 3), (226, 229, 224), dtype=np.uint8)  # BGR white slate

    # Crisp blue 0.5cm / 1.0cm ticks along top strip (80px half-cm -> 160 px/cm)
    spacing_half_cm = 80
    for k in range(9):
        x = 60 + k * spacing_half_cm
        if x + 6 >= width:
            break
        tick_h = 56 if (k % 2 == 0) else 34
        cv2.rectangle(img, (x, 22), (x + 5, 22 + tick_h), (200, 95, 20), -1)

    # Central branching coral
    cx, cy = width // 2, int(height * 0.56)
    cv2.circle(img, (cx, cy), radius, (52, 82, 138), -1)
    cv2.circle(img, (cx - int(radius * 0.62), cy - int(radius * 0.48)), int(radius * 0.44), (48, 78, 132), -1)
    cv2.circle(img, (cx + int(radius * 0.64), cy - int(radius * 0.40)), int(radius * 0.42), (56, 86, 142), -1)
    if with_hole:
        cv2.circle(img, (cx, cy), max(18, int(radius * 0.30)), (226, 229, 224), -1)

    if with_second_piece:
        # Separate detached coral branch fragment on the left
        cv2.circle(img, (150, 420), 48, (50, 80, 136), -1)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_im = Image.fromarray(rgb)
    exif = pil_im.getexif()
    if exif_orientation is not None:
        exif[274] = exif_orientation
    path.parent.mkdir(parents=True, exist_ok=True)
    pil_im.save(path, format="JPEG", quality=92, exif=exif.tobytes())
    return path


def _run_batch_and_wait(
    client: TestClient,
    nursery_id: int,
    files: list[dict],
    dive_date: str,
    *,
    is_baseline: bool = True,
    seg_model: str = "opencv",
    ruler_hint: str = "blue_slate",
) -> int:
    resp = client.post(
        "/api/jobs/batch",
        json={
            "nursery_id": nursery_id,
            "is_new_nursery_baseline": is_baseline,
            "dive_date": dive_date,
            "seg_model": seg_model,
            "ruler_hint": ruler_hint,
            "reid_engine": "manual",
            "run_gemini": False,
            "skip_duplicates": False,
            "files": files,
        },
    )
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
def review_env(tmp_path: Path):
    data_dir = tmp_path / "review_data"
    photos_dir = tmp_path / "photos"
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
        yield client, settings, photos_dir, app


def test_sam2_real_click_refinement_and_reset_to_auto(review_env) -> None:
    """Verify real local sam2.1_t.pt click refinement, ruler_mask exclusion, and reset_to_auto."""
    client, settings, photos_dir, _ = review_env
    sam2_weights = settings.resolved_models_dir / "sam2.1_t.pt"
    if not sam2_weights.is_file():
        pytest.skip("sam2.1_t.pt weights not available locally")

    # Create nursery & ingest photo with detached second coral branch + EXIF orientation=8
    nursery = client.post(
        "/api/nurseries",
        json={"name": "SAM2 Test Nursery", "site": "Lombok", "structure_name": "Rope A"},
    )
    assert nursery.status_code == 201
    nid = nursery.json()["id"]

    p1 = _create_coral_photo(
        photos_dir / "B1.JPG",
        width=800,
        height=600,
        with_hole=True,
        with_second_piece=True,
        exif_orientation=8,
    )
    sess_id = _run_batch_and_wait(
        client, nid, [{"source_path": str(p1), "coral_code": "B1"}], "2025-05-01"
    )
    items = client.get(f"/api/measurements?session_id={sess_id}").json()
    assert len(items) == 1
    mid = items[0]["id"]

    orig_detail = client.get(f"/api/measurements/{mid}").json()
    orig_area_px = orig_detail["area_px"]
    assert orig_detail["is_mask_edited"] is False
    assert orig_detail["img_width"] == 800
    assert orig_detail["img_height"] == 600

    # Verify EXIF-stripped image, mask.png, crop.jpg endpoints
    img_resp = client.get(f"/api/measurements/{mid}/image?max_side=1440")
    assert img_resp.status_code == 200
    im = Image.open(io.BytesIO(img_resp.content))
    assert im.size == (800, 600)
    assert im.getexif().get(274) is None

    assert client.get(f"/api/measurements/{mid}/mask.png").status_code == 200
    assert client.get(f"/api/measurements/{mid}/crop.jpg").status_code == 200

    # Refine with REAL local SAM 2.1 Tiny: positive click on coral body + positive click on detached piece + negative on center hole
    refine_resp = client.post(
        f"/api/measurements/{mid}/refine-mask",
        json={
            "points": [
                {"x": 400.0, "y": 405.0, "label": 1},  # lower main coral lobe
                {"x": 150.0, "y": 420.0, "label": 1},  # detached piece
                {"x": 400.0, "y": 336.0, "label": 0},  # interior white hole
            ],
            "reset_to_auto": False,
        },
    )
    assert refine_resp.status_code == 200, refine_resp.text
    refined = refine_resp.json()
    assert refined["is_mask_edited"] is True
    assert refined["area_px"] > 5000
    assert refined["area_cm2"] is not None and refined["area_cm2"] > 0.1
    assert len(refined["polygons"]["outer"]) >= 1

    # Verify ruler_mask is strictly excluded from refined mask
    with get_db(settings.db_path) as conn:
        mrow = conn.execute("SELECT mask_path, ruler_mask_path FROM measurements WHERE id = ?", (mid,)).fetchone()
    ref_mask = load_binary_mask(mrow["mask_path"])
    assert ref_mask.shape == (600, 800)
    if mrow["ruler_mask_path"] and Path(mrow["ruler_mask_path"]).is_file():
        rmask = load_binary_mask(mrow["ruler_mask_path"])
        assert int((ref_mask & rmask).sum()) == 0, "Refined mask must exclude persisted ruler_mask"

    # Reset back to original automatic mask
    reset_resp = client.post(
        f"/api/measurements/{mid}/refine-mask",
        json={"points": [], "reset_to_auto": True},
    )
    assert reset_resp.status_code == 200
    restored = reset_resp.json()
    assert restored["is_mask_edited"] is False
    assert restored["area_px"] == orig_area_px


def test_calibrate_ruler_two_point_and_auto(review_env) -> None:
    """Verify 2-pt manual ruler recalibration recomputes area_cm2 accurately without re-segmenting."""
    client, _, photos_dir, _ = review_env
    nid = client.post("/api/nurseries", json={"name": "Ruler Nursery"}).json()["id"]
    p1 = _create_coral_photo(photos_dir / "C2.JPG")
    sess_id = _run_batch_and_wait(
        client, nid, [{"source_path": str(p1), "coral_code": "C2"}], "2025-05-01"
    )
    mid = client.get(f"/api/measurements?session_id={sess_id}").json()[0]["id"]
    before = client.get(f"/api/measurements/{mid}").json()
    area_px = before["area_px"]

    # Manual 2-point: 1000 px span across 5.0 cm -> exactly 200.0 px/cm
    cal_resp = client.post(
        f"/api/measurements/{mid}/calibrate-ruler",
        json={
            "mode": "manual_two_point",
            "p1": [100.0, 50.0],
            "p2": [1100.0, 50.0],
            "known_cm": 5.0,
        },
    )
    assert cal_resp.status_code == 200
    after = cal_resp.json()
    assert after["ruler_type"] == "manual_two_point"
    assert after["is_ruler_manual"] is True
    assert after["ruler_confidence"] == 1.0
    assert math.isclose(after["px_per_cm"], 200.0, rel_tol=1e-4)
    assert after["area_px"] == area_px  # segmentation NOT re-run
    assert math.isclose(after["area_cm2"], round(area_px / (200.0**2), 4), rel_tol=1e-4)

    # Auto recalibration with hint
    auto_resp = client.post(
        f"/api/measurements/{mid}/calibrate-ruler",
        json={"mode": "auto", "ruler_hint": "blue_slate"},
    )
    assert auto_resp.status_code == 200
    after_auto = auto_resp.json()
    assert after_auto["ruler_type"] == "blue_slate"
    assert after_auto["is_ruler_manual"] is False
    assert 145.0 <= after_auto["px_per_cm"] <= 175.0


def test_multilabel_review_previous_dive_and_replant_preservation(review_env) -> None:
    """Verify Kara's 9-tag multi-label review, previous-dive split comparison, and replant cycle history."""
    client, _, photos_dir, _ = review_env
    nid = client.post(
        "/api/nurseries",
        json={"name": "Sunken Dawa Rope A", "site": "Lombok", "structure_name": "Rope A"},
    ).json()["id"]

    p_may = _create_coral_photo(photos_dir / "D4_may.JPG", radius=90)
    p_jul = _create_coral_photo(photos_dir / "D4_jul.JPG", radius=115)

    s1 = _run_batch_and_wait(
        client, nid, [{"source_path": str(p_may), "coral_code": "D4"}], "2025-05-01"
    )
    s2 = _run_batch_and_wait(
        client, nid, [{"source_path": str(p_jul), "coral_code": "D4"}], "2025-07-01"
    )

    m1 = client.get(f"/api/measurements?session_id={s1}").json()[0]
    m2 = client.get(f"/api/measurements?session_id={s2}").json()[0]
    slot_id = m1["slot_id"]
    assert slot_id == m2["slot_id"]

    # Baseline has no previous measurement; follow-up links directly to May dive with positive growth_pct
    assert client.get(f"/api/measurements/{m1['id']}/previous").json() is None
    prev_m2 = client.get(f"/api/measurements/{m2['id']}/previous").json()
    assert prev_m2 is not None
    assert prev_m2["id"] == m1["id"]
    assert prev_m2["dive_date"] == "2025-05-01"
    assert prev_m2["growth_pct"] > 0

    detail_m2 = client.get(f"/api/measurements/{m2['id']}").json()
    assert detail_m2["previous_measurement"]["id"] == m1["id"]

    # Patch multi-label health review on m2
    rev = client.patch(
        f"/api/measurements/{m2['id']}/review",
        json={
            "review_status": "flagged",
            "conditions": ["partially_bleached", "damaged", "partial_mortality"],
            "notes": "Pale upper branch tips after storm swell",
        },
    )
    assert rev.status_code == 200
    body = rev.json()
    assert body["review_status"] == "flagged"
    assert body["conditions"] == ["partially_bleached", "damaged", "partial_mortality"]
    assert "storm swell" in body["notes"]

    # Filter by review_status & condition
    filtered = client.get(
        f"/api/measurements?nursery_id={nid}&review_status=flagged&condition=partially_bleached"
    ).json()
    assert len(filtered) == 1
    assert filtered[0]["id"] == m2["id"]

    # PATCH slot metadata
    patched_slot = client.patch(
        f"/api/slots/{slot_id}",
        json={"species": "Acropora tenuis"},
    )
    assert patched_slot.status_code == 200
    assert patched_slot.json()["species"] == "Acropora tenuis"

    # Replant slot -> increments replant_cycle to 2, marks cycle 1 replanted, preserves ALL historical measurements!
    replant_resp = client.post(
        f"/api/slots/{slot_id}/replant",
        json={
            "species": "Acropora millepora",
            "notes": "Outplanted cycle 1; replanted fresh fragment",
            "replant_date": "2026-03-01",
        },
    )
    assert replant_resp.status_code == 200
    new_slot = replant_resp.json()
    assert new_slot["slot_code"] == "D4"
    assert new_slot["replant_cycle"] == 2
    assert new_slot["status"] == "active"
    assert new_slot["species"] == "Acropora millepora"
    assert new_slot["id"] != slot_id

    slots = client.get(f"/api/nurseries/{nid}/slots").json()
    assert len(slots) == 2
    by_cycle = {s["replant_cycle"]: s for s in slots}
    assert by_cycle[1]["status"] == "replanted"
    assert by_cycle[2]["status"] == "active"

    # Historical measurements on old cycle 1 remain intact!
    hist = client.get(f"/api/measurements?slot_id={slot_id}").json()
    assert len(hist) == 2


def test_offline_triage_and_gemini_503_plus_mocked_retry_200(review_env) -> None:
    """Verify offline SLM triage contract, Gemini offline 503, and mocked Gemini 504->200 retry."""
    client, _, photos_dir, app = review_env
    nid = client.post("/api/nurseries", json={"name": "Triage & Gemini Nursery"}).json()["id"]

    # Seed two dates for B1 + B2 so session-wide calibration dip vs isolated drop is testable
    p_b1_1 = _create_coral_photo(photos_dir / "B1_1.JPG", radius=115)
    p_b2_1 = _create_coral_photo(photos_dir / "B2_1.JPG", radius=115)
    p_b1_2 = _create_coral_photo(photos_dir / "B1_2.JPG", radius=75)  # ~-55% area drop
    p_b2_2 = _create_coral_photo(photos_dir / "B2_2.JPG", radius=120)  # healthy growth

    _run_batch_and_wait(
        client,
        nid,
        [
            {"source_path": str(p_b1_1), "coral_code": "B1"},
            {"source_path": str(p_b2_1), "coral_code": "B2"},
        ],
        "2025-05-01",
    )
    s2 = _run_batch_and_wait(
        client,
        nid,
        [
            {"source_path": str(p_b1_2), "coral_code": "B1"},
            {"source_path": str(p_b2_2), "coral_code": "B2"},
        ],
        "2025-07-01",
    )
    s2_items = {m["slot_code"]: m for m in client.get(f"/api/measurements?session_id={s2}").json()}
    mid_b1 = s2_items["B1"]["id"]

    # 1. Offline triage WITHOUT field_note -> exact contract & persisted on detail
    tr = client.post(f"/api/measurements/{mid_b1}/triage")
    assert tr.status_code == 200
    tdata = tr.json()
    assert set(tdata.keys()) == {"engine", "decision", "priority", "conditions", "reason", "latency_ms"}
    assert tdata["decision"] in {
        "accept",
        "flag_recheck",
        "urgent_dive_inspect",
        "replant_candidate",
        "recalibrate_ruler",
    }
    det = client.get(f"/api/measurements/{mid_b1}").json()
    assert det["triage_result"]["decision"] == tdata["decision"]

    # 2. Gemini assist when GEMINI_API_KEY is absent -> clean 503 offline error
    g_off = client.post(f"/api/measurements/{mid_b1}/gemini-assist")
    assert g_off.status_code == 503
    assert "GEMINI_API_KEY" in g_off.json()["detail"]

    # 3. Mocked Gemini with transient 504 on attempt 1 -> retries and returns 200!
    calls = {"count": 0}

    class _FakeGemini:
        def analyze(self, bgr: np.ndarray) -> GeminiAnalysisResult:
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("504 DEADLINE_EXCEEDED transient gateway timeout")
            return GeminiAnalysisResult(
                model_name="gemini-4-carbon",
                payload_bytes=88_900,
                latency_ms=1450.0,
                coral_bbox=(100, 100, 500, 500),
                coral_mask=None,
                ruler_type="blue_slate",
                ruler_px_per_cm=160.2,
                conditions=["partially_bleached", "damaged"],
                needs_manual_review=False,
                confidence=0.94,
                notes="Mild upper tip paleness; blue scale bar clearly legible.",
            )

    app.state.model_registry.get_gemini = lambda: _FakeGemini()
    g_ok = client.post(f"/api/measurements/{mid_b1}/gemini-assist")
    assert g_ok.status_code == 200
    assert calls["count"] == 2
    gdata = g_ok.json()
    assert gdata["model_name"] == "gemini-4-carbon"
    assert 80.0 <= gdata["payload_kb"] <= 95.0
    assert gdata["conditions"] == ["partially_bleached", "damaged"]
    assert gdata["confidence"] == 0.94

    # Persisted on GET /api/measurements/{id}
    det2 = client.get(f"/api/measurements/{mid_b1}").json()
    assert det2["gemini_result"]["model_name"] == "gemini-4-carbon"


def test_gemini_rescan_offline_503_and_mocked_200_updates_mask_ruler_area(review_env) -> None:
    """Verify /gemini-rescan returns 503 offline, retries transient 504, re-segments via SAM 2.1
    box prompt (with ISNet fallback), invalidates cached RGBA crops, and persists updated mask/ruler/area."""
    client, settings, photos_dir, app = review_env
    nid = client.post(
        "/api/nurseries",
        json={"name": "Gemini Rescan Nursery", "site": "Lombok", "structure_name": "Rope A"},
    ).json()["id"]

    photo = _create_coral_photo(photos_dir / "E2.JPG", width=800, height=600, radius=105, with_hole=True)
    sess_id = _run_batch_and_wait(
        client, nid, [{"source_path": str(photo), "coral_code": "E2"}], "2025-09-01"
    )
    mid = client.get(f"/api/measurements?session_id={sess_id}").json()[0]["id"]
    orig = client.get(f"/api/measurements/{mid}").json()
    assert orig["seg_model"] == "opencv"

    # Seed cached RGBA crop so we can assert cache invalidation on rescan
    crop_resp = client.get(f"/api/measurements/{mid}/crop.png")
    assert crop_resp.status_code == 200
    rgba_cache = settings.crops_dir / f"{mid}_crop_rgba.png"
    assert rgba_cache.is_file()

    # 1. Non-existent measurement -> 404
    assert client.post("/api/measurements/999999/gemini-rescan").status_code == 404

    # 2. Offline without GEMINI_API_KEY -> clean 503
    off_resp = client.post(f"/api/measurements/{mid}/gemini-rescan")
    assert off_resp.status_code == 503
    assert "GEMINI_API_KEY" in off_resp.json()["detail"]

    # 3. Mocked Gemini (transient 504 -> 200 retry) + mocked SAM 2.1 box-prompted segmenter
    gemini_calls = {"count": 0}
    sam2_calls: list[dict] = []

    expected_bbox = (230, 175, 570, 485)
    fake_mask = np.zeros((600, 800), dtype=bool)
    cv2.circle(fake_mask_u8 := np.zeros((600, 800), dtype=np.uint8), (400, 330), 120, 1, -1)
    cv2.circle(fake_mask_u8, (400, 330), 30, 0, -1)  # interior branch hole
    fake_mask = fake_mask_u8 > 0
    expected_area_px = int(fake_mask.sum())
    expected_px_per_cm = 200.0
    expected_area_cm2 = round(expected_area_px / (expected_px_per_cm**2), 4)

    class _FakeGemini:
        def analyze(self, bgr: np.ndarray) -> GeminiAnalysisResult:
            gemini_calls["count"] += 1
            if gemini_calls["count"] == 1:
                raise RuntimeError("504 DEADLINE_EXCEEDED transient timeout")
            return GeminiAnalysisResult(
                model_name="gemini-4-carbon",
                payload_bytes=89_088,
                latency_ms=1380.5,
                coral_bbox=expected_bbox,
                coral_mask=None,
                ruler_type="grid_slate",
                ruler_px_per_cm=expected_px_per_cm,
                conditions=["partially_bleached", "partial_mortality", "ignored_invalid_tag"],
                needs_manual_review=False,
                confidence=0.93,
                notes="Crisp grid slate scale; pale tips on upper right branch.",
            )

    class _FakeSAM2:
        def segment(
            self,
            bgr: np.ndarray,
            exclude_mask: np.ndarray | None = None,
            prompt_bbox: tuple[int, int, int, int] | None = None,
            prompt_mask: np.ndarray | None = None,
        ) -> SegmentationResult:
            sam2_calls.append({"shape": bgr.shape, "prompt_bbox": prompt_bbox, "has_exclude": exclude_mask is not None})
            return SegmentationResult(
                model_name="sam21_tiny_mock",
                mask=fake_mask,
                bbox=prompt_bbox,
                area_px=expected_area_px,
                inference_ms=42.0,
                device="cpu",
            )

    app.state.model_registry.get_gemini = lambda: _FakeGemini()
    app.state.model_registry.get_sam2 = lambda: _FakeSAM2()

    rescan_resp = client.post(f"/api/measurements/{mid}/gemini-rescan")
    assert rescan_resp.status_code == 200, rescan_resp.text
    assert gemini_calls["count"] == 2
    assert len(sam2_calls) == 1
    assert sam2_calls[0]["prompt_bbox"] == expected_bbox

    body = rescan_resp.json()
    assert body["seg_model"] == "gemini_sam2"
    assert body["is_mask_edited"] is True
    assert body["is_ruler_manual"] is False
    assert body["ruler_type"] == "grid_slate"
    assert math.isclose(body["px_per_cm"], expected_px_per_cm, rel_tol=1e-4)
    assert math.isclose(body["ruler_confidence"], 0.93, rel_tol=1e-4)
    assert body["area_px"] == expected_area_px
    assert math.isclose(body["area_cm2"], expected_area_cm2, rel_tol=1e-4)
    assert len(body["polygons"]["outer"]) == 1
    assert len(body["polygons"]["holes"]) == 1
    assert body["conditions"] == ["partially_bleached", "partial_mortality"]
    assert body["gemini_result"] is not None
    assert body["gemini_result"]["model_name"] == "gemini-4-carbon"
    assert math.isclose(body["gemini_result"]["payload_kb"], 87.0, rel_tol=1e-3)
    assert body["gemini_result"]["ruler_type"] == "grid_slate"
    assert math.isclose(body["gemini_result"]["ruler_px_per_cm"], expected_px_per_cm, rel_tol=1e-4)
    assert body["gemini_result"]["conditions"] == ["partially_bleached", "partial_mortality"]
    assert body["gemini_result"]["confidence"] == 0.93

    # Cached RGBA crop was invalidated by rescan and cleanly regenerates on next request
    assert not rgba_cache.exists()
    assert client.get(f"/api/measurements/{mid}/crop.png").status_code == 200
    assert rgba_cache.is_file()

    # Persisted on GET /api/measurements/{id} and mask PNG on disk matches
    persisted = client.get(f"/api/measurements/{mid}").json()
    assert persisted["seg_model"] == "gemini_sam2"
    assert persisted["area_px"] == expected_area_px
    assert math.isclose(persisted["area_cm2"], expected_area_cm2, rel_tol=1e-4)
    assert persisted["conditions"] == ["partially_bleached", "partial_mortality"]
    assert persisted["gemini_result"]["model_name"] == "gemini-4-carbon"
    with get_db(settings.db_path) as conn:
        mask_path = conn.execute("SELECT mask_path FROM measurements WHERE id = ?", (mid,)).fetchone()["mask_path"]
    assert int(load_binary_mask(mask_path).sum()) == expected_area_px

    # 4. Fallback path: SAM 2.1 unavailable + no ruler_px_per_cm + no conditions -> falls back to ISNet
    # and preserves existing px_per_cm / ruler_type / conditions cleanly
    fallback_mask_u8 = np.zeros((600, 800), dtype=np.uint8)
    cv2.circle(fallback_mask_u8, (400, 330), 95, 1, -1)
    fallback_mask = fallback_mask_u8 > 0
    fallback_area_px = int(fallback_mask.sum())
    isnet_calls = {"count": 0}

    class _FakeGeminiNoScale:
        def analyze(self, bgr: np.ndarray) -> GeminiAnalysisResult:
            return GeminiAnalysisResult(
                model_name="gemini-4-carbon",
                payload_bytes=84_000,
                latency_ms=980.0,
                coral_bbox=None,
                coral_mask=None,
                ruler_type="none",
                ruler_px_per_cm=None,
                conditions=[],
                needs_manual_review=True,
                confidence=0.72,
                notes="Ruler occluded by hand.",
            )

    class _FakeISNet:
        def segment(self, bgr: np.ndarray, exclude_mask: np.ndarray | None = None) -> SegmentationResult:
            isnet_calls["count"] += 1
            return SegmentationResult(
                model_name="rembg_isnet_mock",
                mask=fallback_mask,
                bbox=(305, 235, 495, 425),
                area_px=fallback_area_px,
                inference_ms=55.0,
                device="cpu_onnx",
            )

    app.state.model_registry.get_gemini = lambda: _FakeGeminiNoScale()
    app.state.model_registry.get_sam2 = lambda: (_ for _ in ()).throw(FileNotFoundError("sam2 missing"))
    orig_get_segmenter = app.state.model_registry.get_segmenter
    app.state.model_registry.get_segmenter = (
        lambda seg_model="isnet": _FakeISNet() if seg_model == "isnet" else orig_get_segmenter(seg_model)
    )

    fb_resp = client.post(f"/api/measurements/{mid}/gemini-rescan")
    assert fb_resp.status_code == 200, fb_resp.text
    assert isnet_calls["count"] == 1
    fb_body = fb_resp.json()
    assert fb_body["seg_model"] == "gemini_sam2"
    assert fb_body["area_px"] == fallback_area_px
    # Preserved prior scale calibration & conditions since Gemini returned None / []
    assert math.isclose(fb_body["px_per_cm"], expected_px_per_cm, rel_tol=1e-4)
    assert fb_body["ruler_type"] == "grid_slate"
    assert math.isclose(fb_body["area_cm2"], round(fallback_area_px / (expected_px_per_cm**2), 4), rel_tol=1e-4)
    assert fb_body["conditions"] == ["partially_bleached", "partial_mortality"]
    assert fb_body["gemini_result"]["needs_manual_review"] is True
