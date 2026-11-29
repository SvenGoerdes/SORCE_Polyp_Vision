"""Optional Gradium voice relay: fake Gradium, no network."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from polyp_vision.api.config import Settings
from polyp_vision.api.main import create_app
from polyp_vision.api.routes import voice


def _client(tmp_path: Path, key: str | None) -> TestClient:
    settings = Settings(data_dir=tmp_path / "data", api_token=None, gemini_api_key=None, gradium_api_key=key,
                        slm_url="http://127.0.0.1:19999/v1")
    return TestClient(create_app(settings))


def test_without_key_voice_is_off(tmp_path: Path) -> None:
    client = _client(tmp_path, None)
    assert client.get("/api/health").json()["gradium_configured"] is False
    assert client.post("/api/voice/speak", json={"text": "hi"}).status_code == 503
    assert client.post("/api/voice/transcribe", content=b"RIFF").status_code == 503


def test_transcribe_joins_text_messages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = {}

    def fake_post(url, headers, timeout, **kwargs):
        seen.update(url=url, headers=headers, **kwargs)
        lines = [{"type": "text", "text": "C3 looks", "start_s": 0.1}, {"type": "text", "text": "pale."},
                 {"type": "end_text", "stop_s": 1.2}]
        return httpx.Response(200, text="\n".join(json.dumps(m) for m in lines))

    monkeypatch.setattr(voice.httpx, "post", fake_post)
    client = _client(tmp_path, "test-key")
    assert client.get("/api/health").json()["gradium_configured"] is True

    r = client.post("/api/voice/transcribe", content=b"RIFF....", headers={"Content-Type": "audio/wav"})
    assert r.status_code == 200
    assert r.json() == {"text": "C3 looks pale."}
    assert seen["url"].endswith("/speech/asr")
    assert seen["headers"]["x-api-key"] == "test-key"
    assert seen["content"] == b"RIFF...."


def test_speak_returns_wav_and_caps_length(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = {}

    def fake_post(url, headers, timeout, **kwargs):
        seen.update(url=url, **kwargs)
        return httpx.Response(200, content=b"RIFFwav")

    monkeypatch.setattr(voice.httpx, "post", fake_post)
    r = _client(tmp_path, "test-key").post("/api/voice/speak", json={"text": "x" * 5000})
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/wav"
    assert r.content == b"RIFFwav"
    assert len(seen["json"]["text"]) == voice.MAX_TTS_CHARS


def test_gradium_errors_and_offline_are_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(tmp_path, "test-key")
    monkeypatch.setattr(voice.httpx, "post", lambda *a, **k: httpx.Response(401, text="bad key"))
    assert client.post("/api/voice/speak", json={"text": "hi"}).status_code == 502

    def offline(*a, **k):
        raise httpx.ConnectError("no internet")

    monkeypatch.setattr(voice.httpx, "post", offline)
    r = client.post("/api/voice/speak", json={"text": "hi"})
    assert r.status_code == 503
    assert "internet" in r.json()["detail"]
