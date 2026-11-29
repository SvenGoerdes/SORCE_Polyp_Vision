"""Optional online voice via Gradium: dictate field notes (speech-to-text) and hear the dive brief (text-to-speech).

The browser never sees the API key; these routes relay to Gradium's REST API. Without a key or internet they
return 503 and the offline app works as before.
"""

from __future__ import annotations

import json

import httpx
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from polyp_vision.api.config import get_settings

router = APIRouter(prefix="/api/voice", tags=["voice"])

GRADIUM_URL = "https://api.gradium.ai/api/speech"
VOICE_ID = "Bla6SbVMczYnOhfK"  # "Marlowe", en-US library voice
MAX_TTS_CHARS = 1400  # Gradium free tier allows 1,500 characters per session
TIMEOUT_S = 30.0


class SpeakRequest(BaseModel):
    text: str


def _api_key(request: Request) -> str:
    settings = getattr(request.app.state, "settings", None) or get_settings()
    if not settings.gradium_api_key:
        raise HTTPException(status_code=503, detail="Voice needs a GRADIUM_API_KEY in .env.")
    return settings.gradium_api_key


def _post(url: str, key: str, **kwargs) -> httpx.Response:
    try:
        resp = httpx.post(url, headers={"x-api-key": key, **kwargs.pop("headers", {})}, timeout=TIMEOUT_S, **kwargs)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail="Voice needs an internet connection.") from exc
    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail=f"Gradium error {resp.status_code}: {resp.text[:200]}")
    return resp


@router.post("/transcribe")
async def transcribe(request: Request) -> dict[str, str]:
    """Raw WAV body in, English transcript out."""
    key = _api_key(request)
    audio = await request.body()
    if not audio:
        raise HTTPException(status_code=400, detail="No audio received.")
    resp = await run_in_threadpool(
        _post, f"{GRADIUM_URL}/asr", key, content=audio, headers={"Content-Type": "audio/wav"},
        params={"json_config": json.dumps({"language": "en"})},
    )
    parts = []
    for line in resp.text.splitlines():
        if not line.strip():
            continue
        msg = json.loads(line)
        if msg.get("type") == "error":
            raise HTTPException(status_code=502, detail=f"Gradium error: {msg.get('message')}")
        if msg.get("type") == "text":
            parts.append(msg.get("text", "").strip())
    return {"text": " ".join(p for p in parts if p)}


@router.post("/speak")
def speak(req: SpeakRequest, request: Request) -> Response:
    """Text in, WAV audio out."""
    key = _api_key(request)
    text = req.text.strip()[:MAX_TTS_CHARS]
    if not text:
        raise HTTPException(status_code=400, detail="Nothing to read.")
    resp = _post(f"{GRADIUM_URL}/tts", key, json={
        "text": text, "voice_id": VOICE_ID, "output_format": "wav", "only_audio": True,
    })
    return Response(content=resp.content, media_type="audio/wav")
