/**
 * Optional online voice (Gradium via the local backend): record a WAV in the browser, transcribe it,
 * and read text aloud. Gradium does not accept the WebM that MediaRecorder produces, so we capture raw PCM.
 */
import { ApiError, apiUrl, getApiToken } from "./api";

const SAMPLE_RATE = 24000;

export interface Recording {
  stop: () => Promise<Blob>;
}

export async function startRecording(): Promise<Recording> {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const ctx = new AudioContext({ sampleRate: SAMPLE_RATE });
  const source = ctx.createMediaStreamSource(stream);
  const processor = ctx.createScriptProcessor(4096, 1, 1);
  const chunks: Float32Array[] = [];
  processor.onaudioprocess = (e) => chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
  source.connect(processor);
  processor.connect(ctx.destination);

  return {
    stop: async () => {
      processor.disconnect();
      source.disconnect();
      stream.getTracks().forEach((t) => t.stop());
      await ctx.close();
      return encodeWav(chunks, SAMPLE_RATE);
    },
  };
}

function encodeWav(chunks: Float32Array[], sampleRate: number): Blob {
  const samples = chunks.reduce((n, c) => n + c.length, 0);
  const view = new DataView(new ArrayBuffer(44 + samples * 2));
  const ascii = (offset: number, s: string) => [...s].forEach((ch, i) => view.setUint8(offset + i, ch.charCodeAt(0)));
  ascii(0, "RIFF");
  view.setUint32(4, 36 + samples * 2, true);
  ascii(8, "WAVE");
  ascii(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  ascii(36, "data");
  view.setUint32(40, samples * 2, true);
  let offset = 44;
  for (const chunk of chunks) {
    for (const v of chunk) {
      const s = Math.max(-1, Math.min(1, v));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      offset += 2;
    }
  }
  return new Blob([view], { type: "audio/wav" });
}

async function voicePost(path: string, body: BodyInit, contentType: string): Promise<Response> {
  const headers: Record<string, string> = { "Content-Type": contentType };
  const token = getApiToken();
  if (token) headers["X-Polyp-Token"] = token;
  const res = await fetch(apiUrl(path), { method: "POST", headers, body });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = ((await res.json()) as { detail?: string }).detail || detail;
    } catch {
      // keep statusText
    }
    throw new ApiError(res.status, detail);
  }
  return res;
}

export async function transcribe(wav: Blob): Promise<string> {
  const res = await voicePost("/api/voice/transcribe", wav, "audio/wav");
  return ((await res.json()) as { text: string }).text;
}

export async function speak(text: string): Promise<HTMLAudioElement> {
  const res = await voicePost("/api/voice/speak", JSON.stringify({ text }), "application/json");
  const audio = new Audio(URL.createObjectURL(await res.blob()));
  await audio.play();
  return audio;
}
