import type {
  AnalyticsOverview,
  BatchJobStatus,
  ConfirmMatchesResponse,
  CoralSlot,
  CreateNurseryPayload,
  DemoSeedResponse,
  DiveBriefResponse,
  ExportPreviewResponse,
  GeminiAssistResult,
  HealthCondition,
  HealthStatus,
  MatchAssignmentPayload,
  MeasurementDetail,
  MeasurementSummary,
  ModelsStatus,
  Nursery,
  PreviousMeasurementRef,
  ReidEngine,
  ReviewStatus,
  RulerType,
  SamPoint,
  ScanResponse,
  SessionMatchesResponse,
  StartBatchPayload,
  StartBatchResponse,
  TriageResult,
} from "./types";

declare global {
  interface Window {
    __TAURI_INTERNALS__?: unknown;
    __POLYP_API_BASE__?: string;
    __POLYP_API_TOKEN__?: string;
  }
}

let runtimeApiBase = "";
let runtimeApiToken = "";

export function setApiConfig(baseUrl: string, token?: string): void {
  runtimeApiBase = baseUrl.replace(/\/+$/, "");
  if (token !== undefined) {
    runtimeApiToken = token;
  }
}

export function getApiBase(): string {
  if (runtimeApiBase) return runtimeApiBase;
  if (typeof window !== "undefined" && window.__POLYP_API_BASE__) {
    return window.__POLYP_API_BASE__.replace(/\/+$/, "");
  }
  const envBase = import.meta.env.VITE_API_BASE_URL as string | undefined;
  if (envBase) return envBase.replace(/\/+$/, "");
  return "";
}

export function getApiToken(): string {
  if (runtimeApiToken) return runtimeApiToken;
  if (typeof window !== "undefined" && window.__POLYP_API_TOKEN__) {
    return window.__POLYP_API_TOKEN__;
  }
  return (import.meta.env.VITE_POLYP_API_TOKEN as string | undefined) || "";
}

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && Boolean(window.__TAURI_INTERNALS__);
}

export function apiUrl(path: string): string {
  if (/^https?:\/\//i.test(path)) return path;
  const base = getApiBase();
  const normalized = path.startsWith("/") ? path : `/${path}`;
  return `${base}${normalized}`;
}

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail || `Request failed with status ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const method = (init.method || "GET").toUpperCase();
  const headers = new Headers(init.headers);

  if (
    init.body &&
    !(init.body instanceof FormData) &&
    !headers.has("Content-Type")
  ) {
    headers.set("Content-Type", "application/json");
  }

  const token = getApiToken();
  if (token && method !== "GET" && method !== "HEAD") {
    headers.set("X-Polyp-Token", token);
  }

  const res = await fetch(apiUrl(path), {
    ...init,
    method,
    headers,
  });

  if (!res.ok) {
    let detail = res.statusText;
    try {
      const data = (await res.json()) as { detail?: string; message?: string };
      detail = data.detail || data.message || JSON.stringify(data);
    } catch {
      try {
        detail = await res.text();
      } catch {
        // fallback to statusText
      }
    }
    throw new ApiError(res.status, detail);
  }

  if (res.status === 204) {
    return undefined as T;
  }
  return (await res.json()) as T;
}

function toQuery(params: Record<string, string | number | boolean | null | undefined>): string {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== "") {
      qs.set(k, String(v));
    }
  }
  const s = qs.toString();
  return s ? `?${s}` : "";
}

/* ---------------- System, Health & Demo Seed ---------------- */

export function getHealth(): Promise<HealthStatus> {
  return apiFetch<HealthStatus>("/api/health");
}

export function getModelsStatus(): Promise<ModelsStatus> {
  return apiFetch<ModelsStatus>("/api/models/status");
}

export function seedDemoData(fast = false): Promise<DemoSeedResponse> {
  return apiFetch<DemoSeedResponse>(`/api/demo/seed${toQuery({ fast: fast || undefined })}`, {
    method: "POST",
  });
}

export function resetDemoData(): Promise<{ status: string }> {
  return apiFetch<{ status: string }>("/api/demo/reset", {
    method: "POST",
  });
}

/* ---------------- Nurseries & Coral Slots ---------------- */

export function listNurseries(): Promise<Nursery[]> {
  return apiFetch<Nursery[]>("/api/nurseries");
}

export function createNursery(payload: CreateNurseryPayload): Promise<Nursery> {
  return apiFetch<Nursery>("/api/nurseries", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function listNurserySlots(nurseryId: number): Promise<CoralSlot[]> {
  return apiFetch<CoralSlot[]>(`/api/nurseries/${nurseryId}/slots`);
}

export function updateSlot(
  slotId: number,
  payload: { species?: string; status?: string; slot_code?: string }
): Promise<CoralSlot> {
  return apiFetch<CoralSlot>(`/api/slots/${slotId}`, {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}

export function replantSlot(
  slotId: number,
  payload: { species: string; notes?: string; replant_date?: string }
): Promise<CoralSlot> {
  return apiFetch<CoralSlot>(`/api/slots/${slotId}/replant`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

/* ---------------- Import, Scan & Batch Jobs ---------------- */

export function scanFolder(folderPath: string, nurseryId?: number | null): Promise<ScanResponse> {
  return apiFetch<ScanResponse>("/api/imports/scan", {
    method: "POST",
    body: JSON.stringify({
      folder_path: folderPath,
      nursery_id: nurseryId ?? undefined,
    }),
  });
}

export function uploadImportFiles(files: File[], nurseryId?: number | null): Promise<ScanResponse> {
  const form = new FormData();
  for (const file of files) {
    form.append("files", file, file.name);
  }
  if (nurseryId != null) {
    form.append("nursery_id", String(nurseryId));
  }
  return apiFetch<ScanResponse>("/api/imports/upload", {
    method: "POST",
    body: form,
  });
}

export function startBatchJob(payload: StartBatchPayload): Promise<StartBatchResponse> {
  return apiFetch<StartBatchResponse>("/api/jobs/batch", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function getBatchJob(jobId: string): Promise<BatchJobStatus> {
  return apiFetch<BatchJobStatus>(`/api/jobs/${encodeURIComponent(jobId)}`);
}

export function subscribeBatchJob(
  jobId: string,
  onUpdate: (status: BatchJobStatus) => void,
  onError?: (err: Error) => void
): () => void {
  let closed = false;
  let pollTimer: number | null = null;
  let es: EventSource | null = null;

  const stop = () => {
    closed = true;
    if (es) {
      es.close();
      es = null;
    }
    if (pollTimer !== null) {
      window.clearInterval(pollTimer);
      pollTimer = null;
    }
  };

  const startPolling = () => {
    if (closed || pollTimer !== null) return;
    const pollOnce = async () => {
      if (closed) return;
      try {
        const data = await getBatchJob(jobId);
        onUpdate(data);
        if (data.status === "completed" || data.status === "failed") {
          stop();
        }
      } catch (e) {
        onError?.(e instanceof Error ? e : new Error(String(e)));
      }
    };
    void pollOnce();
    pollTimer = window.setInterval(() => {
      void pollOnce();
    }, 900);
  };

  if (typeof EventSource !== "undefined") {
    try {
      es = new EventSource(apiUrl(`/api/jobs/${encodeURIComponent(jobId)}/events`));
      const handlePayload = (raw: string) => {
        if (closed) return;
        try {
          const parsed = JSON.parse(raw) as BatchJobStatus;
          onUpdate(parsed);
          if (parsed.status === "completed" || parsed.status === "failed") {
            stop();
          }
        } catch {
          // ignore malformed heartbeat chunk
        }
      };
      es.addEventListener("progress", (evt) => {
        handlePayload((evt as MessageEvent<string>).data);
      });
      es.onmessage = (evt) => {
        handlePayload(evt.data);
      };
      es.onerror = () => {
        if (closed) return;
        if (es) {
          es.close();
          es = null;
        }
        startPolling();
      };
    } catch {
      startPolling();
    }
  } else {
    startPolling();
  }

  return stop;
}

/* ---------------- Offline Coral Re-ID & Match Review ---------------- */

export function runAutoMatch(
  sessionId: number,
  reidEngine: ReidEngine = "winner_lite_89mb"
): Promise<SessionMatchesResponse> {
  return apiFetch<SessionMatchesResponse>(`/api/sessions/${sessionId}/auto-match`, {
    method: "POST",
    body: JSON.stringify({ reid_engine: reidEngine }),
  });
}

export function getSessionMatches(sessionId: number): Promise<SessionMatchesResponse> {
  return apiFetch<SessionMatchesResponse>(`/api/sessions/${sessionId}/matches`);
}

export function confirmSessionMatches(
  sessionId: number,
  assignments: MatchAssignmentPayload[],
  retrainAdapter = true
): Promise<ConfirmMatchesResponse> {
  return apiFetch<ConfirmMatchesResponse>(`/api/sessions/${sessionId}/matches/confirm`, {
    method: "POST",
    body: JSON.stringify({
      assignments,
      retrain_adapter: retrainAdapter,
    }),
  });
}

export function retrainNurseryReid(nurseryId: number): Promise<{
  nursery_id: number;
  n_samples: number;
  n_classes: number;
  retrain_ms: number;
  status: string;
}> {
  return apiFetch(`/api/nurseries/${nurseryId}/reid/retrain`, {
    method: "POST",
  });
}

/* ---------------- Interactive Review, SAM 2.1, Ruler, SLM & Gemini ---------------- */

export function listMeasurements(params?: {
  nursery_id?: number | null;
  session_id?: number | null;
  slot_id?: number | null;
  review_status?: ReviewStatus | null;
  condition?: HealthCondition | null;
  include_duplicates?: boolean;
}): Promise<MeasurementSummary[]> {
  return apiFetch<MeasurementSummary[]>(
    `/api/measurements${toQuery({
      nursery_id: params?.nursery_id,
      session_id: params?.session_id,
      slot_id: params?.slot_id,
      review_status: params?.review_status,
      condition: params?.condition,
      include_duplicates: params?.include_duplicates,
    })}`
  );
}

export function getMeasurementDetail(id: number): Promise<MeasurementDetail> {
  return apiFetch<MeasurementDetail>(`/api/measurements/${id}`);
}

export function getPreviousMeasurement(id: number): Promise<PreviousMeasurementRef | null> {
  return apiFetch<PreviousMeasurementRef | null>(`/api/measurements/${id}/previous`);
}

export function measurementImageUrl(id: number, maxSide = 1440, cacheBust?: string | number): string {
  return apiUrl(
    `/api/measurements/${id}/image${toQuery({ max_side: maxSide, v: cacheBust })}`
  );
}

export function measurementCropUrl(id: number, cacheBust?: string | number): string {
  return apiUrl(`/api/measurements/${id}/crop.png${toQuery({ v: cacheBust })}`);
}

export function transparentCropUrl(rawUrl: string | null | undefined, fallbackId?: number | null): string | null {
  if (rawUrl) {
    const upgraded = rawUrl.replace(/\/crop\.jpg(\?|$)/i, "/crop.png$1");
    return apiUrl(upgraded);
  }
  if (fallbackId != null) {
    return measurementCropUrl(fallbackId);
  }
  return null;
}

export function refineMeasurementMask(
  id: number,
  payload: { points: SamPoint[]; reset_to_auto?: boolean }
): Promise<MeasurementDetail> {
  return apiFetch<MeasurementDetail>(`/api/measurements/${id}/refine-mask`, {
    method: "POST",
    body: JSON.stringify({
      points: payload.points,
      reset_to_auto: Boolean(payload.reset_to_auto),
    }),
  });
}

export function calibrateMeasurementRuler(
  id: number,
  payload:
    | { mode: "manual_two_point"; p1: [number, number]; p2: [number, number]; known_cm: number }
    | { mode: "auto"; ruler_hint: RulerType }
): Promise<MeasurementDetail> {
  return apiFetch<MeasurementDetail>(`/api/measurements/${id}/calibrate-ruler`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function patchMeasurementReview(
  id: number,
  payload: {
    review_status?: ReviewStatus;
    conditions?: HealthCondition[];
    notes?: string;
    slot_id?: number;
  }
): Promise<MeasurementDetail> {
  return apiFetch<MeasurementDetail>(`/api/measurements/${id}/review`, {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}

export function runOfflineTriage(id: number, fieldNote?: string): Promise<TriageResult> {
  return apiFetch<TriageResult>(`/api/measurements/${id}/triage`, {
    method: "POST",
    body: JSON.stringify(fieldNote !== undefined ? { field_note: fieldNote } : {}),
  });
}

export function runGeminiAssist(id: number): Promise<GeminiAssistResult> {
  return apiFetch<GeminiAssistResult>(`/api/measurements/${id}/gemini-assist`, {
    method: "POST",
  });
}

export function rescanMeasurementWithGemini(
  measurementId: number
): Promise<MeasurementDetail> {
  return apiFetch<MeasurementDetail>(
    `/api/measurements/${measurementId}/gemini-rescan`,
    {
      method: "POST",
    }
  );
}

/* ---------------- Analytics (chDB) & Exports (shared with @frontend-analytics) ---------------- */

export function getAnalyticsOverview(params?: {
  nursery_id?: number | null;
  structure_id?: number | null;
  species?: string | null;
  include_duplicates?: boolean;
}): Promise<AnalyticsOverview> {
  return apiFetch<AnalyticsOverview>(
    `/api/analytics/overview${toQuery({
      nursery_id: params?.nursery_id,
      structure_id: params?.structure_id,
      species: params?.species,
      include_duplicates: params?.include_duplicates,
    })}`
  );
}

export function generateDiveBrief(nurseryId?: number | null): Promise<DiveBriefResponse> {
  return apiFetch<DiveBriefResponse>("/api/analytics/brief", {
    method: "POST",
    body: JSON.stringify(nurseryId != null ? { nursery_id: nurseryId } : {}),
  });
}

export function getExportPreview(params?: {
  nursery_id?: number | null;
  accepted_only?: boolean;
  exclude_duplicates?: boolean;
}): Promise<ExportPreviewResponse> {
  return apiFetch<ExportPreviewResponse>(
    `/api/exports/preview${toQuery({
      nursery_id: params?.nursery_id,
      accepted_only: params?.accepted_only,
      exclude_duplicates: params?.exclude_duplicates,
    })}`
  );
}

export function getCpceExportUrl(params?: {
  nursery_id?: number | null;
  accepted_only?: boolean;
  exclude_duplicates?: boolean;
}): string {
  return apiUrl(
    `/api/exports/cpce.xlsx${toQuery({
      nursery_id: params?.nursery_id,
      accepted_only: params?.accepted_only,
      exclude_duplicates: params?.exclude_duplicates,
    })}`
  );
}

export function getLongitudinalCsvUrl(params?: {
  nursery_id?: number | null;
  accepted_only?: boolean;
  exclude_duplicates?: boolean;
}): string {
  return apiUrl(
    `/api/exports/longitudinal.csv${toQuery({
      nursery_id: params?.nursery_id,
      accepted_only: params?.accepted_only,
      exclude_duplicates: params?.exclude_duplicates,
    })}`
  );
}
