export type HealthCondition =
  | "alive_healthy"
  | "dead"
  | "missing_or_dislodged"
  | "bleached"
  | "partially_bleached"
  | "diseased"
  | "damaged"
  | "partial_mortality"
  | "uncertain";

export type ReviewStatus = "pending" | "accepted" | "flagged" | "excluded";

export type RulerType =
  | "auto"
  | "blue_slate"
  | "tank_banger"
  | "grid_slate"
  | "manual_two_point"
  | "gemini_fallback"
  | "failed";

export type SegModel = "isnet" | "birefnet" | "opencv";

export type ReidEngine = "winner_lite_89mb" | "dual_202mb" | "manual";

export type TriageDecision =
  | "accept"
  | "flag_recheck"
  | "urgent_dive_inspect"
  | "replant_candidate"
  | "recalibrate_ruler";

export type TriagePriority = "low" | "medium" | "high" | "critical";

export type NavTab = "import" | "match-review" | "review" | "analytics" | "export";

export interface HealthStatus {
  status: string;
  offline_ready: boolean;
  gemini_configured: boolean;
  gradium_configured?: boolean;
  chdb_available: boolean;
  slm_engine: string;
  slm_online: boolean;
  data_dir: string;
  version: string;
}

export interface ModelStatusEntry {
  available: boolean;
  size_mb: number;
  device: string;
  note: string;
}

export interface ModelsStatus {
  ruler?: ModelStatusEntry;
  isnet?: ModelStatusEntry;
  birefnet?: ModelStatusEntry;
  sam2?: ModelStatusEntry;
  dinov2_reid?: ModelStatusEntry;
  gemini?: ModelStatusEntry;
  chdb?: ModelStatusEntry;
  slm?: ModelStatusEntry;
  [key: string]: ModelStatusEntry | undefined;
}

export interface DemoSeedResponse {
  nursery_id: number;
  nursery_name: string;
  sessions_seeded: number;
  measurements_seeded: number;
  enrolled_corals: number;
  reid_ready: boolean;
  unimported_demo_folder: string;
}

export interface Nursery {
  id: number;
  name: string;
  site: string;
  notes: string;
  enrolled_corals: number;
  sessions_count: number;
  reid_ready: boolean;
  reid_last_trained_at: string | null;
  created_at: string;
}

export interface CreateNurseryPayload {
  name: string;
  site?: string;
  structure_name?: string;
  default_species?: string;
  notes?: string;
}

export interface CoralSlot {
  id: number;
  nursery_id: number;
  structure_id: number;
  structure_name: string;
  slot_code: string;
  replant_cycle: number;
  fragment_uid: string;
  species: string;
  status: string;
  latest_measurement_id: number | null;
  latest_date: string | null;
  latest_area_cm2: number | null;
  latest_conditions: HealthCondition[];
  latest_review_status: ReviewStatus | null;
}

export interface ScannedFile {
  filename: string;
  source_path: string;
  inferred_coral_code: string | null;
  exif_date: string | null;
  md5_hash: string;
  file_size_bytes: number;
  is_duplicate: boolean;
  duplicate_of: string | null;
  ruler_hint?: RulerType;
  thumbnail_url?: string | null;
  preview_url?: string;
}

export interface ScanResponse {
  folder_path: string;
  inferred_date: string | null;
  today_date: string;
  files: ScannedFile[];
}

export interface BatchFileInput {
  source_path: string;
  coral_code: string | null;
}

export interface StartBatchPayload {
  nursery_id: number;
  is_new_nursery_baseline: boolean;
  dive_date: string;
  source_folder: string;
  seg_model: SegModel;
  ruler_hint: RulerType;
  reid_engine: ReidEngine;
  run_gemini: boolean;
  skip_duplicates: boolean;
  files: BatchFileInput[];
}

export interface StartBatchResponse {
  job_id: string;
  session_id: number;
  status: string;
  total: number;
}

export interface BatchJobStatus {
  job_id: string;
  job_type: string;
  session_id: number;
  status: "queued" | "running" | "completed" | "failed";
  total: number;
  processed: number;
  current_file: string | null;
  stage: string;
  timings_ms: {
    avg_ruler?: number;
    avg_seg?: number;
    avg_reid?: number;
    total_elapsed?: number;
    [key: string]: number | undefined;
  };
  error: string | null;
}

export interface MatchCandidate {
  slot_id: number;
  slot_code: string;
  score: number;
  reference_measurement_id: number | null;
  reference_crop_url: string | null;
  reference_area_cm2: number | null;
}

export interface MatchProposal {
  measurement_id: number;
  filename: string;
  new_area_cm2: number | null;
  new_image_url: string;
  new_crop_url: string;
  suggested_slot_id: number | null;
  suggested_slot_code: string | null;
  confidence: number;
  confidence_tier: "high" | "medium" | "low";
  is_possible_new: boolean;
  reference_measurement_id: number | null;
  reference_date: string | null;
  reference_area_cm2: number | null;
  growth_pct: number | null;
  reference_image_url: string | null;
  reference_crop_url: string | null;
  candidates: MatchCandidate[];
  confirmed_slot_id: number | null;
  resolution_action: string | null;
}

export interface SessionMatchesResponse {
  session_id: number;
  nursery_id: number;
  dive_date: string;
  reid_engine: ReidEngine | string;
  summary: {
    total: number;
    high_confidence: number;
    needs_check: number;
    possible_new: number;
    confirmed: number;
  };
  proposals: MatchProposal[];
}

export type MatchAssignmentPayload =
  | { measurement_id: number; action: "match"; slot_id: number }
  | { measurement_id: number; action: "new_coral"; new_slot_code: string; species: string }
  | { measurement_id: number; action: "replant"; slot_id: number; species: string };

export interface ConfirmMatchesResponse {
  confirmed_count: number;
  new_slots_created: number;
  replants_created: number;
  retrained: boolean;
  retrain_ms: number;
}

export interface MaskPolygons {
  outer: [number, number][][];
  holes: [number, number][][];
}

export interface PreviousMeasurementRef {
  id: number;
  dive_date: string;
  area_cm2: number | null;
  growth_pct: number | null;
  conditions: HealthCondition[];
  image_url: string;
  crop_url: string;
}

export interface TriageResult {
  engine: string;
  decision: TriageDecision;
  priority: TriagePriority;
  conditions: HealthCondition[];
  reason: string;
  latency_ms: number;
}

export interface GeminiAssistResult {
  model_name: string;
  payload_kb: number;
  latency_ms: number;
  ruler_type: RulerType | string | null;
  ruler_px_per_cm: number | null;
  conditions: HealthCondition[];
  needs_manual_review: boolean;
  confidence: number;
  notes: string;
}

export interface MeasurementSummary {
  id: number;
  session_id: number;
  dive_date: string;
  slot_id: number | null;
  slot_code: string;
  replant_cycle: number;
  filename: string;
  area_cm2: number | null;
  area_px: number | null;
  px_per_cm: number | null;
  ruler_type: RulerType | string;
  ruler_confidence: number | null;
  is_ruler_manual: boolean;
  is_mask_edited: boolean;
  is_duplicate: boolean;
  review_status: ReviewStatus;
  conditions: HealthCondition[];
  thumbnail_url: string;
  crop_url: string;
}

export interface MeasurementDetail extends MeasurementSummary {
  img_width: number;
  img_height: number;
  seg_model: string;
  polygons: MaskPolygons | null;
  notes: string;
  gemini_result: GeminiAssistResult | null;
  triage_result: TriageResult | null;
  previous_measurement: PreviousMeasurementRef | null;
}

export interface SamPoint {
  x: number;
  y: number;
  label: 0 | 1;
}

/* Analytics & Export types (shared with @frontend-analytics) */
export interface AnalyticsKpis {
  active_fragments: number;
  survival_pct: number;
  mean_growth_cm2_per_month: number;
  health_alerts: number;
  reviewed_count: number;
  total_measurements: number;
}

export interface AnalyticsSeriesPoint {
  date: string;
  area_cm2: number | null;
  measurement_id: number;
  conditions: HealthCondition[];
  is_anomaly: boolean;
}

export interface AnalyticsSeries {
  slot_id: number;
  series_label: string;
  slot_code: string;
  replant_cycle: number;
  structure_name: string;
  species: string;
  points: AnalyticsSeriesPoint[];
}

export interface SurvivalMatrixItem {
  slot_id: number;
  structure_name: string;
  slot_code: string;
  replant_cycle: number;
  status: string;
  latest_area_cm2: number | null;
  growth_pct: number | null;
  conditions: HealthCondition[];
  health_severity: "healthy" | "warning" | "critical" | "unknown" | string;
  latest_measurement_id: number | null;
}

export interface AnalyticsAnomaly {
  type: string;
  severity: "info" | "warning" | "critical" | string;
  date: string;
  slot_code: string;
  measurement_id: number;
  delta_pct: number;
  message: string;
}

export interface AnalyticsOverview {
  engine: string;
  kpis: AnalyticsKpis;
  dates: string[];
  series: AnalyticsSeries[];
  survival_matrix: SurvivalMatrixItem[];
  anomalies: AnalyticsAnomaly[];
}

export interface DiveBriefActionItem {
  priority: "high" | "medium" | "low" | string;
  slot_codes: string[];
  action: string;
  rationale: string;
}

export interface DiveBriefResponse {
  engine: string;
  headline: string;
  alert_level: "normal" | "elevated" | "critical" | string;
  action_items: DiveBriefActionItem[];
  summary: string;
  latency_ms: number;
}

export interface ExportPreviewSheet {
  name: string;
  columns: string[];
  rows: Record<string, unknown>[];
  total_rows?: number;
}

export interface ExportPreviewResponse {
  nursery_id?: number | null;
  sheets?: ExportPreviewSheet[];
  cpce_matrix?: Record<string, unknown>[];
  health_audit_log?: Record<string, unknown>[];
  growth_summary?: Record<string, unknown>[];
  [key: string]: unknown;
}
