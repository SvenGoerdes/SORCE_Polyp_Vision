import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  Clock,
  Copy,
  Download,
  FileSpreadsheet,
  FileText,
  Info,
  Loader2,
  ShieldCheck,
  Sparkles,
  Table2,
  TrendingDown,
  XCircle,
} from "lucide-react";
import type {
  AnalyticsAnomaly,
  ExportPreviewResponse,
  ExportPreviewSheet,
} from "../lib/types";
import {
  getAnalyticsOverview,
  getCpceExportUrl,
  getExportPreview,
  getLongitudinalCsvUrl,
  listMeasurements,
  listNurseries,
  seedDemoData,
} from "../lib/api";
import { formatDateShort } from "../lib/format";
import { Badge, type BadgeTone } from "../components/ui/Badge";
import { Button } from "../components/ui/Button";
import { Card } from "../components/ui/Card";
import { Switch } from "../components/ui/Switch";
import { ToastStack, type ToastItem, type ToastTone } from "../components/ui/Toast";

export interface ExportViewProps {
  nurseryId: number | null;
  onSelectNursery: (id: number | null) => void;
  onJumpToReview?: () => void;
}

type SheetKey = "cpce" | "audit" | "summary";

interface CellMetaEntry {
  status?: "measured" | "not_surveyed" | "duplicate" | string;
  review_status?: "accepted" | "pending" | "flagged" | "excluded" | string | null;
  duplicate_of?: string | null;
}

interface NormalizedSheet {
  key: SheetKey;
  tabLabel: string;
  columns: string[];
  rows: Record<string, unknown>[];
  totalRows: number;
}

const SHEET_TABS: { key: SheetKey; label: string }[] = [
  { key: "cpce", label: "Sheet 1: Projected Planar Area (cm²)" },
  { key: "audit", label: "Sheet 2: Health & Audit Log" },
  { key: "summary", label: "Sheet 3: Growth Summary" },
];

const ISO_DATE_RE = /^\d{4}-\d{2}(?:-\d{2})?(?:\s*\(cm[²2]\))?$/i;
const SHORT_DATE_RE = /^(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{4}$/i;

function isHiddenColumnKey(key: string): boolean {
  return key.startsWith("_") || key === "cell_meta";
}

function isDateColumnHeader(col: string): boolean {
  const trimmed = col.trim();
  return ISO_DATE_RE.test(trimmed) || SHORT_DATE_RE.test(trimmed);
}

function extractSheetFromCandidate(
  candidate: unknown,
  key: SheetKey,
  tabLabel: string
): NormalizedSheet {
  if (Array.isArray(candidate)) {
    const rows = candidate.filter(
      (r): r is Record<string, unknown> => r !== null && typeof r === "object"
    );
    const colSet = new Set<string>();
    for (const r of rows) {
      for (const k of Object.keys(r)) {
        if (!isHiddenColumnKey(k)) colSet.add(k);
      }
    }
    return {
      key,
      tabLabel,
      columns: Array.from(colSet),
      rows,
      totalRows: rows.length,
    };
  }

  if (candidate && typeof candidate === "object") {
    const obj = candidate as Partial<ExportPreviewSheet>;
    const rows = Array.isArray(obj.rows)
      ? obj.rows.filter((r): r is Record<string, unknown> => r !== null && typeof r === "object")
      : [];
    const columns =
      Array.isArray(obj.columns) && obj.columns.length > 0
        ? obj.columns.filter((c) => !isHiddenColumnKey(c))
        : rows.length > 0
          ? Object.keys(rows[0]).filter((k) => !isHiddenColumnKey(k))
          : [];
    return {
      key,
      tabLabel,
      columns,
      rows,
      totalRows: typeof obj.total_rows === "number" ? obj.total_rows : rows.length,
    };
  }

  return { key, tabLabel, columns: [], rows: [], totalRows: 0 };
}

function normalizeExportPreview(
  data: ExportPreviewResponse | undefined
): Record<SheetKey, NormalizedSheet> {
  if (!data) {
    return {
      cpce: { key: "cpce", tabLabel: SHEET_TABS[0].label, columns: [], rows: [], totalRows: 0 },
      audit: { key: "audit", tabLabel: SHEET_TABS[1].label, columns: [], rows: [], totalRows: 0 },
      summary: { key: "summary", tabLabel: SHEET_TABS[2].label, columns: [], rows: [], totalRows: 0 },
    };
  }

  if (Array.isArray(data.sheets) && data.sheets.length > 0) {
    const findByPattern = (patterns: string[], fallbackIdx: number) => {
      const matched = data.sheets!.find((s) => {
        const lower = (s.name || "").toLowerCase();
        return patterns.some((p) => lower.includes(p));
      });
      return matched ?? data.sheets![fallbackIdx];
    };

    return {
      cpce: extractSheetFromCandidate(
        findByPattern(["cpce", "area", "planar", "matrix"], 0),
        "cpce",
        SHEET_TABS[0].label
      ),
      audit: extractSheetFromCandidate(
        findByPattern(["health", "audit", "log"], 1),
        "audit",
        SHEET_TABS[1].label
      ),
      summary: extractSheetFromCandidate(
        findByPattern(["summary", "growth"], 2),
        "summary",
        SHEET_TABS[2].label
      ),
    };
  }

  return {
    cpce: extractSheetFromCandidate(
      data.cpce_matrix ?? data.sheet1 ?? data.matrix,
      "cpce",
      SHEET_TABS[0].label
    ),
    audit: extractSheetFromCandidate(
      data.health_audit_log ?? data.sheet2 ?? data.audit_log,
      "audit",
      SHEET_TABS[1].label
    ),
    summary: extractSheetFromCandidate(
      data.growth_summary ?? data.sheet3 ?? data.summary,
      "summary",
      SHEET_TABS[2].label
    ),
  };
}

function isNumericColumn(col: string, rows: Record<string, unknown>[]): boolean {
  if (isDateColumnHeader(col)) return true;
  const lower = col.toLowerCase();
  if (
    lower.includes("area") ||
    lower.includes("cm2") ||
    lower.includes("cm²") ||
    lower.includes("growth") ||
    lower.includes("pct") ||
    lower.includes("%") ||
    lower.includes("px_per_cm") ||
    lower.includes("confidence") ||
    lower.includes("count") ||
    lower.includes("rate") ||
    lower.includes("total") ||
    lower.includes("mean") ||
    lower.includes("median") ||
    lower.includes("delta")
  ) {
    return true;
  }
  const sample = rows.find((r) => r[col] !== null && r[col] !== undefined && r[col] !== "");
  return sample !== undefined && typeof sample[col] === "number";
}

function formatColumnHeader(col: string): string {
  if (isDateColumnHeader(col)) return col;
  const lower = col.toLowerCase();
  const special: Record<string, string> = {
    slot_code: "Code",
    coral_code: "Code",
    code: "Code",
    replant_cycle: "Replant Cycle",
    net_growth: "Net Growth",
    net_growth_pct: "Net Growth",
    growth_pct: "Net Growth",
    area_cm2: "Area (cm²)",
    px_per_cm: "Scale (px/cm)",
    review_status: "Status",
    status: "Status",
    dive_date: "Dive Date",
    ruler_type: "Ruler Type",
    ruler_confidence: "Ruler Conf.",
    conditions: "Health Conditions",
    species: "Species",
    structure_name: "Structure",
  };
  if (special[lower]) return special[lower];
  return col
    .replace(/_/g, " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function columnWidthPx(col: string, colIdx: number, sheet: SheetKey): string {
  if (colIdx === 0) return sheet === "cpce" ? "88px" : "96px";
  const lower = col.toLowerCase();
  if (isDateColumnHeader(col)) return "148px";
  if (lower === "replant_cycle" || lower === "cycle") return "110px";
  if (lower === "status" || lower === "review_status") return "118px";
  if (lower.includes("growth") || lower.includes("delta")) return "116px";
  if (lower === "notes" || lower === "conditions" || lower === "filename") return "210px";
  if (lower === "species" || lower === "structure_name") return "144px";
  return "122px";
}

function renderStatusBadge(raw: string) {
  const lower = raw.toLowerCase().trim();
  let tone: BadgeTone = "neutral";
  let label = raw;
  let Icon = Clock;

  if (lower === "accepted" || lower === "verified" || lower === "active" || lower === "healthy") {
    tone = "success";
    label = lower === "accepted" ? "Verified" : raw.replace(/_/g, " ");
    Icon = CheckCircle2;
  } else if (lower === "flagged" || lower === "warning" || lower === "needs_review") {
    tone = "warning";
    label = lower === "flagged" ? "Flagged" : raw.replace(/_/g, " ");
    Icon = AlertTriangle;
  } else if (lower === "excluded" || lower === "dead" || lower === "critical") {
    tone = "danger";
    label = raw.replace(/_/g, " ");
    Icon = XCircle;
  } else {
    tone = "neutral";
    label = raw.replace(/_/g, " ");
    Icon = Clock;
  }

  return (
    <Badge
      tone={tone}
      icon={<Icon className="h-3 w-3" strokeWidth={1.75} />}
      className="capitalize py-0.5 leading-none"
    >
      {label}
    </Badge>
  );
}

function parseNumericValue(val: unknown): number | null {
  if (typeof val === "number" && !Number.isNaN(val)) return val;
  if (typeof val === "string") {
    const cleaned = val.replace(/[+,%\s]|cm²|cm2/gi, "");
    if (!cleaned) return null;
    const n = Number(cleaned);
    return Number.isNaN(n) ? null : n;
  }
  return null;
}

function formatAnomalyTooltip(anomaly: AnalyticsAnomaly): string {
  const dateLabel = formatDateShort(anomaly.date);
  const deltaStr =
    anomaly.delta_pct < 0
      ? `−${Math.abs(anomaly.delta_pct).toFixed(1)}%`
      : `+${anomaly.delta_pct.toFixed(1)}%`;
  if (anomaly.type.toLowerCase() === "calibration_dip") {
    return `${dateLabel} calibration dip (${anomaly.slot_code}): ${deltaStr} vs expected trend`;
  }
  return `${dateLabel} ${anomaly.type.replace(/_/g, " ")} (${anomaly.slot_code}): ${deltaStr} — ${anomaly.message}`;
}

export function ExportView({ nurseryId, onSelectNursery, onJumpToReview }: ExportViewProps) {
  const queryClient = useQueryClient();
  const hasAutoSelectedRef = useRef(false);

  const [acceptedOnly, setAcceptedOnly] = useState(false);
  const [excludeDuplicates, setExcludeDuplicates] = useState(true);
  const [includeHealthAudit, setIncludeHealthAudit] = useState(true);
  const [activeSheet, setActiveSheet] = useState<SheetKey>("cpce");
  const [downloadingFormat, setDownloadingFormat] = useState<"xlsx" | "csv" | null>(null);
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  const pushToast = useCallback((tone: ToastTone, title: string, description?: string) => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    setToasts((prev) => [...prev.slice(-3), { id, tone, title, description }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 5200);
  }, []);

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const nurseriesQuery = useQuery({
    queryKey: ["nurseries"],
    queryFn: listNurseries,
  });

  const nurseries = nurseriesQuery.data ?? [];

  useEffect(() => {
    if (!hasAutoSelectedRef.current && nurseryId == null && nurseries.length > 0) {
      hasAutoSelectedRef.current = true;
      onSelectNursery(nurseries[0].id);
    }
  }, [nurseryId, nurseries, onSelectNursery]);

  useEffect(() => {
    if (!includeHealthAudit && activeSheet !== "cpce") {
      setActiveSheet("cpce");
    }
  }, [includeHealthAudit, activeSheet]);

  const previewQuery = useQuery({
    queryKey: ["export-preview", nurseryId, acceptedOnly, excludeDuplicates],
    queryFn: () =>
      getExportPreview({
        nursery_id: nurseryId ?? undefined,
        accepted_only: acceptedOnly,
        exclude_duplicates: excludeDuplicates,
      }),
    enabled: nurseries.length > 0 || !nurseriesQuery.isLoading,
  });

  const overviewQuery = useQuery({
    queryKey: ["analytics-overview", nurseryId, "", !excludeDuplicates],
    queryFn: () =>
      getAnalyticsOverview({
        nursery_id: nurseryId ?? undefined,
        include_duplicates: !excludeDuplicates,
      }),
    enabled: nurseries.length > 0,
  });

  const measurementsQuery = useQuery({
    queryKey: ["measurements", nurseryId],
    queryFn: () => listMeasurements({ nursery_id: nurseryId ?? undefined }),
    enabled: nurseries.length > 0,
  });

  const demoSeedMutation = useMutation({
    mutationFn: () => seedDemoData(false),
    onSuccess: (res) => {
      void queryClient.invalidateQueries({ queryKey: ["nurseries"] });
      void queryClient.invalidateQueries({ queryKey: ["export-preview"] });
      void queryClient.invalidateQueries({ queryKey: ["analytics-overview"] });
      void queryClient.invalidateQueries({ queryKey: ["measurements"] });
      onSelectNursery(res.nursery_id);
      pushToast(
        "success",
        "SORCE demo nursery loaded",
        `${res.measurements_seeded} measurements ready for CPCe Excel & CSV export.`
      );
    },
    onError: (err) => {
      pushToast(
        "danger",
        "Failed to load demo data",
        err instanceof Error ? err.message : String(err)
      );
    },
  });

  const sheets = useMemo(() => normalizeExportPreview(previewQuery.data), [previewQuery.data]);
  const currentSheet = sheets[activeSheet];

  const fallbackCellMetaMap = useMemo(() => {
    const map = new Map<string, CellMetaEntry>();
    for (const m of measurementsQuery.data ?? []) {
      const code = (m.slot_code || "").toUpperCase();
      if (!code || !m.dive_date) continue;
      const keyIso = `${code}__${m.dive_date}`;
      const keyShort = `${code}__${formatDateShort(m.dive_date).toUpperCase()}`;
      const entry: CellMetaEntry = m.is_duplicate
        ? { status: "duplicate", review_status: m.review_status, duplicate_of: null }
        : { status: "measured", review_status: m.review_status, duplicate_of: null };
      if (!map.has(keyIso) || !m.is_duplicate) {
        map.set(keyIso, entry);
        map.set(keyShort, entry);
      }
    }
    return map;
  }, [measurementsQuery.data]);

  const skippedDuplicatesCount = useMemo(() => {
    const raw = previewQuery.data;
    if (!raw) return null;
    const candidate =
      raw.duplicates_excluded ?? raw.skipped_duplicates ?? raw.duplicate_count ?? null;
    if (typeof candidate === "number") return candidate;
    const list = measurementsQuery.data;
    if (list && list.length > 0) {
      return list.filter((m) => m.is_duplicate).length;
    }
    return null;
  }, [previewQuery.data, measurementsQuery.data]);

  const pendingReviewSummary = useMemo(() => {
    const list = measurementsQuery.data ?? [];
    if (list.length === 0) return null;
    const nonDup = excludeDuplicates ? list.filter((m) => !m.is_duplicate) : list;
    if (nonDup.length === 0) return null;

    const latestDate = nonDup.reduce(
      (max, m) => (m.dive_date > max ? m.dive_date : max),
      nonDup[0].dive_date
    );
    const latestItems = nonDup.filter((m) => m.dive_date === latestDate);
    const latestPending = latestItems.filter(
      (m) => m.review_status === "pending" || m.review_status === "flagged"
    ).length;

    if (latestPending > 0) {
      return {
        pendingCount: latestPending,
        totalCount: latestItems.length,
        scopeLabel: `${formatDateShort(latestDate)} measurements`,
      };
    }

    const totalPending = nonDup.filter(
      (m) => m.review_status === "pending" || m.review_status === "flagged"
    ).length;
    if (totalPending > 0) {
      return {
        pendingCount: totalPending,
        totalCount: nonDup.length,
        scopeLabel: "nursery measurements",
      };
    }
    return null;
  }, [measurementsQuery.data, excludeDuplicates]);

  const anomalyByCell = useMemo(() => {
    const map = new Map<string, AnalyticsAnomaly>();
    const anomalies = overviewQuery.data?.anomalies ?? [];
    for (const a of anomalies) {
      map.set(`${a.slot_code.toUpperCase()}__${a.date}`, a);
      map.set(`${a.slot_code.toUpperCase()}__${formatDateShort(a.date).toUpperCase()}`, a);
    }
    return map;
  }, [overviewQuery.data?.anomalies]);

  const dateColumns = useMemo(() => {
    return currentSheet.columns.filter((c) => isDateColumnHeader(c));
  }, [currentSheet.columns]);

  // Compute Sheet 1 Nursery Mean (surveyed) footer stats including non-null sample count n
  const nurseryMeanStats = useMemo(() => {
    if (activeSheet !== "cpce" || currentSheet.rows.length === 0) return null;
    const stats: Record<string, { mean: number | null; count: number }> = {};
    for (const col of currentSheet.columns) {
      const lower = col.toLowerCase();
      const isDate = isDateColumnHeader(col);
      const isGrowth =
        lower.includes("growth") || lower.includes("delta") || lower === "net_growth_pct";
      if (!isDate && !isGrowth) continue;
      const vals = currentSheet.rows
        .map((r) => parseNumericValue(r[col]))
        .filter((v): v is number => v !== null);
      stats[col] = {
        mean: vals.length > 0 ? vals.reduce((acc, v) => acc + v, 0) / vals.length : null,
        count: vals.length,
      };
    }
    return stats;
  }, [activeSheet, currentSheet.columns, currentSheet.rows]);

  const selectedNurseryName = useMemo(() => {
    if (nurseryId == null) return "All_Nurseries";
    const found = nurseries.find((n) => n.id === nurseryId);
    return found ? found.name.replace(/[^a-zA-Z0-9_-]+/g, "_") : `Nursery_${nurseryId}`;
  }, [nurseryId, nurseries]);

  const handleReviewNavigate = () => {
    if (onJumpToReview) {
      onJumpToReview();
      return;
    }
    window.dispatchEvent(new CustomEvent("sorce:nav", { detail: "review" }));
    const navButtons = document.querySelectorAll<HTMLButtonElement>(
      'nav[aria-label="Primary sections"] button'
    );
    for (const btn of navButtons) {
      if (btn.textContent?.trim().startsWith("Review")) {
        btn.click();
        return;
      }
    }
  };

  const handleDownload = async (format: "xlsx" | "csv") => {
    setDownloadingFormat(format);
    try {
      const baseParams = {
        nursery_id: nurseryId ?? undefined,
        accepted_only: acceptedOnly,
        exclude_duplicates: excludeDuplicates,
      };
      const baseUrl =
        format === "xlsx" ? getCpceExportUrl(baseParams) : getLongitudinalCsvUrl(baseParams);
      const url =
        format === "xlsx" && !includeHealthAudit
          ? `${baseUrl}${baseUrl.includes("?") ? "&" : "?"}include_health_audit=false`
          : baseUrl;

      const res = await fetch(url);
      if (!res.ok) {
        let detail = res.statusText;
        try {
          const body = (await res.json()) as { detail?: string };
          if (body.detail) detail = body.detail;
        } catch {
          // fallback to statusText
        }
        throw new Error(detail || `Download failed (${res.status})`);
      }

      const blob = await res.blob();
      const cd = res.headers.get("Content-Disposition") || "";
      const filenameMatch = cd.match(/filename\*?=(?:UTF-8''|")?([^";\n]+)/i);
      const fallbackName =
        format === "xlsx"
          ? `CPCe_Result_Growth_Rate_${selectedNurseryName}.xlsx`
          : `SORCE_Longitudinal_${selectedNurseryName}.csv`;
      const filename = filenameMatch?.[1]?.replace(/["']/g, "") || fallbackName;

      const objectUrl = window.URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = objectUrl;
      anchor.download = filename;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      window.URL.revokeObjectURL(objectUrl);

      pushToast(
        "success",
        format === "xlsx" ? "CPCe Excel workbook exported" : "Longitudinal CSV exported",
        `Saved ${filename} (${(blob.size / 1024).toFixed(1)} KB) offline.`
      );
    } catch (err) {
      pushToast(
        "danger",
        `Failed to export ${format.toUpperCase()}`,
        err instanceof Error ? err.message : String(err)
      );
    } finally {
      setDownloadingFormat(null);
    }
  };

  // Count duplicates per date column for exact partial-coverage tooltip explanations
  const duplicatesByDate = useMemo(() => {
    const map = new Map<string, number>();
    for (const m of measurementsQuery.data ?? []) {
      if (!m.is_duplicate || !m.dive_date) continue;
      map.set(m.dive_date, (map.get(m.dive_date) ?? 0) + 1);
      const shortKey = formatDateShort(m.dive_date).toUpperCase();
      map.set(shortKey, (map.get(shortKey) ?? 0) + 1);
    }
    return map;
  }, [measurementsQuery.data]);

  // Dynamic counts for the explicit "All (13) | Accepted only (1)" segmented pill control
  const reviewFilterCounts = useMemo(() => {
    const list = measurementsQuery.data ?? [];
    const nonDup = excludeDuplicates ? list.filter((m) => !m.is_duplicate) : list;
    const allCorals =
      overviewQuery.data?.kpis.active_fragments ??
      (sheets.cpce.totalRows > 0 ? sheets.cpce.totalRows : 0);

    if (nonDup.length === 0) {
      return { allCount: allCorals, acceptedCount: 0 };
    }

    const latestDate = nonDup.reduce(
      (max, m) => (m.dive_date > max ? m.dive_date : max),
      nonDup[0].dive_date
    );
    const latestItems = nonDup.filter((m) => m.dive_date === latestDate);
    const latestAccepted = latestItems.filter((m) => m.review_status === "accepted").length;

    return {
      allCount: allCorals > 0 ? allCorals : latestItems.length,
      acceptedCount: latestAccepted,
    };
  }, [measurementsQuery.data, excludeDuplicates, overviewQuery.data?.kpis.active_fragments, sheets.cpce.totalRows]);

  const isEmptyDatabase = !nurseriesQuery.isLoading && nurseries.length === 0;
  const activeSheetCount = includeHealthAudit ? 3 : 1;
  const lastDateCol = dateColumns.length > 0 ? dateColumns[dateColumns.length - 1] : null;
  const unverifiedPendingCount =
    !acceptedOnly && pendingReviewSummary ? pendingReviewSummary.pendingCount : 0;

  return (
    <main className="mx-auto max-w-[1600px] px-4 lg:px-6 py-2.5 space-y-2 animate-enter-soft">
      {/* Compact Top Export Configurator Bar with Custom Select Chevron */}
      <Card padding="none" className="rounded-2xl px-4 py-2">
        <div className="flex flex-col xl:flex-row xl:items-center justify-between gap-2.5">
          {/* Left + Middle: Nursery Selector & 3 Export Filter Toggles */}
          <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
            <label className="flex items-center gap-2 text-xs font-medium text-[var(--color-text-secondary)]">
              <span className="text-xs font-semibold uppercase tracking-[0.04em] text-[var(--color-text-muted)] whitespace-nowrap">
                Nursery
              </span>
              <div className="relative">
                <select
                  id="export-nursery-select"
                  aria-label="Select nursery to export"
                  value={nurseryId ?? ""}
                  onChange={(e) => {
                    const raw = e.target.value;
                    onSelectNursery(raw === "" ? null : Number(raw));
                  }}
                  disabled={nurseries.length === 0}
                  className="field-input appearance-none rounded-lg pl-2.5 pr-9 py-1.5 text-base sm:text-sm min-h-9 min-w-[215px] cursor-pointer"
                >
                  <option value="">All Nurseries</option>
                  {nurseries.map((n) => (
                    <option key={n.id} value={n.id}>
                      {n.name}
                    </option>
                  ))}
                </select>
                <ChevronDown
                  strokeWidth={1.5}
                  className="pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2 h-4 w-4 text-[var(--color-text-secondary)]"
                />
              </div>
            </label>

            <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
              {/* Explicit Segmented Pill Control replacing ambiguous Accepted-only switch */}
              <div
                role="group"
                aria-label="Measurement review filter"
                className="inline-flex items-center gap-0.5 bg-[var(--color-bg-page)]/85 p-0.5 rounded-lg ring-1 ring-white/10"
              >
                <button
                  type="button"
                  aria-pressed={!acceptedOnly}
                  onClick={() => setAcceptedOnly(false)}
                  className={[
                    "tap-clean rounded-md px-2.5 py-1 text-xs font-medium whitespace-nowrap tabular-nums cursor-pointer transition-[background-color,color] duration-150",
                    "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--color-accent-solid)]",
                    !acceptedOnly
                      ? "bg-[var(--color-bg-elevated)] text-[var(--color-text-primary)] font-semibold ring-1 ring-inset ring-white/15"
                      : "text-[var(--color-text-secondary)] hover:text-[var(--color-text-primary)]",
                  ].join(" ")}
                >
                  All ({reviewFilterCounts.allCount})
                </button>
                <button
                  type="button"
                  aria-pressed={acceptedOnly}
                  onClick={() => setAcceptedOnly(true)}
                  className={[
                    "tap-clean rounded-md px-2.5 py-1 text-xs font-medium whitespace-nowrap tabular-nums cursor-pointer transition-[background-color,color] duration-150",
                    "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--color-accent-solid)]",
                    acceptedOnly
                      ? "bg-[var(--color-bg-elevated)] text-[var(--color-accent-text)] font-semibold ring-1 ring-inset ring-[var(--color-accent-solid)]/35"
                      : "text-[var(--color-text-secondary)] hover:text-[var(--color-text-primary)]",
                  ].join(" ")}
                >
                  Accepted only ({reviewFilterCounts.acceptedCount})
                </button>
              </div>

              <div className="flex items-center gap-2">
                <Switch
                  id="export-exclude-duplicates"
                  size="sm"
                  tone="calm"
                  checked={excludeDuplicates}
                  onChange={setExcludeDuplicates}
                  label="Exclude MD5 duplicates"
                />
                <label
                  htmlFor="export-exclude-duplicates"
                  className="text-xs font-medium text-[var(--color-text-primary)] cursor-pointer whitespace-nowrap tabular-nums"
                >
                  Exclude MD5 duplicates
                  {excludeDuplicates &&
                  skippedDuplicatesCount !== null &&
                  skippedDuplicatesCount > 0
                    ? ` (${skippedDuplicatesCount} skipped)`
                    : ""}
                </label>
              </div>

              <div className="flex items-center gap-2">
                <Switch
                  id="export-include-health-audit"
                  size="sm"
                  tone="calm"
                  checked={includeHealthAudit}
                  onChange={setIncludeHealthAudit}
                  label="Include Health & Audit sheets"
                />
                <label
                  htmlFor="export-include-health-audit"
                  className="text-xs font-medium text-[var(--color-text-primary)] cursor-pointer whitespace-nowrap"
                >
                  Include Health &amp; Audit sheets
                </label>
              </div>
            </div>
          </div>

          {/* Right: Neutral CSV Button + SINGLE Filled Ocean Teal XLSX CTA (vertically centered) */}
          <div className="flex flex-wrap items-center gap-2.5 shrink-0 self-center">
            <Button
              variant="secondary"
              size="md"
              disabled={isEmptyDatabase || downloadingFormat !== null}
              onClick={() => void handleDownload("csv")}
              leadingIcon={
                downloadingFormat === "csv" ? (
                  <Loader2 className="h-4 w-4 animate-spin" strokeWidth={1.75} />
                ) : (
                  <FileText className="h-4 w-4" strokeWidth={1.5} />
                )
              }
            >
              {downloadingFormat === "csv" ? "Exporting CSV…" : "Download Longitudinal CSV"}
            </Button>

            <Button
              variant="primary"
              size="md"
              disabled={isEmptyDatabase || downloadingFormat !== null}
              onClick={() => void handleDownload("xlsx")}
              title={
                unverifiedPendingCount > 0
                  ? `Export CPCe .xlsx (${unverifiedPendingCount} latest measurements still pending biologist review)`
                  : "Download SORCE legacy-compatible CPCe Excel workbook"
              }
              leadingIcon={
                downloadingFormat === "xlsx" ? (
                  <Loader2 className="h-4 w-4 animate-spin" strokeWidth={1.75} />
                ) : (
                  <Download className="h-4 w-4" strokeWidth={1.75} />
                )
              }
            >
              {downloadingFormat === "xlsx" ? "Generating Workbook…" : "Download CPCe .xlsx"}
            </Button>
          </div>
        </div>
      </Card>

      {/* Empty Database State */}
      {isEmptyDatabase ? (
        <Card padding="lg" className="max-w-xl mx-auto my-12 text-center space-y-4">
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]">
            <FileSpreadsheet className="h-6 w-6" strokeWidth={1.5} />
          </div>
          <div className="space-y-1.5">
            <h1 className="text-lg font-semibold text-[var(--color-text-primary)]">
              No measurements ready for export
            </h1>
            <p className="text-sm text-[var(--color-text-secondary)] max-w-md mx-auto leading-relaxed">
              Load the real SORCE demo dataset to preview the legacy-compatible CPCe Excel matrix
              and tidy CSV export, or import a dive session from the{" "}
              <strong className="text-[var(--color-text-primary)]">Import</strong> tab.
            </p>
          </div>
          <div className="flex items-center justify-center pt-1">
            <Button
              variant="secondary"
              size="md"
              disabled={demoSeedMutation.isPending}
              onClick={() => demoSeedMutation.mutate()}
              leadingIcon={
                demoSeedMutation.isPending ? (
                  <Loader2 className="h-4 w-4 animate-spin" strokeWidth={1.75} />
                ) : (
                  <Sparkles className="h-4 w-4" strokeWidth={1.5} />
                )
              }
            >
              {demoSeedMutation.isPending ? "Loading SORCE Demo Data…" : "Load SORCE Demo Data"}
            </Button>
          </div>
        </Card>
      ) : (
        /* Live Preview Card */
        <Card padding="none" className="rounded-2xl overflow-hidden">
          {/* Card Title, Accessible Icon Legend & Recessed Pill Sheet Switcher */}
          <div className="px-4 py-2 border-b border-[var(--color-border-subtle)] space-y-1.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2.5 min-w-0">
                <FileSpreadsheet
                  className="h-4 w-4 text-[var(--color-accent-text)] shrink-0"
                  strokeWidth={1.5}
                />
                <h1 className="text-[0.9375rem] font-semibold tracking-[-0.01em] text-[var(--color-text-primary)] truncate">
                  Live Preview — CPCe Result Growth Rate.xlsx
                </h1>
                {currentSheet.totalRows > 0 && (
                  <Badge tone="neutral" icon={<Table2 className="h-3 w-3" strokeWidth={1.5} />}>
                    {currentSheet.totalRows} {currentSheet.totalRows === 1 ? "row" : "rows"}
                  </Badge>
                )}

                {/* Accessible High-Contrast WCAG AA+ Icon+Label Legend */}
                <span className="inline-flex flex-wrap items-center gap-2 text-xs text-slate-300">
                  <span>— not surveyed</span>
                  <span aria-hidden="true" className="text-slate-500">·</span>
                  <span className="inline-flex items-center gap-1">
                    <span className="inline-flex items-center gap-0.5 px-1.5 py-0 rounded bg-slate-800/75 border border-slate-500/45 text-[11px] font-medium text-slate-200">
                      <Copy className="h-2.5 w-2.5 shrink-0" strokeWidth={1.75} />
                      dup
                    </span>
                    <span>MD5 excluded</span>
                  </span>
                  <span aria-hidden="true" className="text-slate-500">·</span>
                  <span className="inline-flex items-center gap-1 text-emerald-300">
                    <CheckCircle2 className="h-3.5 w-3.5 shrink-0" strokeWidth={1.75} />
                    <span>verified</span>
                  </span>
                  <span aria-hidden="true" className="text-slate-500">·</span>
                  <span className="inline-flex items-center gap-1 text-amber-300">
                    <Clock className="h-3 w-3 shrink-0" strokeWidth={1.75} />
                    <span>pending</span>
                  </span>
                  <span aria-hidden="true" className="text-slate-500">·</span>
                  <span className="inline-flex items-center gap-1 text-amber-300">
                    <AlertTriangle className="h-3 w-3 shrink-0" strokeWidth={1.75} />
                    <span>calib. dip</span>
                  </span>
                  <span aria-hidden="true" className="text-slate-500">·</span>
                  <span className="inline-flex items-center gap-1 text-rose-300">
                    <TrendingDown className="h-3 w-3 shrink-0" strokeWidth={1.75} />
                    <span>bio shrinkage</span>
                  </span>
                </span>
              </div>

              <Badge
                tone="success"
                icon={<ShieldCheck className="h-3.5 w-3.5" strokeWidth={1.75} />}
              >
                Offline Local Preview
              </Badge>
            </div>

            {/* 3 Workbook Sheet Tabs inside Recessed Pill Bar + Subtle Inline Readiness Badge */}
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="overflow-x-auto">
                <div
                  role="tablist"
                  aria-label="Workbook sheets"
                  className="inline-flex items-center gap-1 bg-[var(--color-bg-page)]/85 p-1 rounded-lg ring-1 ring-white/8"
                >
                  {SHEET_TABS.map((tab) => {
                    const isActive = activeSheet === tab.key;
                    const isDisabled = !includeHealthAudit && tab.key !== "cpce";
                    const sheetCount = sheets[tab.key].totalRows;
                    return (
                      <button
                        key={tab.key}
                        type="button"
                        role="tab"
                        aria-selected={isActive}
                        disabled={isDisabled}
                        onClick={() => setActiveSheet(tab.key)}
                        className={[
                          "tap-clean inline-flex items-center gap-1.5 rounded-md px-3 py-1 text-xs font-medium whitespace-nowrap cursor-pointer",
                          "transition-[background-color,color,box-shadow,opacity] duration-150 ease-out",
                          "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--color-accent-solid)]",
                          isActive
                            ? "bg-[var(--color-bg-elevated)] text-[var(--color-accent-text)] font-semibold ring-1 ring-inset ring-[var(--color-accent-solid)]/35"
                            : "text-[var(--color-text-secondary)] hover:text-[var(--color-text-primary)] hover:bg-white/[0.04]",
                          isDisabled ? "opacity-40 cursor-not-allowed" : "",
                        ].join(" ")}
                      >
                        <span>{tab.label}</span>
                        {!isDisabled && sheetCount > 0 && (
                          <span
                            className={`tabular-nums ${
                              isActive
                                ? "text-[var(--color-accent-text)]/80"
                                : "text-[var(--color-text-muted)]"
                            }`}
                          >
                            ({sheetCount})
                          </span>
                        )}
                        {isDisabled && (
                          <span className="text-[11px] uppercase tracking-[0.04em] text-[var(--color-text-muted)]">
                            Excluded
                          </span>
                        )}
                      </button>
                    );
                  })}
                </div>
              </div>

              {(pendingReviewSummary || reviewFilterCounts.allCount > 0) && (() => {
                const verifiedCount = pendingReviewSummary
                  ? Math.max(0, pendingReviewSummary.totalCount - pendingReviewSummary.pendingCount)
                  : reviewFilterCounts.acceptedCount;
                const pendingCount = pendingReviewSummary
                  ? pendingReviewSummary.pendingCount
                  : Math.max(0, reviewFilterCounts.allCount - reviewFilterCounts.acceptedCount);
                return (
                  <div
                    className="inline-flex items-center gap-2 rounded-full bg-[var(--color-bg-elevated)]/85 border border-[var(--color-border-subtle)] px-2.5 py-1 text-xs tabular-nums shrink-0"
                    title="Latest dive verification readiness"
                  >
                    <span className="inline-flex items-center gap-1 text-emerald-300 font-medium">
                      <CheckCircle2 className="h-3 w-3 shrink-0" strokeWidth={1.75} />
                      <span>{verifiedCount} verified</span>
                    </span>
                    <span aria-hidden="true" className="text-slate-500">·</span>
                    {pendingCount > 0 ? (
                      <span className="inline-flex items-center gap-1 text-amber-300 font-medium">
                        <Clock className="h-3 w-3 shrink-0" strokeWidth={1.75} />
                        <span>{pendingCount} pending</span>
                      </span>
                    ) : (
                      <span className="text-emerald-300 font-medium">ready to export</span>
                    )}
                  </div>
                );
              })()}
            </div>
          </div>

          {/* Separated Rounded Amber Pending-Review Banner */}
          {!acceptedOnly && pendingReviewSummary && (
            <div className="mx-3 my-1.5 rounded-lg border border-amber-400/30 bg-amber-500/10 px-3 py-1.5 flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex items-center gap-2 text-amber-200 font-medium tabular-nums">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-300" strokeWidth={1.75} />
                <span>
                  {pendingReviewSummary.pendingCount} of {pendingReviewSummary.totalCount}{" "}
                  {pendingReviewSummary.scopeLabel} pending review — exporting unverified areas
                  unless filtered.
                </span>
              </div>
              <button
                type="button"
                onClick={handleReviewNavigate}
                className="tap-clean inline-flex items-center gap-1 px-2.5 py-0.5 rounded-md bg-amber-400/25 hover:bg-amber-400/35 border border-amber-300/60 text-amber-100 font-semibold text-xs transition-[background-color,border-color,transform] duration-150 ease-out active:scale-[0.96] cursor-pointer whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--color-accent-solid)]"
              >
                <span>Review now</span>
                <ArrowRight className="h-3.5 w-3.5 shrink-0" strokeWidth={1.75} />
              </button>
            </div>
          )}

          {/* Preview Table Content */}
          {previewQuery.isLoading ? (
            <div className="p-5 space-y-2.5">
              <div className="h-8 rounded-lg bg-[var(--color-bg-elevated)] animate-pulse" />
              <div className="h-8 rounded-lg bg-[var(--color-bg-elevated)]/70 animate-pulse" />
              <div className="h-8 rounded-lg bg-[var(--color-bg-elevated)]/50 animate-pulse" />
              <div className="h-8 rounded-lg bg-[var(--color-bg-elevated)]/40 animate-pulse" />
            </div>
          ) : previewQuery.isError ? (
            <div className="p-10 text-center space-y-3">
              <div className="mx-auto flex h-10 w-10 items-center justify-center rounded-xl bg-[var(--color-status-danger-subtle)] text-[var(--color-status-danger)]">
                <AlertTriangle className="h-5 w-5" strokeWidth={1.75} />
              </div>
              <p className="text-sm font-medium text-[var(--color-text-primary)]">
                Unable to load live export preview
              </p>
              <p className="text-xs text-[var(--color-text-secondary)]">
                {previewQuery.error instanceof Error
                  ? previewQuery.error.message
                  : "Check that the backend API is reachable."}
              </p>
              <Button variant="secondary" size="sm" onClick={() => void previewQuery.refetch()}>
                Retry Preview
              </Button>
            </div>
          ) : currentSheet.rows.length === 0 || currentSheet.columns.length === 0 ? (
            <div className="p-10 text-center space-y-3">
              <Table2
                className="mx-auto h-7 w-7 text-[var(--color-text-muted)]"
                strokeWidth={1.5}
              />
              <div className="space-y-1">
                <p className="text-sm font-semibold text-[var(--color-text-primary)]">
                  No rows match the active export filters
                </p>
                <p className="text-xs text-[var(--color-text-muted)]">
                  {acceptedOnly
                    ? "No measurements are marked as accepted yet. Disable 'Accepted only' to preview pending rows."
                    : "Select a different nursery or import a dive session to populate this sheet."}
                </p>
              </div>
              {acceptedOnly && (
                <div className="pt-1">
                  <Button variant="secondary" size="sm" onClick={() => setAcceptedOnly(false)}>
                    Include Pending Measurements
                  </Button>
                </div>
              )}
            </div>
          ) : (
            <div className="overflow-x-auto max-h-[590px] overscroll-contain">
              <table className="table-fixed min-w-full border-collapse text-[0.8125rem]">
                <colgroup>
                  {currentSheet.columns.map((col, idx) => (
                    <col key={col} style={{ width: columnWidthPx(col, idx, activeSheet) }} />
                  ))}
                </colgroup>

                <thead className="sticky top-0 z-20 bg-[var(--color-bg-elevated)] border-y border-[var(--color-border-subtle)]">
                  <tr className="h-8 divide-x divide-white/[0.05]">
                    {currentSheet.columns.map((col, colIdx) => {
                      const isDateCol = isDateColumnHeader(col);
                      const isLastDate = isDateCol && col === lastDateCol;
                      const numeric = isNumericColumn(col, currentSheet.rows);
                      const lower = col.toLowerCase();
                      const isStatusCol = lower === "status" || lower === "review_status";
                      const isFirst = colIdx === 0;
                      const alignCls =
                        isDateCol || (numeric && !isStatusCol)
                          ? "text-right"
                          : isStatusCol
                            ? "text-center"
                            : "text-left";
                      return (
                        <th
                          key={col}
                          scope="col"
                          className={[
                            "py-0 whitespace-nowrap truncate",
                            isFirst ? "px-2.5" : isLastDate ? "pl-3.5 pr-5" : "px-3.5",
                            isDateCol
                              ? "tabular-nums text-slate-200 font-semibold text-xs tracking-wide"
                              : "text-xs font-semibold text-slate-200 tracking-wide",
                            alignCls,
                            isFirst
                              ? "sticky left-0 z-30 bg-[var(--color-bg-elevated)] border-r border-white/15"
                              : "",
                          ].join(" ")}
                        >
                          {formatColumnHeader(col)}
                        </th>
                      );
                    })}
                  </tr>
                </thead>

                <tbody className="divide-y divide-[var(--color-border-subtle)]/55">
                  {currentSheet.rows.map((row, rowIdx) => {
                    const rowCode = String(
                      row.slot_code ?? row.coral_code ?? row.Code ?? row.code ?? ""
                    ).toUpperCase();
                    const rowCellMeta =
                      row.cell_meta && typeof row.cell_meta === "object"
                        ? (row.cell_meta as Record<string, CellMetaEntry>)
                        : undefined;

                    return (
                      <tr
                        key={rowIdx}
                        className="group h-[34px] divide-x divide-white/[0.05] odd:bg-white/[0.02] hover:bg-[var(--color-bg-hover)]/45 transition-colors duration-100"
                      >
                        {currentSheet.columns.map((col, colIdx) => {
                          const val = row[col];
                          const lower = col.toLowerCase();
                          const numeric = isNumericColumn(col, currentSheet.rows);
                          const isDateCol = isDateColumnHeader(col);
                          const isStatusCol = lower === "status" || lower === "review_status";
                          const isGrowthCol =
                            lower.includes("growth") ||
                            lower.includes("delta") ||
                            lower === "net_growth_pct";
                          const isCycleCol = lower === "replant_cycle" || lower === "cycle";
                          const isFirst = colIdx === 0;
                          const stickyFirstCls = isFirst
                            ? "sticky left-0 z-10 bg-[var(--color-bg-surface)] group-odd:bg-[#122234] group-hover:bg-[var(--color-bg-hover)] border-r border-white/15"
                            : "";

                          const cellMeta: CellMetaEntry | undefined = isDateCol
                            ? rowCellMeta?.[col] ??
                              fallbackCellMetaMap.get(`${rowCode}__${col}`) ??
                              fallbackCellMetaMap.get(`${rowCode}__${col.toUpperCase()}`)
                            : undefined;

                          let isAnomalyCell = false;
                          let anomalyKind: "calibration" | "bio_risk" = "calibration";
                          let anomalyTooltip: string | undefined;
                          if (
                            activeSheet === "cpce" &&
                            isDateCol &&
                            val !== null &&
                            val !== undefined
                          ) {
                            const matched =
                              anomalyByCell.get(`${rowCode}__${col}`) ??
                              anomalyByCell.get(`${rowCode}__${col.toUpperCase()}`);
                            if (matched) {
                              isAnomalyCell = true;
                              const typeLower = matched.type.toLowerCase();
                              anomalyKind =
                                typeLower === "shrinkage_alert" ||
                                typeLower === "bleaching_spike" ||
                                typeLower === "disease_spike"
                                  ? "bio_risk"
                                  : "calibration";
                              anomalyTooltip = formatAnomalyTooltip(matched);
                            } else {
                              const dateIdx = dateColumns.indexOf(col);
                              if (dateIdx > 0) {
                                const prevVal = parseNumericValue(row[dateColumns[dateIdx - 1]]);
                                const currVal = parseNumericValue(val);
                                if (prevVal !== null && prevVal > 0 && currVal !== null) {
                                  const pctChange = ((currVal - prevVal) / prevVal) * 100;
                                  if (pctChange <= -18) {
                                    isAnomalyCell = true;
                                    anomalyKind = "calibration";
                                    anomalyTooltip = `${formatDateShort(col)} calibration dip (${rowCode}): −${Math.abs(pctChange).toFixed(1)}% vs expected trend (${prevVal.toFixed(2)} → ${currVal.toFixed(2)} cm²)`;
                                  }
                                }
                              }
                            }
                          }

                          if (isStatusCol && typeof val === "string" && val.trim() !== "") {
                            return (
                              <td
                                key={col}
                                className={`px-3.5 py-0 text-center whitespace-nowrap ${stickyFirstCls}`}
                              >
                                {renderStatusBadge(val)}
                              </td>
                            );
                          }

                          if (isCycleCol && (typeof val === "number" || typeof val === "string")) {
                            const cycleLabel = String(val).toLowerCase().startsWith("cycle")
                              ? String(val)
                              : `Cycle ${val}`;
                            return (
                              <td
                                key={col}
                                className={`px-3.5 py-0 text-left text-[var(--color-text-secondary)] whitespace-nowrap tabular-nums ${stickyFirstCls}`}
                              >
                                {cycleLabel}
                              </td>
                            );
                          }

                          if (isGrowthCol) {
                            if (val === null || val === undefined || val === "") {
                              return (
                                <td
                                  key={col}
                                  className={`px-3.5 py-0 text-right text-[var(--color-text-muted)] whitespace-nowrap tabular-nums ${stickyFirstCls}`}
                                >
                                  —
                                </td>
                              );
                            }
                            const num = parseNumericValue(val);
                            const formatted =
                              typeof val === "number"
                                ? `${val > 0 ? "+" : "−"}${Math.abs(val).toFixed(1)}%`
                                : String(val);
                            const colorCls =
                              num === null
                                ? "text-[var(--color-text-secondary)]"
                                : num > 0
                                  ? "text-[var(--color-status-success)]"
                                  : num < 0
                                    ? "text-[var(--color-status-danger)]"
                                    : "text-[var(--color-text-secondary)]";
                            return (
                              <td
                                key={col}
                                className={`px-3.5 py-0 text-right font-semibold whitespace-nowrap tabular-nums ${colorCls} ${stickyFirstCls}`}
                              >
                                {formatted}
                              </td>
                            );
                          }

                          // Date Area Cell — crisp Clock (pending), Emerald Check (verified latest dive),
                          // exact decimal-aligned anomaly pills (-mr-2 matching pr-2), dup pill, or — not surveyed
                          if (isDateCol) {
                            const isLastDate = col === lastDateCol;
                            const datePadCls = isLastDate ? "pl-3.5 pr-5" : "px-3.5";
                            const num = parseNumericValue(val);
                            const isDuplicateCell =
                              num === null && cellMeta?.status === "duplicate";
                            const isPendingReview =
                              num !== null &&
                              !isAnomalyCell &&
                              cellMeta?.review_status === "pending";
                            const isVerifiedLatest =
                              isLastDate &&
                              num !== null &&
                              !isAnomalyCell &&
                              cellMeta?.review_status === "accepted";

                            if (num === null) {
                              if (isDuplicateCell) {
                                return (
                                  <td
                                    key={col}
                                    title={
                                      cellMeta?.duplicate_of
                                        ? `MD5 duplicate of ${cellMeta.duplicate_of} excluded from export`
                                        : `MD5 duplicate photo excluded (${col} · ${rowCode})`
                                    }
                                    className={`${datePadCls} py-0 text-right whitespace-nowrap ${stickyFirstCls}`}
                                  >
                                    <span className="inline-flex items-center gap-1 h-5 px-1.5 rounded bg-slate-800/75 border border-slate-500/45 text-[11px] font-medium text-slate-200">
                                      <Copy className="h-2.5 w-2.5 shrink-0" strokeWidth={1.75} />
                                      <span>dup</span>
                                    </span>
                                  </td>
                                );
                              }

                              return (
                                <td
                                  key={col}
                                  title={`Not surveyed (${col} · ${rowCode})`}
                                  className={`${datePadCls} py-0 text-right text-[var(--color-text-muted)] whitespace-nowrap tabular-nums ${stickyFirstCls}`}
                                >
                                  —
                                </td>
                              );
                            }

                            return (
                              <td
                                key={col}
                                title={
                                  anomalyTooltip ??
                                  (isPendingReview
                                    ? "Pending biologist review"
                                    : isVerifiedLatest
                                      ? "Verified by biologist"
                                      : undefined)
                                }
                                className={`${datePadCls} py-0 text-right whitespace-nowrap tabular-nums ${stickyFirstCls}`}
                              >
                                {isAnomalyCell ? (
                                  anomalyKind === "bio_risk" ? (
                                    <span className="inline-flex items-center gap-1 pl-1.5 pr-1.5 py-0.5 -mr-[7px] leading-none rounded-md bg-rose-500/15 border border-rose-400/40 text-rose-200 font-medium tabular-nums">
                                      <TrendingDown
                                        className="h-3 w-3 shrink-0 text-rose-300"
                                        strokeWidth={1.75}
                                        aria-label="Biological shrinkage anomaly"
                                      />
                                      <span>{num.toFixed(2)}</span>
                                    </span>
                                  ) : (
                                    <span className="inline-flex items-center gap-1 pl-1.5 pr-1.5 py-0.5 -mr-[7px] leading-none rounded-md bg-[var(--color-status-warning)]/15 border border-[var(--color-status-warning)]/35 text-[var(--color-status-warning)] font-medium tabular-nums">
                                      <AlertTriangle
                                        className="h-3 w-3 shrink-0"
                                        strokeWidth={1.75}
                                        aria-label="Calibration dip anomaly"
                                      />
                                      <span>{num.toFixed(2)}</span>
                                    </span>
                                  )
                                ) : isPendingReview ? (
                                  <span className="inline-flex items-center justify-end gap-1.5 text-[var(--color-text-primary)]">
                                    <Clock
                                      className="h-3 w-3 text-amber-300/60 shrink-0"
                                      strokeWidth={1.75}
                                      aria-label="Pending biologist review"
                                    />
                                    <span>{num.toFixed(2)}</span>
                                  </span>
                                ) : isVerifiedLatest ? (
                                  <span className="inline-flex items-center justify-end gap-1.5 text-[var(--color-text-primary)]">
                                    <CheckCircle2
                                      className="h-3.5 w-3.5 text-emerald-400/90 shrink-0"
                                      strokeWidth={1.75}
                                      aria-label="Verified by biologist"
                                    />
                                    <span>{num.toFixed(2)}</span>
                                  </span>
                                ) : (
                                  <span className="text-[var(--color-text-primary)]">
                                    {num.toFixed(2)}
                                  </span>
                                )}
                              </td>
                            );
                          }

                          if (Array.isArray(val)) {
                            return (
                              <td
                                key={col}
                                className={`px-3.5 py-0 text-left whitespace-nowrap truncate ${stickyFirstCls}`}
                              >
                                <div className="inline-flex items-center gap-1">
                                  {val.length === 0 ? (
                                    <span className="text-[var(--color-text-muted)]">—</span>
                                  ) : (
                                    val.map((entry, idx) => (
                                      <Badge key={idx} tone="neutral" className="py-0.5 leading-none">
                                        {String(entry).replace(/_/g, " ")}
                                      </Badge>
                                    ))
                                  )}
                                </div>
                              </td>
                            );
                          }

                          const displayVal =
                            val === null || val === undefined || val === ""
                              ? "—"
                              : typeof val === "number"
                                ? Number.isInteger(val)
                                  ? String(val)
                                  : val.toFixed(2)
                                : typeof val === "boolean"
                                  ? val
                                    ? "Yes"
                                    : "No"
                                  : String(val);

                          const isCodeCol =
                            lower === "code" || lower === "slot_code" || lower === "coral_code";

                          return (
                            <td
                              key={col}
                              title={displayVal !== "—" ? displayVal : undefined}
                              className={[
                                "px-3.5 py-0 whitespace-nowrap truncate",
                                numeric ? "text-right tabular-nums" : "text-left",
                                isCodeCol
                                  ? "font-semibold text-[var(--color-text-primary)] tabular-nums"
                                  : displayVal === "—"
                                    ? "text-[var(--color-text-muted)]"
                                    : "text-[var(--color-text-secondary)]",
                                stickyFirstCls,
                              ].join(" ")}
                            >
                              {displayVal}
                            </td>
                          );
                        })}
                      </tr>
                    );
                  })}
                </tbody>

                {/* Sheet 1 Nursery Mean (surveyed) Footer Row — muted n=<count> left of EVERY date column mean */}
                {activeSheet === "cpce" && nurseryMeanStats && (
                  <tfoot className="sticky bottom-0 z-20 bg-[var(--color-bg-elevated)]/95 border-t border-[var(--color-accent-solid)]/30 font-semibold tabular-nums">
                    <tr className="h-8 divide-x divide-white/[0.05]">
                      {currentSheet.columns.map((col, colIdx) => {
                        const lower = col.toLowerCase();
                        const isDate = isDateColumnHeader(col);
                        const isStatus = lower === "status" || lower === "review_status";
                        const isGrowth =
                          lower.includes("growth") ||
                          lower.includes("delta") ||
                          lower === "net_growth_pct";

                        if (colIdx === 0) {
                          return (
                            <td
                              key={col}
                              title="Nursery Mean (surveyed corals per dive date)"
                              className="sticky left-0 z-30 bg-[var(--color-bg-elevated)] border-r border-white/15 px-2.5 py-0 text-left text-xs font-semibold text-[var(--color-text-secondary)] whitespace-nowrap"
                            >
                              Mean
                            </td>
                          );
                        }

                        if (isDate) {
                          const isLastDate = col === lastDateCol;
                          const stat = nurseryMeanStats[col];
                          const isPartialCoverage =
                            stat != null && stat.count > 0 && stat.count < currentSheet.rows.length;
                          const missingCount = stat ? Math.max(0, currentSheet.rows.length - stat.count) : 0;
                          const dupOnCol = excludeDuplicates
                            ? (duplicatesByDate.get(col) ?? duplicatesByDate.get(col.toUpperCase()) ?? 0)
                            : 0;
                          const notSurveyedOnCol = Math.max(0, missingCount - dupOnCol);
                          const partialBreakdown =
                            dupOnCol > 0 && notSurveyedOnCol > 0
                              ? `${dupOnCol} MD5 dups + ${notSurveyedOnCol} not surveyed`
                              : dupOnCol > 0
                                ? `${dupOnCol} MD5 ${dupOnCol === 1 ? "dup" : "dups"} withheld`
                                : `${missingCount} not surveyed`;

                          return (
                            <td
                              key={col}
                              title={
                                stat && stat.mean !== null
                                  ? isPartialCoverage
                                    ? `Mean across ${stat.count} of ${currentSheet.rows.length} corals (${partialBreakdown})`
                                    : `Mean across all ${stat.count} surveyed corals on ${col}`
                                  : undefined
                              }
                              className={`${isLastDate ? "pl-3.5 pr-5" : "px-3.5"} py-0 text-right text-[var(--color-text-primary)] whitespace-nowrap tabular-nums`}
                            >
                              {stat && stat.mean !== null ? (
                                <span className="inline-flex items-center justify-end">
                                  {isPartialCoverage ? (
                                    <span className="mr-1.5 inline-flex items-center gap-1 text-xs font-normal text-slate-300 tabular-nums">
                                      <Info
                                        className="h-3.5 w-3.5 text-slate-400 shrink-0"
                                        strokeWidth={1.75}
                                        aria-hidden="true"
                                      />
                                      <span>n={stat.count} partial</span>
                                    </span>
                                  ) : (
                                    <span className="mr-1.5 text-xs font-normal text-slate-300 tabular-nums">
                                      n={stat.count}
                                    </span>
                                  )}
                                  <span>{stat.mean.toFixed(2)}</span>
                                </span>
                              ) : (
                                <span className="text-[var(--color-text-muted)]">—</span>
                              )}
                            </td>
                          );
                        }

                        if (isGrowth) {
                          const stat = nurseryMeanStats[col];
                          const meanVal = stat?.mean ?? null;
                          return (
                            <td
                              key={col}
                              className={`px-3.5 py-0 text-right whitespace-nowrap tabular-nums ${
                                meanVal === null
                                  ? "text-[var(--color-text-muted)]"
                                  : meanVal >= 0
                                    ? "text-[var(--color-status-success)]"
                                    : "text-[var(--color-status-danger)]"
                              }`}
                            >
                              {meanVal !== null
                                ? `${meanVal > 0 ? "+" : "−"}${Math.abs(meanVal).toFixed(1)}%`
                                : "—"}
                            </td>
                          );
                        }

                        if (isStatus) {
                          return (
                            <td
                              key={col}
                              className="px-3.5 py-0 text-center text-xs text-[var(--color-text-muted)] whitespace-nowrap"
                            >
                              Mean (cm²)
                            </td>
                          );
                        }

                        return (
                          <td
                            key={col}
                            className="px-3.5 py-0 text-left text-xs text-[var(--color-text-muted)] whitespace-nowrap"
                          >
                            —
                          </td>
                        );
                      })}
                    </tr>
                  </tfoot>
                )}
              </table>
            </div>
          )}

          {/* Compact Export Summary Metadata Strip */}
          {currentSheet.rows.length > 0 && (
            <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-1.5 border-t border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)]/40 text-xs text-[var(--color-text-muted)] tabular-nums">
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                <span>
                  <strong className="text-[var(--color-text-secondary)]">
                    {sheets.cpce.totalRows}
                  </strong>{" "}
                  coral tracks
                </span>
                <span aria-hidden="true">·</span>
                <span>
                  <strong className="text-[var(--color-text-secondary)]">
                    {activeSheetCount}
                  </strong>{" "}
                  workbook {activeSheetCount === 1 ? "sheet" : "sheets"} (
                  {includeHealthAudit
                    ? "CPCe Matrix, Health & Audit, Growth Summary"
                    : "CPCe Matrix only"}
                  )
                </span>
                {excludeDuplicates && skippedDuplicatesCount !== null && (
                  <>
                    <span aria-hidden="true">·</span>
                    <span>
                      <strong className="text-[var(--color-text-secondary)]">
                        {skippedDuplicatesCount}
                      </strong>{" "}
                      MD5 {skippedDuplicatesCount === 1 ? "duplicate" : "duplicates"} excluded
                    </span>
                    <span aria-hidden="true">·</span>
                    <span className="text-[var(--color-text-secondary)]">
                      dup = MD5 duplicate of earlier dive, withheld
                    </span>
                  </>
                )}
              </div>
              <span className="text-[var(--color-text-secondary)] font-medium">
                {acceptedOnly ? "Verified rows only" : "All review statuses included"}
              </span>
            </div>
          )}
        </Card>
      )}

      {/* Footer Compatibility Note */}
      <footer className="flex items-center justify-center gap-2 pt-0.5 pb-1 text-xs text-[var(--color-text-muted)] text-center">
        <ShieldCheck
          className="h-3.5 w-3.5 text-[var(--color-text-muted)] shrink-0"
          strokeWidth={1.5}
        />
        <span>
          100% compatible with SORCE legacy CPCe Excel format · Round-trip verified offline
        </span>
      </footer>

      <ToastStack items={toasts} onDismiss={dismissToast} />
    </main>
  );
}
