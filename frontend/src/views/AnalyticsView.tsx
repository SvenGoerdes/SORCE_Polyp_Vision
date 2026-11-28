import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  BarChart3,
  Calendar,
  CheckCircle2,
  ChevronDown,
  Database,
  HeartPulse,
  Layers,
  Loader2,
  Sparkles,
  TrendingDown,
  TrendingUp,
} from "lucide-react";
import {
  generateDiveBrief,
  getAnalyticsOverview,
  listMeasurements,
  listNurseries,
  listNurserySlots,
  seedDemoData,
} from "../lib/api";
import { formatDateShort } from "../lib/format";
import { GrowthCurveChart } from "../components/analytics/GrowthCurveChart";
import { DiveBriefCard } from "../components/analytics/DiveBriefCard";
import { SurvivalMatrix } from "../components/analytics/SurvivalMatrix";
import { ReplantModal } from "../components/analytics/ReplantModal";
import { Badge } from "../components/ui/Badge";
import { Button } from "../components/ui/Button";
import { Card } from "../components/ui/Card";
import { Switch } from "../components/ui/Switch";
import { ToastStack, type ToastItem, type ToastTone } from "../components/ui/Toast";

export interface AnalyticsViewProps {
  nurseryId: number | null;
  onSelectNursery: (id: number | null) => void;
  onJumpToMeasurement: (measurementId: number) => void;
}

function shortAnomalyCategory(raw: string): string {
  switch (raw.toLowerCase()) {
    case "calibration_dip":
      return "calibration dip";
    case "shrinkage_alert":
      return "shrinkage";
    case "bleaching_spike":
      return "bleaching";
    case "disease_spike":
      return "disease";
    default:
      return raw.replace(/_/g, " ").toLowerCase();
  }
}

export function AnalyticsView({
  nurseryId,
  onSelectNursery,
  onJumpToMeasurement,
}: AnalyticsViewProps) {
  const queryClient = useQueryClient();
  const hasAutoSelectedRef = useRef(false);

  const [selectedSpecies, setSelectedSpecies] = useState<string>("");
  const [knownSpecies, setKnownSpecies] = useState<string[]>([]);
  const [includeDuplicates, setIncludeDuplicates] = useState(false);
  const [replantModalOpen, setReplantModalOpen] = useState(false);
  const [replantSlotId, setReplantSlotId] = useState<number | null>(null);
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
    setSelectedSpecies("");
    setKnownSpecies([]);
  }, [nurseryId]);

  const overviewQuery = useQuery({
    queryKey: ["analytics-overview", nurseryId, selectedSpecies, includeDuplicates],
    queryFn: () =>
      getAnalyticsOverview({
        nursery_id: nurseryId ?? undefined,
        species: selectedSpecies || undefined,
        include_duplicates: includeDuplicates,
      }),
    enabled: nurseries.length > 0 || !nurseriesQuery.isLoading,
  });

  const overview = overviewQuery.data;

  useEffect(() => {
    if (!overview?.series) return;
    const discovered = overview.series
      .map((s) => s.species?.trim())
      .filter((sp): sp is string => Boolean(sp));
    if (discovered.length === 0) return;
    setKnownSpecies((prev) => {
      const merged = new Set([...prev, ...discovered]);
      const sorted = Array.from(merged).sort((a, b) => a.localeCompare(b));
      if (sorted.length === prev.length && sorted.every((v, i) => v === prev[i])) {
        return prev;
      }
      return sorted;
    });
  }, [overview?.series]);

  const effectiveNurseryId = nurseryId ?? nurseries[0]?.id ?? null;

  const slotsQuery = useQuery({
    queryKey: ["nursery-slots", effectiveNurseryId],
    queryFn: () => listNurserySlots(effectiveNurseryId!),
    enabled: effectiveNurseryId != null,
  });

  // Reuses AppShell's cached measurements query for exact excluded MD5 duplicate transparency
  const measurementsQuery = useQuery({
    queryKey: ["measurements", nurseryId],
    queryFn: () => listMeasurements({ nursery_id: nurseryId ?? undefined }),
    enabled: nurseries.length > 0,
  });

  const excludedDupCount = useMemo(() => {
    if (includeDuplicates) return 0;
    const list = measurementsQuery.data ?? [];
    return list.filter((m) => m.is_duplicate).length;
  }, [includeDuplicates, measurementsQuery.data]);

  const hasData = nurseries.length > 0 && (overview?.kpis.total_measurements ?? 0) > 0;

  const briefQuery = useQuery({
    queryKey: ["dive-brief", nurseryId],
    queryFn: () => generateDiveBrief(nurseryId ?? undefined),
    enabled: hasData,
    staleTime: 60_000,
  });

  const refreshBriefMutation = useMutation({
    mutationFn: () => generateDiveBrief(nurseryId ?? undefined),
    onSuccess: (data) => {
      queryClient.setQueryData(["dive-brief", nurseryId], data);
      pushToast(
        "success",
        "Offline dive brief updated",
        `${data.action_items.length} prioritized actions synthesized locally.`
      );
    },
    onError: (err) => {
      pushToast(
        "danger",
        "Failed to refresh dive brief",
        err instanceof Error ? err.message : String(err)
      );
    },
  });

  const demoSeedMutation = useMutation({
    mutationFn: () => seedDemoData(false),
    onSuccess: (res) => {
      void queryClient.invalidateQueries({ queryKey: ["nurseries"] });
      void queryClient.invalidateQueries({ queryKey: ["analytics-overview"] });
      void queryClient.invalidateQueries({ queryKey: ["measurements"] });
      void queryClient.invalidateQueries({ queryKey: ["nursery-slots"] });
      void queryClient.invalidateQueries({ queryKey: ["export-preview"] });
      onSelectNursery(res.nursery_id);
      pushToast(
        "success",
        "SORCE demo nursery loaded",
        `${res.enrolled_corals} corals across ${res.sessions_seeded} longitudinal sessions ready.`
      );
    },
    onError: (err) => {
      pushToast(
        "danger",
        "Failed to seed demo dataset",
        err instanceof Error ? err.message : String(err)
      );
    },
  });

  const dateRangeLabel = useMemo(() => {
    const dates = overview?.dates ?? [];
    if (dates.length === 0) return "No dives yet";
    const sorted = [...dates].sort();
    if (sorted.length === 1) return formatDateShort(sorted[0]);
    return `${formatDateShort(sorted[0])} – ${formatDateShort(sorted[sorted.length - 1])}`;
  }, [overview?.dates]);

  const alertMetrics = useMemo(() => {
    const bioAlerts = overview?.kpis.health_alerts ?? 0;
    const anomalies = overview?.anomalies ?? [];
    const totalFlags = bioAlerts + anomalies.length;

    if (totalFlags === 0) {
      return {
        totalFlags: 0,
        subtext: "No health or calibration flags",
      };
    }

    const parts: string[] = [];
    if (bioAlerts > 0) {
      parts.push(`${bioAlerts} health ${bioAlerts === 1 ? "flag" : "flags"}`);
    }

    const anomalyCounts = new Map<string, number>();
    for (const a of anomalies) {
      const cat = shortAnomalyCategory(a.type);
      anomalyCounts.set(cat, (anomalyCounts.get(cat) ?? 0) + 1);
    }
    for (const [cat, cnt] of anomalyCounts.entries()) {
      parts.push(`${cnt} ${cat}`);
    }

    return {
      totalFlags,
      subtext: parts.slice(0, 3).join(" · "),
    };
  }, [overview?.kpis.health_alerts, overview?.anomalies]);

  const bioAnomalies = useMemo(() => {
    return (overview?.anomalies ?? []).filter((a) => {
      const t = a.type.toLowerCase();
      return (
        t === "shrinkage_alert" ||
        t === "bio_shrinkage" ||
        t === "bleaching_spike" ||
        t === "disease_spike"
      );
    });
  }, [overview?.anomalies]);

  const bioAnomalyCount = bioAnomalies.length;
  const bioAnomalySlotList = useMemo(() => {
    return Array.from(new Set(bioAnomalies.map((a) => a.slot_code))).slice(0, 2).join(", ");
  }, [bioAnomalies]);

  const isChdbEngine = useMemo(() => {
    const eng = (overview?.engine ?? "").toLowerCase();
    return eng.includes("chdb") || eng.includes("clickhouse");
  }, [overview?.engine]);

  const isEmptyDatabase =
    !nurseriesQuery.isLoading &&
    !overviewQuery.isLoading &&
    (nurseries.length === 0 ||
      (overview != null &&
        overview.kpis.total_measurements === 0 &&
        overview.survival_matrix.length === 0 &&
        !selectedSpecies));

  const kpis = overview?.kpis;
  const reviewPct =
    kpis && kpis.total_measurements > 0
      ? Math.round((kpis.reviewed_count / kpis.total_measurements) * 100)
      : 0;

  return (
    <main className="mx-auto max-w-[1600px] px-4 lg:px-6 pt-2 pb-3 space-y-2.5 animate-enter-soft">
      {/* Compact Top Filter & Engine Bar with Custom Lucide Select Chevrons */}
      <Card padding="none" className="rounded-xl px-3.5 py-1.5">
        <div className="flex flex-wrap items-center justify-between gap-2.5">
          <div className="flex flex-wrap items-center gap-2.5">
            {/* Nursery Selector */}
            <label className="flex items-center gap-2 text-xs font-medium text-[var(--color-text-secondary)]">
              <span className="whitespace-nowrap">Nursery:</span>
              <div className="relative">
                <select
                  aria-label="Filter by nursery"
                  value={nurseryId ?? ""}
                  onChange={(e) => {
                    const raw = e.target.value;
                    onSelectNursery(raw === "" ? null : Number(raw));
                  }}
                  disabled={nurseries.length === 0}
                  className="field-input appearance-none rounded-lg pl-2.5 pr-9 py-1 text-base sm:text-sm min-h-8 min-w-[205px] cursor-pointer"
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

            {/* Species Selector */}
            <label className="flex items-center gap-2 text-xs font-medium text-[var(--color-text-secondary)]">
              <span className="whitespace-nowrap">Species:</span>
              <div className="relative">
                <select
                  aria-label="Filter by species"
                  value={selectedSpecies}
                  onChange={(e) => setSelectedSpecies(e.target.value)}
                  disabled={knownSpecies.length === 0}
                  className="field-input appearance-none rounded-lg pl-2.5 pr-9 py-1 text-base sm:text-sm min-h-8 min-w-[148px] cursor-pointer"
                >
                  <option value="">All Species</option>
                  {knownSpecies.map((sp) => (
                    <option key={sp} value={sp}>
                      {sp}
                    </option>
                  ))}
                </select>
                <ChevronDown
                  strokeWidth={1.5}
                  className="pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2 h-4 w-4 text-[var(--color-text-secondary)]"
                />
              </div>
            </label>

            {/* Observed Date Span Pill */}
            <div className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--color-bg-elevated)] border border-[var(--color-border-subtle)] px-2.5 py-1 min-h-8 text-xs font-medium text-[var(--color-text-secondary)] tabular-nums">
              <Calendar
                className="h-3.5 w-3.5 text-[var(--color-text-muted)] shrink-0"
                strokeWidth={1.5}
              />
              <span>{dateRangeLabel}</span>
            </div>

            {/* Include Duplicates Toggle */}
            <div className="inline-flex items-center gap-2 pl-1">
              <Switch
                id="analytics-include-duplicates"
                size="sm"
                checked={includeDuplicates}
                onChange={setIncludeDuplicates}
                label="Include MD5 duplicate photos"
              />
              <label
                htmlFor="analytics-include-duplicates"
                className="text-xs font-medium text-[var(--color-text-secondary)] cursor-pointer whitespace-nowrap"
              >
                Include Duplicates
              </label>
            </div>
          </div>

          {/* ClickHouse chDB / SQLite Neutral-Teal Tech Engine Badge (NOT warning amber) */}
          <Badge
            tone="neutral"
            icon={
              <Database
                className={`h-3.5 w-3.5 ${
                  isChdbEngine
                    ? "text-[var(--color-accent-text)]"
                    : "text-[var(--color-text-muted)]"
                }`}
                strokeWidth={1.75}
              />
            }
          >
            {isChdbEngine
              ? "ClickHouse chDB · Embedded Offline SQL"
              : "SQLite Fallback · Embedded Offline SQL"}
          </Badge>
        </div>
      </Card>

      {/* Empty State when DB has no nurseries yet */}
      {isEmptyDatabase ? (
        <Card padding="lg" className="max-w-xl mx-auto my-12 text-center space-y-4">
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]">
            <BarChart3 className="h-6 w-6" strokeWidth={1.5} />
          </div>
          <div className="space-y-1.5">
            <h1 className="text-lg font-semibold text-[var(--color-text-primary)]">
              No longitudinal nursery data yet
            </h1>
            <p className="text-sm text-[var(--color-text-secondary)] max-w-md mx-auto leading-relaxed">
              Load the real SORCE Lombok demo dataset to explore ClickHouse chDB growth curves,
              replant cycle tracking, and offline Qwen3-4B dive briefings — or switch to the{" "}
              <strong className="text-[var(--color-text-primary)]">Import</strong> tab above to scan
              a dive folder.
            </p>
          </div>
          <div className="flex items-center justify-center pt-1">
            <Button
              variant="primary"
              size="md"
              disabled={demoSeedMutation.isPending}
              onClick={() => demoSeedMutation.mutate()}
              leadingIcon={
                demoSeedMutation.isPending ? (
                  <Loader2 className="h-4 w-4 animate-spin" strokeWidth={1.75} />
                ) : (
                  <Sparkles className="h-4 w-4" strokeWidth={1.75} />
                )
              }
            >
              {demoSeedMutation.isPending ? "Loading SORCE Demo Data…" : "Load SORCE Demo Data"}
            </Button>
          </div>
        </Card>
      ) : overviewQuery.isError && !overview ? (
        <Card padding="lg" className="max-w-xl mx-auto my-12 text-center space-y-3">
          <div className="mx-auto flex h-11 w-11 items-center justify-center rounded-xl bg-[var(--color-status-danger-subtle)] text-[var(--color-status-danger)]">
            <AlertTriangle className="h-5 w-5" strokeWidth={1.75} />
          </div>
          <h1 className="text-base font-semibold text-[var(--color-text-primary)]">
            Unable to load analytics overview
          </h1>
          <p className="text-sm text-[var(--color-text-secondary)]">
            {overviewQuery.error instanceof Error
              ? overviewQuery.error.message
              : "Check that the local Polyp Vision backend is running."}
          </p>
          <div className="pt-1">
            <Button variant="secondary" size="sm" onClick={() => void overviewQuery.refetch()}>
              Retry Query
            </Button>
          </div>
        </Card>
      ) : (
        <>
          {/* Row 1 — 5 Compact Uniform KPI Cards (py-2 px-3) */}
          <section
            aria-label="Key nursery performance indicators"
            className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2.5"
          >
            {/* KPI 1: Active Fragments */}
            <Card padding="none" className="rounded-xl py-2 px-3 space-y-0.5">
              <div className="flex items-center justify-between gap-2 text-xs font-medium text-[var(--color-text-secondary)]">
                <span>Active Fragments</span>
                <Layers className="h-3.5 w-3.5 text-[var(--color-text-muted)]" strokeWidth={1.5} />
              </div>
              {overviewQuery.isLoading && !kpis ? (
                <div className="h-7 w-20 rounded-md bg-[var(--color-bg-elevated)] animate-pulse" />
              ) : (
                <div className="text-2xl font-bold leading-tight tracking-[-0.02em] text-[var(--color-text-primary)] tabular-nums">
                  {kpis?.active_fragments ?? 0}
                </div>
              )}
              <p className="text-xs text-[var(--color-text-muted)] tabular-nums">
                {overview?.series.length ?? 0} longitudinal tracks
              </p>
            </Card>

            {/* KPI 2: Survival Rate */}
            <Card padding="none" className="rounded-xl py-2 px-3 space-y-0.5">
              <div className="flex items-center justify-between gap-2 text-xs font-medium text-[var(--color-text-secondary)]">
                <span>Survival Rate</span>
                <HeartPulse
                  className={`h-3.5 w-3.5 ${
                    (kpis?.survival_pct ?? 100) >= 85
                      ? "text-[var(--color-status-success)]"
                      : (kpis?.survival_pct ?? 100) >= 65
                        ? "text-[var(--color-status-warning)]"
                        : "text-[var(--color-status-danger)]"
                  }`}
                  strokeWidth={1.5}
                />
              </div>
              {overviewQuery.isLoading && !kpis ? (
                <div className="h-7 w-24 rounded-md bg-[var(--color-bg-elevated)] animate-pulse" />
              ) : (
                <div className="text-2xl font-bold leading-tight tracking-[-0.02em] text-[var(--color-text-primary)] tabular-nums">
                  {(kpis?.survival_pct ?? 0).toFixed(1)}%
                  {bioAnomalyCount > 0 && (
                    <sup
                      className="text-amber-300 text-sm ml-0.5 font-semibold"
                      title={`Excludes ${bioAnomalyCount} unconfirmed replant/shrinkage slot (${bioAnomalySlotList})`}
                    >
                      *
                    </sup>
                  )}
                </div>
              )}
              <div className="flex items-center gap-1.5 text-xs">
                {bioAnomalyCount > 0 ? (
                  <>
                    <AlertTriangle
                      className="h-3 w-3 text-amber-300 shrink-0"
                      strokeWidth={1.75}
                    />
                    <span className="text-amber-300 font-medium tabular-nums truncate">
                      {kpis && kpis.active_fragments > 0
                        ? `${Math.max(0, kpis.active_fragments - bioAnomalyCount)}/${kpis.active_fragments} confirmed · ${bioAnomalySlotList || "slot"} replant pending`
                        : `${bioAnomalyCount} replant pending`}
                    </span>
                  </>
                ) : (kpis?.survival_pct ?? 0) >= 85 ? (
                  <>
                    <CheckCircle2
                      className="h-3.5 w-3.5 text-[var(--color-status-success)] shrink-0"
                      strokeWidth={1.75}
                    />
                    <span className="text-[var(--color-status-success)] font-medium">
                      Healthy baseline
                    </span>
                  </>
                ) : (
                  <>
                    <AlertTriangle
                      className="h-3.5 w-3.5 text-[var(--color-status-warning)] shrink-0"
                      strokeWidth={1.75}
                    />
                    <span className="text-[var(--color-status-warning)] font-medium">
                      Monitor mortality
                    </span>
                  </>
                )}
              </div>
            </Card>

            {/* KPI 3: Mean Growth (strictly 1-decimal velocity matching Briefing) */}
            <Card padding="none" className="rounded-xl py-2 px-3 space-y-0.5">
              <div className="flex items-center justify-between gap-2 text-xs font-medium text-[var(--color-text-secondary)]">
                <span>Mean Growth</span>
                {(kpis?.mean_growth_cm2_per_month ?? 0) >= 0 ? (
                  <TrendingUp
                    className="h-3.5 w-3.5 text-[var(--color-accent-text)]"
                    strokeWidth={1.5}
                  />
                ) : (
                  <TrendingDown
                    className="h-3.5 w-3.5 text-[var(--color-status-danger)]"
                    strokeWidth={1.5}
                  />
                )}
              </div>
              {overviewQuery.isLoading && !kpis ? (
                <div className="h-7 w-32 rounded-md bg-[var(--color-bg-elevated)] animate-pulse" />
              ) : (
                <div className="text-2xl font-bold leading-tight tracking-[-0.02em] text-[var(--color-text-primary)] tabular-nums whitespace-nowrap">
                  {(kpis?.mean_growth_cm2_per_month ?? 0) > 0
                    ? "+"
                    : (kpis?.mean_growth_cm2_per_month ?? 0) < 0
                      ? "−"
                      : ""}
                  {Math.abs(kpis?.mean_growth_cm2_per_month ?? 0).toFixed(1)}{" "}
                  <span className="text-sm font-medium text-[var(--color-text-secondary)]">
                    cm²/mo
                  </span>
                </div>
              )}
              <p className="text-xs text-[var(--color-text-muted)]">Planar area velocity</p>
            </Card>

            {/* KPI 4: Health Alerts — Bold off-white numeral + inline translucent status pill */}
            <Card padding="none" className="rounded-xl py-2 px-3 space-y-0.5">
              <div className="flex items-center justify-between gap-2 text-xs font-medium text-[var(--color-text-secondary)]">
                <span>Health Alerts</span>
                {alertMetrics.totalFlags > 0 ? (
                  <AlertTriangle
                    className="h-3.5 w-3.5 text-[var(--color-status-warning)]"
                    strokeWidth={1.75}
                  />
                ) : (
                  <CheckCircle2
                    className="h-3.5 w-3.5 text-[var(--color-status-success)]"
                    strokeWidth={1.75}
                  />
                )}
              </div>
              {overviewQuery.isLoading && !kpis ? (
                <div className="h-7 w-28 rounded-md bg-[var(--color-bg-elevated)] animate-pulse" />
              ) : (
                <div className="flex items-center gap-2">
                  <span className="text-2xl font-bold leading-tight tracking-[-0.02em] text-[var(--color-text-primary)] tabular-nums">
                    {alertMetrics.totalFlags}
                  </span>
                  {alertMetrics.totalFlags > 0 ? (
                    <span className="inline-flex items-center gap-1 rounded-full bg-[var(--color-status-warning)]/15 border border-[var(--color-status-warning)]/35 px-2 py-0.5 text-xs font-semibold text-[var(--color-status-warning)] whitespace-nowrap">
                      <AlertTriangle className="h-3 w-3 shrink-0" strokeWidth={1.75} />
                      Active
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 rounded-full bg-[var(--color-status-success)]/15 border border-[var(--color-status-success)]/35 px-2 py-0.5 text-xs font-semibold text-[var(--color-status-success)] whitespace-nowrap">
                      <CheckCircle2 className="h-3 w-3 shrink-0" strokeWidth={1.75} />
                      All Clear
                    </span>
                  )}
                </div>
              )}
              <p
                className="text-xs text-[var(--color-text-muted)] tabular-nums truncate"
                title={alertMetrics.subtext}
              >
                {alertMetrics.subtext}
              </p>
            </Card>

            {/* KPI 5: Reviewed (All Dives) — clarifies cross-dive denominator vs single-dive Review Queue */}
            <Card padding="none" className="rounded-xl py-2 px-3 space-y-0.5">
              <div className="flex items-center justify-between gap-2 text-xs font-medium text-[var(--color-text-secondary)]">
                <span>Reviewed (All Dives)</span>
                <CheckCircle2
                  className="h-3.5 w-3.5 text-[var(--color-text-muted)]"
                  strokeWidth={1.5}
                />
              </div>
              {overviewQuery.isLoading && !kpis ? (
                <div className="h-7 w-24 rounded-md bg-[var(--color-bg-elevated)] animate-pulse" />
              ) : (
                <div className="text-2xl font-bold leading-tight tracking-[-0.02em] text-[var(--color-text-primary)] tabular-nums">
                  {kpis?.reviewed_count ?? 0}{" "}
                  <span className="text-base font-medium text-[var(--color-text-muted)]">
                    / {kpis?.total_measurements ?? 0}
                  </span>
                </div>
              )}
              <div className="flex items-center gap-2 pt-0.5">
                <div className="h-1.5 flex-1 rounded-full bg-[var(--color-bg-elevated)] overflow-hidden">
                  <div
                    className="h-full rounded-full bg-[var(--color-accent-solid)] transition-[width] duration-300 ease-out"
                    style={{ width: `${Math.min(100, Math.max(0, reviewPct))}%` }}
                  />
                </div>
                <span className="text-xs text-[var(--color-text-muted)] tabular-nums whitespace-nowrap">
                  {excludedDupCount > 0
                    ? `${reviewPct}% · excl. ${excludedDupCount} MD5 ${excludedDupCount === 1 ? "dup" : "dups"}`
                    : `${reviewPct}% across ${overview?.dates.length ?? 0} ${
                        (overview?.dates.length ?? 0) === 1 ? "dive" : "dives"
                      }`}
                </span>
              </div>
            </Card>
          </section>

          {/* Row 2 — 62% Growth Curves / 38% Offline Dive-Team Briefing (bounded 448px on desktop: zero overlap & zero bottom clipping) */}
          <section className="grid grid-cols-1 xl:grid-cols-[minmax(0,62fr)_minmax(0,38fr)] xl:h-[448px] gap-2.5 items-stretch">
            <GrowthCurveChart
              dates={overview?.dates ?? []}
              series={overview?.series ?? []}
              anomalies={overview?.anomalies ?? []}
              onJumpToMeasurement={onJumpToMeasurement}
            />

            <DiveBriefCard
              brief={briefQuery.data}
              kpis={overview?.kpis}
              isLoading={briefQuery.isLoading}
              isRefreshing={refreshBriefMutation.isPending}
              error={
                briefQuery.isError
                  ? briefQuery.error instanceof Error
                    ? briefQuery.error.message
                    : "Brief generation failed."
                  : null
              }
              survivalMatrix={overview?.survival_matrix ?? []}
              anomalies={overview?.anomalies ?? []}
              onRefresh={() => refreshBriefMutation.mutate()}
              onJumpToMeasurement={onJumpToMeasurement}
            />
          </section>

          {/* Row 3 — Structure × Slot Survival & Health Heatmap (BOTH rows cleanly above 900px fold) */}
          <section>
            <SurvivalMatrix
              items={overview?.survival_matrix ?? []}
              anomalies={overview?.anomalies ?? []}
              series={overview?.series ?? []}
              onJumpToMeasurement={onJumpToMeasurement}
              onOpenReplantModal={(slotId) => {
                setReplantSlotId(slotId ?? null);
                setReplantModalOpen(true);
              }}
            />
          </section>
        </>
      )}

      {/* Replant Modal */}
      <ReplantModal
        open={replantModalOpen}
        onClose={() => setReplantModalOpen(false)}
        slots={slotsQuery.data ?? []}
        survivalMatrix={overview?.survival_matrix ?? []}
        preselectedSlotId={replantSlotId}
        onSuccess={(created) => {
          pushToast(
            "success",
            `Replant recorded for ${created.slot_code}#${created.replant_cycle}`,
            `Prior cycle measurements preserved; new ${created.species} cycle is now active.`
          );
        }}
        onError={(msg) => {
          pushToast("danger", "Failed to record replant", msg);
        }}
      />

      <ToastStack items={toasts} onDismiss={dismissToast} />
    </main>
  );
}
