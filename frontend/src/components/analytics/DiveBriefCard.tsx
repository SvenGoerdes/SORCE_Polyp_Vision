import React, { useMemo, useState } from "react";
import {
  AlertOctagon,
  AlertTriangle,
  ArrowRight,
  ArrowUpRight,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  Loader2,
  RefreshCw,
  Sparkles,
} from "lucide-react";
import type {
  AnalyticsAnomaly,
  AnalyticsKpis,
  DiveBriefResponse,
  SurvivalMatrixItem,
} from "../../lib/types";
import { formatMs } from "../../lib/format";
import { Badge, type BadgeTone } from "../ui/Badge";
import { Button } from "../ui/Button";
import { Card } from "../ui/Card";

export interface DiveBriefCardProps {
  brief: DiveBriefResponse | undefined;
  kpis?: AnalyticsKpis;
  isLoading: boolean;
  isRefreshing: boolean;
  error: string | null;
  survivalMatrix: SurvivalMatrixItem[];
  anomalies: AnalyticsAnomaly[];
  onRefresh: () => void;
  onJumpToMeasurement: (measurementId: number) => void;
}

function formatEngineBadge(engine: string | undefined): string {
  if (!engine) return "Distil Labs · Qwen3-4B (Offline)";
  const lower = engine.toLowerCase();
  if (lower.includes("fallback") || lower.includes("deterministic") || lower.includes("rule")) {
    return "Distil Labs · Qwen3-4B (Offline Rules)";
  }
  if (lower.includes("ollama") || lower.includes("sorce-coral-triage") || lower.includes("qwen")) {
    return "Distil Labs · Qwen3-4B (Offline)";
  }
  return engine;
}

/**
 * Humanizes domain terms & ASCII units (cm2/month -> cm²/mo, cm2 -> cm²),
 * normalizes velocities to 1 decimal, and prevents dates/units from awkward mid-token wraps.
 */
function formatBriefText(raw: string): React.ReactNode {
  const normalized = raw
    .replace(/\bgrid_slate\b/gi, "Grid Slate")
    .replace(/\bblue_slate\b/gi, "Blue Slate")
    .replace(/\btank_banger\b/gi, "Tank Banger")
    .replace(/\bcm2\/month\b/gi, "cm²/mo")
    .replace(/\bcm2\/mo\b/gi, "cm²/mo")
    .replace(/\bcm²\/month\b/gi, "cm²/mo")
    .replace(/\bcm2\b/gi, "cm²")
    .replace(/([+-]?\d+\.\d{2,})(\s*cm²\/mo)/gi, (_m, num: string, unit: string) => {
      const parsed = Number(num);
      if (Number.isNaN(parsed)) return `${num}${unit}`;
      const sign = num.startsWith("+") ? "+" : parsed < 0 ? "−" : "";
      return `${sign}${Math.abs(parsed).toFixed(1)}${unit}`;
    });

  const tokenRe =
    /(\b\d{4}-\d{2}-\d{2}\b|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{4}\b|[+-−]?\d+(?:\.\d+)?\s*cm²\/mo)/g;

  const parts = normalized.split(tokenRe);
  if (parts.length === 1) return normalized;

  return parts.map((part, i) =>
    i % 2 === 1 ? (
      <span key={i} className="whitespace-nowrap tabular-nums">
        {part}
      </span>
    ) : (
      <React.Fragment key={i}>{part}</React.Fragment>
    )
  );
}

function priorityBadgeMeta(priority: string): {
  label: string;
  pillClass: string;
  cardBorderClass: string;
  icon: typeof AlertTriangle;
} {
  switch (priority.toLowerCase()) {
    case "critical":
    case "high":
      return {
        label: priority.toLowerCase() === "critical" ? "Critical" : "High",
        pillClass:
          "bg-rose-500/15 border border-rose-400/40 text-rose-200",
        cardBorderClass: "border-l-2 border-l-rose-400/70",
        icon: AlertOctagon,
      };
    case "medium":
      return {
        label: "Medium",
        pillClass:
          "bg-amber-500/15 border border-amber-400/40 text-amber-200",
        cardBorderClass: "border-l-2 border-l-amber-400/70",
        icon: AlertTriangle,
      };
    case "low":
    default:
      return {
        label: "Positive",
        pillClass:
          "bg-emerald-500/15 border border-emerald-400/35 text-emerald-200",
        cardBorderClass: "border-l-2 border-l-emerald-400/60",
        icon: CheckCircle2,
      };
  }
}

function alertLevelMeta(level: string | undefined): {
  tone: BadgeTone;
  label: string;
  icon: typeof CheckCircle2;
} {
  switch ((level || "normal").toLowerCase()) {
    case "critical":
      return { tone: "danger", label: "Critical Alert", icon: AlertOctagon };
    case "elevated":
      return { tone: "warning", label: "Elevated Watch", icon: AlertTriangle };
    case "normal":
    default:
      return { tone: "success", label: "Nominal", icon: CheckCircle2 };
  }
}

function navigateToExportTab(): void {
  window.dispatchEvent(new CustomEvent("sorce:nav", { detail: "export" }));
  const navButtons = document.querySelectorAll<HTMLButtonElement>(
    'nav[aria-label="Primary sections"] button'
  );
  for (const btn of navButtons) {
    if (btn.textContent?.trim().startsWith("Export")) {
      btn.click();
      return;
    }
  }
}

export function DiveBriefCard({
  brief,
  kpis,
  isLoading,
  isRefreshing,
  error,
  survivalMatrix,
  anomalies,
  onRefresh,
  onJumpToMeasurement,
}: DiveBriefCardProps) {
  const [showAllActions, setShowAllActions] = useState(false);

  const slotToMeasurementId = useMemo(() => {
    const map = new Map<string, number>();
    for (const item of survivalMatrix) {
      if (item.latest_measurement_id != null) {
        map.set(item.slot_code.toUpperCase(), item.latest_measurement_id);
      }
    }
    for (const anomaly of anomalies) {
      if (anomaly.measurement_id != null) {
        map.set(anomaly.slot_code.toUpperCase(), anomaly.measurement_id);
      }
    }
    return map;
  }, [survivalMatrix, anomalies]);

  const flaggedTargets = useMemo(() => {
    const seenSlots = new Set<string>();
    const targets: number[] = [];

    for (const a of anomalies) {
      if (a.measurement_id != null && !seenSlots.has(a.slot_code.toUpperCase())) {
        seenSlots.add(a.slot_code.toUpperCase());
        targets.push(a.measurement_id);
      }
    }
    for (const item of survivalMatrix) {
      const sev = (item.health_severity || "").toLowerCase();
      if (
        (sev === "warning" || sev === "critical" || sev === "dead") &&
        item.latest_measurement_id != null &&
        !seenSlots.has(item.slot_code.toUpperCase())
      ) {
        seenSlots.add(item.slot_code.toUpperCase());
        targets.push(item.latest_measurement_id);
      }
    }
    return targets;
  }, [anomalies, survivalMatrix]);

  const alertMeta = alertLevelMeta(brief?.alert_level);
  const AlertIcon = alertMeta.icon;
  const flaggedCount = flaggedTargets.length;

  const meanVelocityStr =
    kpis != null
      ? `${kpis.mean_growth_cm2_per_month > 0 ? "+" : kpis.mean_growth_cm2_per_month < 0 ? "−" : ""}${Math.abs(kpis.mean_growth_cm2_per_month).toFixed(1)} cm²/mo`
      : null;

  return (
    <Card padding="none" className="rounded-2xl p-2.5 flex flex-col justify-between gap-1.5 h-full">
      <div className="space-y-1.5 min-w-0">
        {/* Compact Header: Title + Secondary Refresh Button */}
        <div className="flex flex-wrap items-center justify-between gap-1.5">
          <div className="flex items-center gap-1.5 min-w-0">
            <Sparkles
              className="h-4 w-4 text-[var(--color-accent-text)] shrink-0"
              strokeWidth={1.5}
            />
            <h2 className="text-[0.9375rem] font-semibold tracking-[-0.01em] text-[var(--color-text-primary)] whitespace-nowrap">
              Offline Dive-Team Briefing
            </h2>
          </div>

          <Button
            variant="secondary"
            size="sm"
            className="min-h-7 px-2.5 py-1 text-xs"
            disabled={isRefreshing}
            onClick={onRefresh}
            leadingIcon={
              isRefreshing ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={1.75} />
              ) : (
                <RefreshCw className="h-3.5 w-3.5" strokeWidth={1.5} />
              )
            }
          >
            {isRefreshing ? "Refreshing…" : "Refresh"}
          </Button>
        </div>

        {/* Engine Pill + Alert Status + Local Latency */}
        <div className="flex flex-wrap items-center justify-between gap-1.5">
          <div className="flex flex-wrap items-center gap-1.5">
            <Badge
              tone="neutral"
              icon={<Cpu className="h-3 w-3 text-[var(--color-accent-text)]" strokeWidth={1.5} />}
            >
              {formatEngineBadge(brief?.engine)}
            </Badge>
            {brief && (
              <Badge
                tone={alertMeta.tone}
                icon={<AlertIcon className="h-3 w-3" strokeWidth={1.75} />}
              >
                {alertMeta.label}
              </Badge>
            )}
          </div>
          {brief && (
            <span className="text-xs text-[var(--color-text-muted)] tabular-nums whitespace-nowrap">
              {formatMs(brief.latency_ms)} · Local
            </span>
          )}
        </div>

        {/* Loading / Error / Brief Content */}
        {isLoading && !brief ? (
          <div className="space-y-1.5 py-1.5">
            <div className="h-4 w-5/6 rounded-md bg-[var(--color-bg-elevated)] animate-pulse" />
            <div className="h-14 rounded-xl bg-[var(--color-bg-elevated)] animate-pulse" />
            <div className="h-14 rounded-xl bg-[var(--color-bg-elevated)] animate-pulse" />
          </div>
        ) : error && !brief ? (
          <div className="rounded-xl bg-[var(--color-status-danger)]/15 border border-[var(--color-status-danger)]/35 p-2.5 space-y-1">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-[var(--color-status-danger)]">
              <AlertOctagon className="h-4 w-4 shrink-0" strokeWidth={1.5} />
              <span>Unable to generate offline dive brief</span>
            </div>
            <p className="text-xs text-[var(--color-text-secondary)] leading-relaxed">{error}</p>
          </div>
        ) : brief ? (
          <div className="space-y-2">
            {brief.headline && (
              <p className="text-[0.875rem] font-semibold text-[var(--color-text-primary)] leading-snug text-balance">
                {formatBriefText(brief.headline)}
              </p>
            )}

            {/* Top 2 Action Items rendered cleanly with ZERO partial clipping + expandable toggle */}
            {brief.action_items.length > 0 && (
              <div className="space-y-1.5">
                <ol className="space-y-1.5">
                  {(() => {
                    const rank = (p?: string) => {
                      const s = (p || "").toLowerCase();
                      if (s === "urgent" || s === "high" || s === "critical") return 0;
                      if (s === "medium") return 1;
                      return 2;
                    };
                    const sorted = [...brief.action_items].sort(
                      (a, b) => rank(a.priority) - rank(b.priority)
                    );
                    return showAllActions ? sorted : sorted.slice(0, 2);
                  })().map(
                    (item, idx) => {
                      const pMeta = priorityBadgeMeta(item.priority);
                      const PIcon = pMeta.icon;
                      return (
                        <li
                          key={`${idx}-${item.action}`}
                          className={`surface-elevated rounded-xl px-2.5 py-1.5 space-y-0.5 ${pMeta.cardBorderClass}`}
                        >
                          <div className="flex items-start gap-2">
                            <span className="mt-0.5 text-xs font-semibold text-[var(--color-text-muted)] tabular-nums shrink-0">
                              {idx + 1}.
                            </span>
                            <div className="min-w-0 flex-1 space-y-1">
                              <div className="flex flex-wrap items-center gap-1.5">
                                <span
                                  className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-semibold leading-none whitespace-nowrap ${pMeta.pillClass}`}
                                >
                                  <PIcon className="h-3.5 w-3.5 shrink-0" strokeWidth={1.75} />
                                  <span>{pMeta.label}</span>
                                </span>
                                {item.slot_codes.map((code) => {
                                  const measurementId = slotToMeasurementId.get(code.toUpperCase());
                                  if (measurementId != null) {
                                    return (
                                      <button
                                        key={code}
                                        type="button"
                                        onClick={() => onJumpToMeasurement(measurementId)}
                                        title={`Inspect ${code} in Review Workbench`}
                                        className="tap-clean inline-flex items-center gap-0.5 rounded-md bg-[var(--color-bg-surface)] px-1.5 py-0.5 text-xs font-semibold text-[var(--color-accent-text)] border border-[var(--color-border-subtle)] hover:border-teal-400/60 hover:text-teal-200 hover:bg-teal-500/10 transition-colors duration-150 active:scale-[0.96] cursor-pointer tabular-nums focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--color-accent-solid)]"
                                      >
                                        <span>{code}</span>
                                        <ArrowUpRight className="h-3 w-3 shrink-0" strokeWidth={1.75} />
                                      </button>
                                    );
                                  }
                                  return (
                                    <span
                                      key={code}
                                      className="inline-flex items-center rounded-md bg-[var(--color-bg-surface)] px-1.5 py-0.5 text-xs font-semibold text-[var(--color-text-secondary)] border border-[var(--color-border-subtle)] tabular-nums"
                                    >
                                      {code}
                                    </span>
                                  );
                                })}
                              </div>

                              <p className="text-[13.5px] font-semibold text-[var(--color-text-primary)] leading-snug">
                                {formatBriefText(item.action)}
                              </p>

                              {item.rationale && (
                                <p className="text-[12.5px] text-[var(--color-text-secondary)] leading-snug">
                                  {formatBriefText(item.rationale)}
                                </p>
                              )}
                            </div>
                          </div>
                        </li>
                      );
                    }
                  )}
                </ol>

                {brief.action_items.length > 2 && (
                  <button
                    type="button"
                    onClick={() => setShowAllActions((prev) => !prev)}
                    aria-expanded={showAllActions}
                    className="tap-clean inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-xs font-medium text-[var(--color-text-secondary)] hover:text-[var(--color-text-primary)] hover:bg-white/[0.05] transition-colors duration-150 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--color-accent-solid)]"
                  >
                    {showAllActions ? (
                      <>
                        <ChevronUp className="h-3.5 w-3.5 shrink-0" strokeWidth={1.75} />
                        <span>Show fewer</span>
                      </>
                    ) : (
                      <>
                        <ChevronDown className="h-3.5 w-3.5 shrink-0" strokeWidth={1.75} />
                        <span className="tabular-nums">
                          +{brief.action_items.length - 2} more{" "}
                          {brief.action_items.length - 2 === 1 ? "note" : "notes"}
                        </span>
                      </>
                    )}
                  </button>
                )}
              </div>
            )}
          </div>
        ) : (
          <div className="rounded-xl bg-[var(--color-bg-elevated)]/50 border border-[var(--color-border-subtle)] p-3 text-center space-y-1">
            <p className="text-sm font-medium text-[var(--color-text-primary)]">
              Ready for offline synthesis
            </p>
            <p className="text-xs text-[var(--color-text-muted)]">
              Generate prioritized dive actions directly from local ClickHouse chDB metrics.
            </p>
          </div>
        )}
      </div>

      {/* Compact Nursery Snapshot Bar + Single Filled Ocean Teal Primary CTA */}
      <div className="space-y-2 shrink-0">
        {kpis && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-[var(--color-bg-canvas)]/65 border border-[var(--color-border-subtle)]/75 px-2.5 py-1.5 text-xs text-[var(--color-text-secondary)] tabular-nums">
            <span className="font-semibold text-[var(--color-text-muted)] uppercase tracking-[0.04em] text-[11px]">
              Nursery Snapshot
            </span>
            <span className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
              <span>{kpis.active_fragments} corals</span>
              <span aria-hidden="true" className="text-[var(--color-text-muted)]">
                ·
              </span>
              <span>{kpis.survival_pct.toFixed(1)}% survival</span>
              {meanVelocityStr && (
                <>
                  <span aria-hidden="true" className="text-[var(--color-text-muted)]">
                    ·
                  </span>
                  <span className="text-[var(--color-accent-text)] font-medium">
                    {meanVelocityStr}
                  </span>
                </>
              )}
              <span aria-hidden="true" className="text-[var(--color-text-muted)]">
                ·
              </span>
              <span
                className={
                  flaggedCount > 0
                    ? "text-[var(--color-status-warning)] font-medium"
                    : "text-[var(--color-status-success)] font-medium"
                }
              >
                {flaggedCount} {flaggedCount === 1 ? "alert" : "alerts"}
              </span>
            </span>
          </div>
        )}

        {flaggedCount > 0 ? (
          <Button
            variant="primary"
            size="md"
            className="w-full min-h-9 py-2"
            onClick={() => onJumpToMeasurement(flaggedTargets[0])}
            trailingIcon={<ArrowRight className="h-4 w-4" strokeWidth={1.75} />}
          >
            Inspect {flaggedCount} Flagged {flaggedCount === 1 ? "Coral" : "Corals"}
          </Button>
        ) : (
          <Button
            variant="primary"
            size="md"
            className="w-full min-h-9 py-2"
            onClick={navigateToExportTab}
            trailingIcon={<ArrowRight className="h-4 w-4" strokeWidth={1.75} />}
          >
            Open CPCe Export
          </Button>
        )}
      </div>
    </Card>
  );
}
