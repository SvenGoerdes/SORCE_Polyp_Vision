import { useMemo } from "react";
import {
  AlertTriangle,
  ArrowUpRight,
  CheckCircle2,
  GitBranch,
  Grid2x2,
  HelpCircle,
  Minus,
  Plus,
  Sprout,
  TrendingDown,
  TrendingUp,
  XCircle,
} from "lucide-react";
import type {
  AnalyticsAnomaly,
  AnalyticsSeries,
  SurvivalMatrixItem,
} from "../../lib/types";
import {
  formatAreaCm2,
  formatDateShort,
  formatGrowthPct,
  getConditionMeta,
} from "../../lib/format";
import { Button } from "../ui/Button";
import { Card } from "../ui/Card";

export interface SurvivalMatrixProps {
  items: SurvivalMatrixItem[];
  anomalies?: AnalyticsAnomaly[];
  series?: AnalyticsSeries[];
  onJumpToMeasurement: (measurementId: number) => void;
  onOpenReplantModal: (preselectedSlotId?: number) => void;
}

type NormalizedSeverity = "healthy" | "warning" | "bio_risk" | "critical" | "missing";

/**
 * True 3-step sequential navy-to-teal heatmap ramp (<5 Slate, 5–7 Sky, >7 Teal)
 * with calm border-white/10 outer borders, legible fill tint progression,
 * crisp 3px left accent strip, and distinct WCAG 1.4.1 tier glyphs.
 */
const VELOCITY_TIERS = {
  slow: {
    color: "#64748B",
    tint: "rgba(30, 48, 72, 0.78)",
    textClass: "text-slate-200",
    TierIcon: Minus,
  },
  moderate: {
    color: "#60A5FA",
    tint: "rgba(14, 68, 108, 0.52)",
    textClass: "text-sky-300",
    TierIcon: ArrowUpRight,
  },
  fast: {
    color: "#2DD4BF",
    tint: "rgba(13, 104, 118, 0.48)",
    textClass: "text-teal-300",
    TierIcon: TrendingUp,
  },
} as const;

function velocityTierFor(velocity: number | undefined) {
  if (velocity === undefined || velocity < 5) return VELOCITY_TIERS.slow;
  if (velocity <= 7) return VELOCITY_TIERS.moderate;
  return VELOCITY_TIERS.fast;
}

function normalizeSeverity(
  item: SurvivalMatrixItem,
  anomalySlotMap: Map<string, AnalyticsAnomaly>
): NormalizedSeverity {
  const sev = (item.health_severity || "").toLowerCase();
  if (sev === "critical" || sev === "dead" || sev === "danger") return "critical";
  if (item.conditions.includes("dead") || item.conditions.includes("diseased")) return "critical";

  const matchedAnomaly = anomalySlotMap.get(item.slot_code.toUpperCase());
  if (matchedAnomaly) {
    if (matchedAnomaly.severity === "critical") return "critical";
    const typeLower = matchedAnomaly.type.toLowerCase();
    // Separate biological tissue loss (Shrinkage / Bleaching / Disease) from Calibration Uncertainty
    if (
      typeLower === "shrinkage_alert" ||
      typeLower === "bleaching_spike" ||
      typeLower === "disease_spike"
    ) {
      return "bio_risk";
    }
    return "warning";
  }

  if (sev === "warning") return "warning";
  if (
    item.conditions.includes("bleached") ||
    item.conditions.includes("partially_bleached") ||
    item.conditions.includes("damaged")
  ) {
    return "warning";
  }
  if (sev === "missing" || sev === "unknown" || item.conditions.includes("missing_or_dislodged")) {
    return "missing";
  }
  return "healthy";
}

function shortAnomalyBadgeLabel(type: string): string {
  switch (type.toLowerCase()) {
    case "calibration_dip":
      return "Calib. Dip";
    case "shrinkage_alert":
      return "Shrinkage";
    case "bleaching_spike":
      return "Bleaching";
    case "disease_spike":
      return "Disease";
    default:
      return "Flagged";
  }
}

function shortMonthFromIso(iso: string): string {
  const short = formatDateShort(iso);
  return short.split(" ")[0] || iso;
}

function formatAnomalyDeltaChip(anomaly: AnalyticsAnomaly): string {
  const sign = anomaly.delta_pct < 0 ? "−" : "+";
  const month = shortMonthFromIso(anomaly.date);
  return `${sign}${Math.abs(anomaly.delta_pct).toFixed(1)}% ${month}`;
}

function computeVelocityInfo(
  points: AnalyticsSeries["points"]
): { velocity: number; sinceLabel: string } | null {
  const valid = points
    .filter((p) => p.area_cm2 != null && Boolean(p.date))
    .sort((a, b) => a.date.localeCompare(b.date));
  if (valid.length < 2) return null;
  const first = valid[0];
  const last = valid[valid.length - 1];
  const t0 = Date.parse(first.date);
  const t1 = Date.parse(last.date);
  if (Number.isNaN(t0) || Number.isNaN(t1) || t1 <= t0) return null;
  const months = (t1 - t0) / (1000 * 60 * 60 * 24 * 30.4375);
  if (months < 0.25) return null;
  return {
    velocity: ((last.area_cm2 ?? 0) - (first.area_cm2 ?? 0)) / months,
    sinceLabel: formatDateShort(first.date),
  };
}

const TILE_STYLE: Record<
  NormalizedSeverity,
  {
    container: string;
    iconColor: string;
    label: string;
    Icon: typeof CheckCircle2;
  }
> = {
  healthy: {
    container: "border-white/10 border-l-[3px] hover:border-white/20 hover:brightness-110",
    iconColor: "text-[var(--color-accent-text)]",
    label: "Healthy",
    Icon: CheckCircle2,
  },
  warning: {
    container:
      "bg-[var(--color-status-warning-subtle)] border-[var(--color-status-warning)]/55 hover:border-[var(--color-status-warning)]",
    iconColor: "text-[var(--color-status-warning)]",
    label: "Calib. Check",
    Icon: AlertTriangle,
  },
  bio_risk: {
    container:
      "bg-rose-500/10 border-rose-400/35 hover:border-rose-400/65 text-rose-200",
    iconColor: "text-rose-300",
    label: "Bio Risk",
    Icon: TrendingDown,
  },
  critical: {
    container:
      "bg-[var(--color-status-danger-subtle)] border-[var(--color-status-danger)]/55 hover:border-[var(--color-status-danger)]",
    iconColor: "text-[var(--color-status-danger)]",
    label: "Critical / Dead",
    Icon: XCircle,
  },
  missing: {
    container:
      "bg-[var(--color-bg-elevated)] border-[var(--color-border-subtle)] hover:border-[var(--color-border-strong)]",
    iconColor: "text-[var(--color-text-muted)]",
    label: "Missing / Unknown",
    Icon: HelpCircle,
  },
};

export function SurvivalMatrix({
  items,
  anomalies = [],
  series = [],
  onJumpToMeasurement,
  onOpenReplantModal,
}: SurvivalMatrixProps) {
  const anomalySlotMap = useMemo(() => {
    const map = new Map<string, AnalyticsAnomaly>();
    for (const a of anomalies) {
      const key = a.slot_code.toUpperCase();
      if (!map.has(key) || a.severity === "critical") {
        map.set(key, a);
      }
    }
    return map;
  }, [anomalies]);

  const velocityBySlotCycle = useMemo(() => {
    const map = new Map<string, { velocity: number; sinceLabel: string }>();
    for (const s of series) {
      const info = computeVelocityInfo(s.points);
      if (info !== null) {
        map.set(`${s.slot_id}:${s.replant_cycle}`, info);
      }
    }
    return map;
  }, [series]);

  const dipAreaByMeasurementId = useMemo(() => {
    const map = new Map<number, number>();
    for (const s of series) {
      for (const p of s.points) {
        if (p.area_cm2 != null) map.set(p.measurement_id, p.area_cm2);
      }
    }
    return map;
  }, [series]);

  const groupedByStructure = useMemo(() => {
    const groups = new Map<string, SurvivalMatrixItem[]>();
    for (const item of items) {
      const structure = item.structure_name || "Default Structure";
      const list = groups.get(structure) ?? [];
      list.push(item);
      groups.set(structure, list);
    }
    return Array.from(groups.entries()).map(([structureName, list]) => ({
      structureName,
      slots: [...list].sort((a, b) => {
        if (a.slot_code !== b.slot_code) {
          return a.slot_code.localeCompare(b.slot_code, undefined, { numeric: true });
        }
        return b.replant_cycle - a.replant_cycle;
      }),
    }));
  }, [items]);

  const counts = useMemo(() => {
    const tally = { healthy: 0, warning: 0, bio_risk: 0, critical: 0, missing: 0 };
    for (const item of items) {
      tally[normalizeSeverity(item, anomalySlotMap)] += 1;
    }
    return tally;
  }, [items, anomalySlotMap]);

  const earliestBaselineShort = useMemo(() => {
    let earliest: string | null = null;
    for (const s of series) {
      for (const p of s.points) {
        if (p.date && (earliest === null || p.date < earliest)) {
          earliest = p.date;
        }
      }
    }
    if (!earliest) return "baseline";
    const parts = formatDateShort(earliest).split(" ");
    if (parts.length === 2 && parts[1].length === 4) {
      return `${parts[0]} '${parts[1].slice(2)}`;
    }
    return formatDateShort(earliest);
  }, [series]);

  const singleStructure = groupedByStructure.length === 1 ? groupedByStructure[0] : null;

  return (
    <Card padding="none" className="rounded-2xl px-3 py-2.5 space-y-1.5">
      {/* Compact Header + Icon+Dot 3-Step Velocity Legend + Status Counts + Record Replant */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-x-3.5 gap-y-1">
          <div className="flex items-center gap-1.5">
            <Grid2x2
              className="h-4 w-4 text-[var(--color-accent-text)] shrink-0"
              strokeWidth={1.5}
            />
            <h2 className="text-[0.9375rem] font-semibold tracking-[-0.01em] text-[var(--color-text-primary)]">
              {singleStructure
                ? `${singleStructure.structureName} · Slot Survival & Health Map`
                : "Nursery Slot Survival & Health Map"}
            </h2>
            {singleStructure && (
              <span className="text-xs font-medium text-[var(--color-text-muted)] tabular-nums">
                ({singleStructure.slots.length})
              </span>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-[var(--color-text-secondary)]">
            <span className="inline-flex items-center gap-1 tabular-nums">
              <CheckCircle2
                className="h-3.5 w-3.5 text-[var(--color-accent-text)]"
                strokeWidth={1.75}
              />
              <span>Healthy ({counts.healthy})</span>
            </span>
            <span className="inline-flex items-center gap-1 tabular-nums">
              <AlertTriangle
                className="h-3.5 w-3.5 text-[var(--color-status-warning)]"
                strokeWidth={1.75}
              />
              <span>Calib. ({counts.warning})</span>
            </span>
            {counts.bio_risk > 0 && (
              <span className="inline-flex items-center gap-1 tabular-nums text-rose-200">
                <TrendingDown className="h-3.5 w-3.5 text-rose-300" strokeWidth={1.75} />
                <span>Bio Risk ({counts.bio_risk})</span>
              </span>
            )}
            {counts.critical > 0 && (
              <span className="inline-flex items-center gap-1 tabular-nums">
                <XCircle
                  className="h-3.5 w-3.5 text-[var(--color-status-danger)]"
                  strokeWidth={1.75}
                />
                <span>Critical ({counts.critical})</span>
              </span>
            )}
            {counts.missing > 0 && (
              <span className="inline-flex items-center gap-1 tabular-nums">
                <HelpCircle
                  className="h-3.5 w-3.5 text-[var(--color-text-muted)]"
                  strokeWidth={1.75}
                />
                <span>Missing ({counts.missing})</span>
              </span>
            )}

            {/* Sequential Heatmap Swatch + Tier Icon Legend matching tile fills & left accent bars */}
            <span
              className="hidden md:inline-flex items-center gap-2.5 pl-2.5 border-l border-[var(--color-border-subtle)] text-xs text-white/80 tabular-nums"
              title={`Sequential heatmap fill, left accent bar, and tier glyph encode overall monthly growth velocity since ${earliestBaselineShort}`}
            >
              <span className="text-[var(--color-text-secondary)] font-medium">
                Growth (avg since {earliestBaselineShort}):
              </span>
              <span className="inline-flex items-center gap-1 text-slate-200">
                <span
                  aria-hidden="true"
                  className="inline-block h-3.5 w-5 rounded-[3px] border border-white/20 border-l-[3px] shrink-0"
                  style={{
                    backgroundColor: VELOCITY_TIERS.slow.tint,
                    borderLeftColor: VELOCITY_TIERS.slow.color,
                  }}
                />
                <Minus className="h-3.5 w-3.5 shrink-0" strokeWidth={2} />
                <span>Slow &lt;5</span>
              </span>
              <span className="inline-flex items-center gap-1 text-sky-300">
                <span
                  aria-hidden="true"
                  className="inline-block h-3.5 w-5 rounded-[3px] border border-white/20 border-l-[3px] shrink-0"
                  style={{
                    backgroundColor: VELOCITY_TIERS.moderate.tint,
                    borderLeftColor: VELOCITY_TIERS.moderate.color,
                  }}
                />
                <ArrowUpRight className="h-3.5 w-3.5 shrink-0" strokeWidth={2} />
                <span>Mod 5–7</span>
              </span>
              <span className="inline-flex items-center gap-1 text-teal-300">
                <span
                  aria-hidden="true"
                  className="inline-block h-3.5 w-5 rounded-[3px] border border-white/20 border-l-[3px] shrink-0"
                  style={{
                    backgroundColor: VELOCITY_TIERS.fast.tint,
                    borderLeftColor: VELOCITY_TIERS.fast.color,
                  }}
                />
                <TrendingUp className="h-3.5 w-3.5 shrink-0" strokeWidth={2} />
                <span>Fast &gt;7 cm²/mo</span>
              </span>
            </span>
          </div>
        </div>

        <Button
          variant="secondary"
          size="sm"
          className="min-h-7 py-1 px-2.5 text-xs"
          leadingIcon={<Sprout className="h-3.5 w-3.5" strokeWidth={1.5} />}
          onClick={() => onOpenReplantModal()}
          disabled={items.length === 0}
        >
          Record Replant
        </Button>
      </div>

      {/* Grouped Structure Grids — Symmetrical 7-col × 2-row fitting above 900px fold */}
      {groupedByStructure.length === 0 ? (
        <div className="rounded-xl bg-[var(--color-bg-elevated)]/50 border border-[var(--color-border-subtle)] p-4 text-center">
          <p className="text-sm font-medium text-[var(--color-text-primary)]">
            No coral slots recorded for this filter
          </p>
          <p className="text-xs text-[var(--color-text-muted)] mt-0.5">
            Import a baseline dive session or adjust filters above to inspect slot health.
          </p>
        </div>
      ) : (
        <div className="space-y-2">
          {groupedByStructure.map(({ structureName, slots }, groupIdx) => {
            const showTrailingEmptySlot =
              groupIdx === groupedByStructure.length - 1 && slots.length % 7 !== 0;

            return (
              <div key={structureName} className="space-y-1">
                {groupedByStructure.length > 1 && (
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold uppercase tracking-[0.04em] text-[var(--color-text-muted)]">
                      {structureName}
                    </span>
                    <span className="text-xs text-[var(--color-text-muted)] tabular-nums">
                      {slots.length} {slots.length === 1 ? "slot" : "slots"}
                    </span>
                  </div>
                )}

                <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-5 lg:grid-cols-7 gap-1.5">
                  {slots.map((item) => {
                    const sev = normalizeSeverity(item, anomalySlotMap);
                    const style = TILE_STYLE[sev];
                    const Icon = style.Icon;
                    const matchedAnomaly = anomalySlotMap.get(item.slot_code.toUpperCase());
                    const targetMeasurementId =
                      matchedAnomaly?.measurement_id ?? item.latest_measurement_id;
                    const canJump = targetMeasurementId != null;
                    const isReplantedHistory = item.status === "replanted";

                    const dipArea = matchedAnomaly
                      ? dipAreaByMeasurementId.get(matchedAnomaly.measurement_id)
                      : undefined;
                    const hasRegrownAfterDip =
                      matchedAnomaly != null &&
                      sev === "bio_risk" &&
                      dipArea != null &&
                      item.latest_area_cm2 != null &&
                      item.latest_area_cm2 > dipArea * 1.35;

                    const primaryLabel = isReplantedHistory
                      ? "Prior Cycle"
                      : matchedAnomaly
                        ? hasRegrownAfterDip
                          ? "Regrown · QA"
                          : sev === "bio_risk"
                            ? "Bio Risk"
                            : shortAnomalyBadgeLabel(matchedAnomaly.type)
                        : item.conditions.length > 0
                          ? getConditionMeta(item.conditions[0]).shortLabel
                          : style.label;

                    const velInfo = velocityBySlotCycle.get(
                      `${item.slot_id}:${item.replant_cycle}`
                    );
                    const overallSlopeStr =
                      velInfo !== undefined
                        ? `${velInfo.velocity >= 0 ? "+" : "−"}${Math.abs(velInfo.velocity).toFixed(1)} cm²/mo`
                        : null;

                    const tier = velocityTierFor(velInfo?.velocity);
                    const TierIcon = tier.TierIcon;

                    const rightMetricText = matchedAnomaly
                      ? formatAnomalyDeltaChip(matchedAnomaly)
                      : overallSlopeStr ??
                        (item.growth_pct != null && !Number.isNaN(item.growth_pct)
                          ? formatGrowthPct(item.growth_pct)
                          : null);

                    const rightMetricColor = matchedAnomaly
                      ? sev === "critical"
                        ? "text-[var(--color-status-danger)]"
                        : sev === "bio_risk"
                          ? "text-rose-200"
                          : "text-[var(--color-status-warning)]"
                      : sev === "healthy"
                        ? tier.textClass
                        : style.iconColor;

                    // Calm border-white/10 outer ring + crisp 3px colored left velocity strip only
                    const healthyInlineStyle =
                      sev === "healthy"
                        ? {
                            backgroundColor: tier.tint,
                            borderLeftColor: tier.color,
                          }
                        : undefined;

                    const tooltipDetail = matchedAnomaly
                      ? `${item.slot_code} (${primaryLabel}): ${formatAnomalyDeltaChip(matchedAnomaly)}${
                          overallSlopeStr && velInfo
                            ? ` · overall ${overallSlopeStr} since ${velInfo.sinceLabel}`
                            : ""
                        } — Click to inspect`
                      : `${item.slot_code} (Cycle #${item.replant_cycle}) · ${formatAreaCm2(item.latest_area_cm2, 2)}${
                          overallSlopeStr && velInfo
                            ? ` · Overall slope ${overallSlopeStr} since ${velInfo.sinceLabel}`
                            : ""
                        }${canJump ? " — Click to inspect" : ""}`;

                    return (
                      <button
                        key={`${item.slot_id}-${item.replant_cycle}`}
                        type="button"
                        disabled={!canJump}
                        onClick={() => {
                          if (targetMeasurementId != null) {
                            onJumpToMeasurement(targetMeasurementId);
                          }
                        }}
                        title={tooltipDetail}
                        style={healthyInlineStyle}
                        className={[
                          "tap-clean group flex flex-col justify-between gap-1 rounded-xl border px-2.5 py-1.5 text-left min-h-[56px]",
                          "transition-[transform,background-color,border-color,filter] duration-150 ease-out",
                          "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--color-accent-solid)]",
                          canJump
                            ? "cursor-pointer active:scale-[0.96]"
                            : "cursor-default opacity-75",
                          isReplantedHistory ? "opacity-65" : "",
                          style.container,
                        ].join(" ")}
                      >
                        {/* Top Row: Slot Code + Cycle + Area cm² + Semantic Icon */}
                        <div className="flex items-center justify-between gap-1.5 w-full">
                          <span className="inline-flex items-center gap-1 min-w-0">
                            <span className="text-[0.8125rem] font-semibold text-[var(--color-text-primary)] tabular-nums">
                              {item.slot_code}
                            </span>
                            {item.replant_cycle > 1 && (
                              <span className="inline-flex items-center gap-0.5 rounded px-1 py-0.5 text-[0.625rem] font-semibold bg-[var(--color-bg-surface)]/80 text-[var(--color-accent-text)] tabular-nums">
                                <GitBranch className="h-2.5 w-2.5" strokeWidth={1.75} />
                                #{item.replant_cycle}
                              </span>
                            )}
                          </span>

                          <span className="inline-flex items-center gap-1 shrink-0">
                            <span className="text-xs font-semibold text-[var(--color-text-primary)] tabular-nums">
                              {item.latest_area_cm2 != null
                                ? formatAreaCm2(item.latest_area_cm2, 2)
                                : "—"}
                            </span>
                            <Icon
                              className={`h-3.5 w-3.5 shrink-0 ${
                                sev === "healthy" ? tier.textClass : style.iconColor
                              }`}
                              strokeWidth={1.75}
                            />
                          </span>
                        </div>

                        {/* Bottom Row: High-Contrast Secondary Status + Tier Glyph & Velocity / Anomaly Delta */}
                        <div className="flex items-center justify-between gap-1 text-xs mt-0.5">
                          <span className="text-white/75 truncate">{primaryLabel}</span>
                          {rightMetricText && (
                            <span
                              title={
                                !matchedAnomaly && velInfo
                                  ? `Overall slope since ${velInfo.sinceLabel}`
                                  : undefined
                              }
                              className={`inline-flex items-center gap-0.5 font-semibold tabular-nums whitespace-nowrap shrink-0 ${rightMetricColor}`}
                            >
                              {!matchedAnomaly && sev === "healthy" && (
                                <TierIcon
                                  className="h-3.5 w-3.5 shrink-0"
                                  strokeWidth={2}
                                  aria-hidden="true"
                                />
                              )}
                              <span>{rightMetricText}</span>
                            </span>
                          )}
                        </div>
                      </button>
                    );
                  })}

                  {/* Balanced 14th Grid Cell: Exact same flex geometry as coral tiles */}
                  {showTrailingEmptySlot && (
                    <button
                      type="button"
                      onClick={() => onOpenReplantModal()}
                      title="Open Replant dialog to record a new coral cycle on an existing or open slot"
                      className="tap-clean group flex flex-col justify-between gap-1 rounded-xl border border-dashed border-[var(--color-border-strong)]/65 hover:border-[var(--color-accent-solid)]/70 bg-transparent hover:bg-[var(--color-accent-subtle)]/35 px-2.5 py-1.5 text-left min-h-[56px] transition-[background-color,border-color,transform] duration-150 ease-out active:scale-[0.96] cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--color-accent-solid)]"
                    >
                      <div className="flex items-center justify-between gap-1.5 w-full">
                        <span className="text-[0.8125rem] font-semibold text-white/80 group-hover:text-[var(--color-accent-text)] transition-colors duration-150">
                          Empty Slot
                        </span>
                        <Plus
                          className="h-3.5 w-3.5 text-[var(--color-accent-text)] shrink-0"
                          strokeWidth={1.75}
                        />
                      </div>
                      <div className="flex items-center justify-between gap-1 text-xs mt-0.5">
                        <span className="text-white/75 group-hover:text-white/90 truncate transition-colors duration-150">
                          Record Replant
                        </span>
                      </div>
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </Card>
  );
}
