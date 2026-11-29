import React, { useMemo, useRef, useState } from "react";
import {
  AlertOctagon,
  ArrowRight,
  ArrowUpRight,
  ChevronDown,
  ChevronUp,
  Loader2,
  RefreshCw,
  Sparkles,
  Square,
  Volume2,
} from "lucide-react";
import type {
  AnalyticsAnomaly,
  AnalyticsKpis,
  DiveBriefResponse,
  SurvivalMatrixItem,
} from "../../lib/types";
import { formatMs } from "../../lib/format";
import { Button } from "../ui/Button";
import { Card } from "../ui/Card";
import { speak } from "../../lib/voice";

/** Brief as plain sentences for text-to-speech, with units spelled out. */
function briefToSpeech(brief: DiveBriefResponse): string {
  const lines = [brief.headline, ...brief.action_items.map((a) => `${a.priority} priority: ${a.action}`)];
  return lines
    .filter(Boolean)
    .join(". ")
    .replace(/cm(2|²)\/(month|mo)\b/gi, "square centimeters per month")
    .replace(/cm(2|²)/gi, "square centimeters")
    .replace(/\.\./g, ".");
}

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

function priorityMeta(priority: string): {
  label: string;
  textClass: string;
  cardBorderClass: string;
} {
  switch (priority.toLowerCase()) {
    case "critical":
    case "high":
    case "urgent":
      return {
        label: priority.toLowerCase() === "critical" ? "Critical" : "High",
        textClass: "text-rose-400",
        cardBorderClass: "border-l-2 border-l-rose-400/70",
      };
    case "medium":
      return {
        label: "Medium",
        textClass: "text-amber-300",
        cardBorderClass: "border-l-2 border-l-amber-400/70",
      };
    case "low":
    default:
      return {
        label: priority.toLowerCase() === "positive" ? "Positive" : "Low",
        textClass: "text-slate-300",
        cardBorderClass: "border-l-2 border-l-emerald-400/60",
      };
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
  const [speechState, setSpeechState] = useState<"idle" | "loading" | "playing">("idle");
  const [speechError, setSpeechError] = useState<string | null>(null);
  const audio = useRef<HTMLAudioElement | null>(null);

  // Optional online read-aloud (Gradium), e.g. for the team on the boat before the dive.
  const toggleListen = async () => {
    setSpeechError(null);
    if (speechState === "playing") {
      audio.current?.pause();
      setSpeechState("idle");
      return;
    }
    if (!brief) return;
    setSpeechState("loading");
    try {
      audio.current = await speak(briefToSpeech(brief));
      audio.current.onended = () => setSpeechState("idle");
      setSpeechState("playing");
    } catch (err) {
      setSpeechState("idle");
      setSpeechError(err instanceof Error ? err.message : "Read-aloud failed.");
    }
  };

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

  const flaggedCount = flaggedTargets.length;

  const meanVelocityStr =
    kpis != null
      ? `${kpis.mean_growth_cm2_per_month > 0 ? "+" : kpis.mean_growth_cm2_per_month < 0 ? "−" : ""}${Math.abs(kpis.mean_growth_cm2_per_month).toFixed(1)} cm²/mo`
      : null;

  return (
    <Card padding="none" className="rounded-2xl p-3 flex flex-col justify-between gap-2 h-full">
      <div className="space-y-2 min-w-0">
        {/* Compact Header: Title + Subtle Local Latency + Secondary Refresh Button */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 min-w-0">
            <Sparkles
              className="h-4 w-4 text-[var(--color-accent-text)] shrink-0"
              strokeWidth={1.5}
            />
            <h2 className="text-[0.9375rem] font-semibold tracking-[-0.01em] text-[var(--color-text-primary)] whitespace-nowrap">
              Offline Dive-Team Briefing
            </h2>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {brief && (
              <span className="text-xs text-[var(--color-text-muted)] tabular-nums whitespace-nowrap">
                {formatMs(brief.latency_ms)} · Local
              </span>
            )}
            {brief && (
              <Button
                variant="secondary"
                size="sm"
                className="min-h-7 px-2.5 py-1 text-xs"
                disabled={speechState === "loading"}
                onClick={toggleListen}
                title="Read the briefing aloud (online, Gradium)"
                leadingIcon={
                  speechState === "loading" ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={1.75} />
                  ) : speechState === "playing" ? (
                    <Square className="h-3 w-3" strokeWidth={2.25} />
                  ) : (
                    <Volume2 className="h-3.5 w-3.5" strokeWidth={1.5} />
                  )
                }
              >
                {speechState === "playing" ? "Stop" : "Listen"}
              </Button>
            )}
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
        </div>

        {speechError && (
          <p className="text-xs text-[var(--color-status-danger)]">{speechError}</p>
        )}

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
                      const pMeta = priorityMeta(item.priority);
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
                                  className={`text-xs font-semibold leading-none whitespace-nowrap ${pMeta.textClass}`}
                                >
                                  {pMeta.label}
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
            Open Export
          </Button>
        )}
      </div>
    </Card>
  );
}
