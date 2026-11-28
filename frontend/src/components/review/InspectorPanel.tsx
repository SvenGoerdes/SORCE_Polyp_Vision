import { useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  Bot,
  CheckCircle2,
  Cloud,
  Flag,
  Ruler,
  XCircle,
} from "lucide-react";
import type {
  CoralSlot,
  HealthCondition,
  MeasurementDetail,
} from "../../lib/types";
import {
  confidenceTier,
  formatPercent,
  formatSegModelBadge,
  rulerTypeLabel,
} from "../../lib/format";
import { Badge } from "../ui/Badge";
import { Button } from "../ui/Button";
import { Select } from "../ui/Select";
import { HealthChips } from "./HealthChips";
import { TriageCard } from "./TriageCard";
import { GeminiAssistCard } from "./GeminiAssistCard";

export interface InspectorPanelProps {
  measurement: MeasurementDetail;
  slots: CoralSlot[];
  conditions: HealthCondition[];
  onConditionsChange: (next: HealthCondition[]) => void;
  notes: string;
  onNotesChange: (next: string) => void;
  onSlotChange: (slotId: number) => void;
  reidConfidence?: number | null;
  samPointCount?: number;
  onActivateRulerTool?: () => void;
  onRunTriage: () => void;
  isTriageRunning: boolean;
  triageError: string | null;
  onRunGemini: () => void;
  isGeminiRunning: boolean;
  geminiOfflineNotice: string | null;
  onAcceptAndNext: () => void;
  onNextCoral: () => void;
  onFlag: () => void;
  onExclude: () => void;
  isSaving: boolean;
}

export function InspectorPanel({
  measurement,
  slots,
  conditions,
  onConditionsChange,
  notes,
  onNotesChange,
  onSlotChange,
  reidConfidence = null,
  samPointCount = 0,
  onActivateRulerTool,
  onRunTriage,
  isTriageRunning,
  triageError,
  onRunGemini,
  isGeminiRunning,
  geminiOfflineNotice,
  onAcceptAndNext,
  onNextCoral,
  onFlag,
  onExclude,
  isSaving,
}: InspectorPanelProps) {
  const [assistTab, setAssistTab] = useState<"triage" | "gemini">("triage");

  const areaDisplay =
    measurement.area_cm2 != null ? measurement.area_cm2.toFixed(2) : "—";

  const showMediumRulerWarning =
    measurement.ruler_confidence != null &&
    !measurement.is_ruler_manual &&
    measurement.ruler_confidence < 0.8;

  const uncertaintyCm2 =
    showMediumRulerWarning &&
    measurement.area_cm2 != null &&
    measurement.ruler_confidence != null
      ? measurement.area_cm2 * (1 - measurement.ruler_confidence) * 0.14
      : null;

  const isSamActive = samPointCount > 0;
  const isSamRefined =
    isSamActive || measurement.is_mask_edited || measurement.seg_model === "sam2";
  const maskProvenanceLabel = isSamActive
    ? `SAM 2.1 Refined (${samPointCount} pt)`
    : isSamRefined
      ? "SAM 2.1 Refined"
      : formatSegModelBadge(measurement.seg_model, false);

  const filenameHint = measurement.filename.match(/^([A-Z]\d+)\b/i)?.[1]?.toUpperCase() ?? null;
  const hasFilenameMismatch = Boolean(
    filenameHint &&
      measurement.slot_code &&
      filenameHint !== measurement.slot_code.toUpperCase()
  );
  const showProvenanceLine = hasFilenameMismatch || reidConfidence != null;

  return (
    <aside className="surface-card flex h-full min-h-0 w-full flex-col rounded-2xl overflow-hidden">
      {/* Scrollable Inspector Body — crisp 13px-14px readable labels */}
      <div className="overscroll-contain flex-1 min-h-0 overflow-y-auto p-2 space-y-1.5">
        {/* Coral Slot Selector Header */}
        <div className="space-y-1">
          <div className="flex items-center justify-between gap-2">
            <label
              htmlFor="inspector-slot-select"
              className="text-xs font-semibold uppercase tracking-[0.05em] text-[var(--color-text-muted)]"
            >
              Coral Fragment
            </label>
            <span className="text-[13px] font-sans tabular-nums text-[var(--color-text-secondary)]">
              {measurement.dive_date}
            </span>
          </div>

          {slots.length > 0 ? (
            <Select
              id="inspector-slot-select"
              value={measurement.slot_id ?? ""}
              onChange={(e) => {
                const v = Number(e.target.value);
                if (Number.isFinite(v) && v > 0) onSlotChange(v);
              }}
              className="rounded-xl px-2.5 py-1.5 text-base sm:text-sm font-semibold"
            >
              {!measurement.slot_id && <option value="">Unassigned Slot</option>}
              {slots.map((s) => (
                <option key={s.id} value={s.id}>
                  Coral {s.slot_code} · {s.structure_name}
                  {s.replant_cycle > 1 ? ` (Cycle ${s.replant_cycle})` : ""}
                </option>
              ))}
            </Select>
          ) : (
            <div className="text-sm font-semibold text-[var(--color-text-primary)]">
              Coral {measurement.slot_code || measurement.filename}
            </div>
          )}

          {showProvenanceLine && (
            <div className="flex items-center justify-between gap-1.5 px-0.5 text-[11px] leading-4 text-[var(--color-text-muted)] tabular-nums">
              <span className="truncate" title={measurement.filename}>
                Source: <span className="text-slate-300">{measurement.filename}</span>
                {reidConfidence != null && (
                  <>
                    {" "}· Re-ID{" "}
                    <span className="font-medium text-slate-200">
                      {formatPercent(reidConfidence, 0)}
                    </span>
                  </>
                )}
              </span>
              {hasFilenameMismatch && filenameHint && (
                <span
                  title={`Source filename tag ${filenameHint} differs from assigned slot ${measurement.slot_code}`}
                  className="shrink-0 rounded bg-amber-500/12 border border-amber-400/30 px-1.5 py-0 text-[10px] font-medium text-amber-200 whitespace-nowrap"
                >
                  Tag {filenameHint} ≠ {measurement.slot_code}
                </span>
              )}
            </div>
          )}
        </div>

        {/* Hero Planar Area Readout Card (standardized 2 decimals) */}
        <div className="surface-elevated rounded-xl px-2.5 py-2 text-center">
          <div className="flex items-baseline justify-center gap-1.5 tabular-nums flex-wrap">
            <span className="text-[1.75rem] font-bold leading-none tracking-[-0.02em] text-[var(--color-text-primary)]">
              {areaDisplay}
            </span>
            <span className="text-base font-semibold text-[var(--color-accent-text)]">
              cm²
            </span>
            {uncertaintyCm2 != null && (
              <span
                className="text-xs font-medium text-[var(--color-text-muted)] tabular-nums"
                title="Estimated planar area uncertainty from automatic ruler confidence"
              >
                ± {uncertaintyCm2.toFixed(1)} cm²
              </span>
            )}
          </div>

          {/* Line 1: Clean scale & ruler type (zero dangling middot!) */}
          <div className="mt-1.5 flex items-center justify-center gap-1.5 text-[13px] text-[var(--color-text-secondary)] tabular-nums">
            <Ruler className="h-3.5 w-3.5 text-[var(--color-text-muted)] shrink-0" strokeWidth={1.5} />
            <span>
              {measurement.px_per_cm != null
                ? `${measurement.px_per_cm.toFixed(1)} px/cm`
                : "No scale"}
            </span>
            <span aria-hidden="true">·</span>
            <span>{rulerTypeLabel(measurement.ruler_type)}</span>
          </div>

          {/* Line 2: Ruler confidence tier pill + Dynamic Mask Provenance */}
          <div className="mt-1 flex items-center justify-center gap-1.5 text-xs text-[var(--color-text-muted)] tabular-nums flex-nowrap whitespace-nowrap">
            {measurement.ruler_confidence != null && !measurement.is_ruler_manual && (() => {
              const tier = confidenceTier(measurement.ruler_confidence);
              return (
                <>
                  <Badge tone={tier.tone} className="px-2 py-0.5 text-[11px] shrink-0">
                    Ruler {formatPercent(measurement.ruler_confidence, 0)} · {tier.label}
                  </Badge>
                  <span aria-hidden="true">·</span>
                </>
              );
            })()}
            <span
              className={
                isSamRefined
                  ? "text-xs font-medium text-[var(--color-accent-text)]"
                  : "text-xs text-[var(--color-text-secondary)]"
              }
            >
              {maskProvenanceLabel}
            </span>
            {measurement.is_ruler_manual && (
              <>
                <span aria-hidden="true">·</span>
                <span className="text-[var(--color-accent-text)] font-medium">Manual Scale</span>
              </>
            )}
          </div>

          {/* Compact Scientific Ruler Confidence Warning + 1-Click Recalibrate */}
          {showMediumRulerWarning && (
            <div className="mt-1.5 flex items-center justify-between gap-2 rounded-lg bg-amber-500/10 border border-amber-400/25 px-2 py-1 text-left">
              <span className="inline-flex items-center gap-1.5 min-w-0 text-[11px] leading-tight text-amber-200 whitespace-nowrap">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-300" strokeWidth={1.75} />
                <span>Verify ruler before export</span>
              </span>
              {onActivateRulerTool && (
                <button
                  type="button"
                  onClick={onActivateRulerTool}
                  className="tap-clean shrink-0 rounded-md bg-transparent hover:bg-amber-400/10 border border-amber-400/45 px-2 py-0.5 text-[11px] font-semibold text-amber-200 transition-colors duration-150 cursor-pointer whitespace-nowrap"
                >
                  Recalibrate
                </button>
              )}
            </div>
          )}
        </div>

        {/* Kara's 9 Multi-Label Health Chips */}
        <HealthChips
          selected={conditions}
          onChange={onConditionsChange}
          disabled={isSaving}
        />

        {/* Combined 2-Tab AI Assist Card: Offline Qwen3-4B | Gemini ~87 KB */}
        <section className="rounded-xl bg-[var(--color-bg-elevated)]/65 border border-[var(--color-border-subtle)] p-2 space-y-2">
          <div
            role="tablist"
            aria-label="Measurement decision assistance"
            className="grid grid-cols-2 gap-1 rounded-lg bg-[var(--color-bg-page)] p-0.5 border border-[var(--color-border-subtle)]"
          >
            <button
              type="button"
              role="tab"
              aria-selected={assistTab === "triage"}
              onClick={() => setAssistTab("triage")}
              className={[
                "tap-clean inline-flex items-center justify-center gap-1 rounded-md px-1.5 py-1 text-[11px] font-semibold whitespace-nowrap cursor-pointer transition-[background-color,color] duration-150",
                assistTab === "triage"
                  ? "bg-[var(--color-bg-hover)] text-[var(--color-accent-text)] shadow-[0_0_0_1px_oklch(1_0_0/0.08)]"
                  : "text-slate-300 hover:text-white",
              ].join(" ")}
            >
              <Bot className="h-3.5 w-3.5 shrink-0" strokeWidth={1.75} />
              <span>Offline Qwen3-4B</span>
            </button>

            <button
              type="button"
              role="tab"
              aria-selected={assistTab === "gemini"}
              onClick={() => setAssistTab("gemini")}
              className={[
                "tap-clean inline-flex items-center justify-center gap-1 rounded-md px-1.5 py-1 text-[11px] font-semibold whitespace-nowrap cursor-pointer transition-[background-color,color] duration-150",
                assistTab === "gemini"
                  ? "bg-[var(--color-bg-hover)] text-[var(--color-accent-text)] shadow-[0_0_0_1px_oklch(1_0_0/0.08)]"
                  : "text-slate-300 hover:text-white",
              ].join(" ")}
            >
              <Cloud className="h-3.5 w-3.5 shrink-0" strokeWidth={1.75} />
              <span>Gemini ~87 KB</span>
            </button>
          </div>

          {assistTab === "triage" ? (
            <TriageCard
              embedded
              notes={notes}
              onNotesChange={onNotesChange}
              selectedConditions={conditions}
              triageResult={measurement.triage_result}
              onRunTriage={onRunTriage}
              onApplySuggestedTags={(tags) => onConditionsChange(tags)}
              isRunning={isTriageRunning}
              errorMessage={triageError}
            />
          ) : (
            <GeminiAssistCard
              embedded
              geminiResult={measurement.gemini_result}
              onRunGemini={onRunGemini}
              onApplyTags={(tags) => {
                const merged = Array.from(new Set([...conditions, ...tags]));
                onConditionsChange(merged);
              }}
              isRunning={isGeminiRunning}
              offlineNotice={geminiOfflineNotice}
            />
          )}
        </section>
      </div>

      {/* Sticky shrink-0 Action Footer — EXACTLY ONE Filled Ocean Teal Primary CTA */}
      <div className="shrink-0 border-t border-[var(--color-border-subtle)] bg-[var(--color-bg-surface)] p-2 space-y-1.5">
        <div className="grid grid-cols-2 gap-2">
          <Button
            size="sm"
            variant="secondary"
            disabled={isSaving}
            onClick={onFlag}
            leadingIcon={<Flag className="h-3.5 w-3.5 text-[var(--color-status-warning)]" strokeWidth={1.75} />}
          >
            Flag <kbd className="ml-0.5 text-[0.6875rem] opacity-70">[F]</kbd>
          </Button>
          <Button
            size="sm"
            variant="secondary"
            disabled={isSaving}
            onClick={onExclude}
            leadingIcon={<XCircle className="h-3.5 w-3.5 text-[var(--color-status-danger)]" strokeWidth={1.75} />}
          >
            Exclude <kbd className="ml-0.5 text-[0.6875rem] opacity-70">[X]</kbd>
          </Button>
        </div>

        {measurement.review_status === "accepted" ? (
          <div className="flex items-center gap-2">
            <div className="flex-1 inline-flex items-center justify-center gap-1.5 min-h-10 rounded-lg bg-emerald-500/15 border border-emerald-400/30 px-3 text-sm font-semibold text-emerald-300">
              <CheckCircle2 className="h-4 w-4 shrink-0" strokeWidth={2} />
              <span>Accepted</span>
            </div>
            <Button
              size="md"
              variant="secondary"
              disabled={isSaving}
              onClick={onNextCoral}
              trailingIcon={<ArrowRight className="h-4 w-4" strokeWidth={1.75} />}
            >
              Next Coral
            </Button>
          </div>
        ) : (
          <Button
            size="md"
            variant="primary"
            disabled={isSaving}
            onClick={onAcceptAndNext}
            className="w-full"
            leadingIcon={<CheckCircle2 className="h-4 w-4" strokeWidth={2} />}
          >
            Accept &amp; Next <kbd className="ml-0.5 text-xs opacity-75">[A]</kbd>
          </Button>
        )}
      </div>
    </aside>
  );
}
