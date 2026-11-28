import {
  Cloud,
  Info,
  Loader2,
  Ruler,
  WifiOff,
} from "lucide-react";
import type { GeminiAssistResult, HealthCondition } from "../../lib/types";
import {
  formatMs,
  formatPercent,
  getConditionMeta,
  humanizeDomainText,
  rulerTypeLabel,
} from "../../lib/format";
import { Badge } from "../ui/Badge";
import { Button } from "../ui/Button";

export interface GeminiAssistCardProps {
  geminiResult: GeminiAssistResult | null;
  onRunGemini: () => void;
  onApplyTags: (tags: HealthCondition[]) => void;
  isRunning?: boolean;
  offlineNotice?: string | null;
  embedded?: boolean;
}

export function GeminiAssistCard({
  geminiResult,
  onRunGemini,
  onApplyTags,
  isRunning = false,
  offlineNotice,
  embedded = false,
}: GeminiAssistCardProps) {
  return (
    <div
      className={
        embedded
          ? "space-y-2"
          : "rounded-xl bg-[var(--color-bg-elevated)]/65 border border-[var(--color-border-subtle)] p-2.5 space-y-2"
      }
    >
      <p className="text-xs leading-relaxed text-[var(--color-text-secondary)]">
        Optional cloud check sends a single compressed{" "}
        <span className="tabular-nums font-medium text-[var(--color-text-primary)]">~87 KB</span>{" "}
        JPEG for health &amp; ruler second opinion.
      </p>

      <Button
        size="sm"
        variant="secondary"
        onClick={onRunGemini}
        disabled={isRunning}
        className="w-full"
        leadingIcon={
          isRunning ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={2} />
          ) : (
            <Cloud className="h-3.5 w-3.5 text-[var(--color-accent-text)]" strokeWidth={1.75} />
          )
        }
      >
        {isRunning ? "Contacting Gemini 4 Carbon…" : "Ask Gemini 4 Carbon (~87 KB)"}
      </Button>

      {offlineNotice && (
        <div className="rounded-lg bg-[var(--color-bg-page)]/85 border border-[var(--color-border-strong)] px-2.5 py-2 flex items-start gap-2 text-xs text-[var(--color-text-secondary)] animate-enter-soft">
          <WifiOff className="h-3.5 w-3.5 shrink-0 mt-0.5 text-[var(--color-status-warning)]" strokeWidth={1.75} />
          <span className="leading-relaxed">{offlineNotice}</span>
        </div>
      )}

      {geminiResult && (
        <div className="rounded-lg bg-[var(--color-bg-page)]/85 border border-[var(--color-border-subtle)] p-2.5 space-y-2 animate-enter-soft">
          <div className="flex items-center justify-between gap-2 text-[0.6875rem] tabular-nums text-[var(--color-text-muted)]">
            <span className="font-medium text-[var(--color-text-secondary)] whitespace-nowrap">
              {geminiResult.model_name} · {geminiResult.payload_kb.toFixed(1)} KB
            </span>
            <span className="whitespace-nowrap shrink-0">
              {formatPercent(geminiResult.confidence, 0)} · {formatMs(geminiResult.latency_ms)}
            </span>
          </div>

          {geminiResult.notes && (
            <p className="text-[13px] text-[var(--color-text-secondary)] leading-relaxed">
              {humanizeDomainText(geminiResult.notes)}
            </p>
          )}

          {geminiResult.ruler_px_per_cm && (
            <div className="flex items-center gap-1.5 text-xs text-[var(--color-text-secondary)] tabular-nums">
              <Ruler className="h-3.5 w-3.5 text-[var(--color-accent-text)]" strokeWidth={1.5} />
              <span>
                Ruler: {rulerTypeLabel(geminiResult.ruler_type)} ·{" "}
                {geminiResult.ruler_px_per_cm.toFixed(1)} px/cm
              </span>
            </div>
          )}

          {geminiResult.conditions.length > 0 && (
            <div className="flex items-center justify-between gap-2 pt-1.5 border-t border-[var(--color-border-subtle)]/70 flex-wrap">
              <div className="flex flex-wrap gap-1">
                {geminiResult.conditions.map((c) => {
                  const meta = getConditionMeta(c);
                  return (
                    <Badge key={c} tone={meta.tone}>
                      {meta.shortLabel}
                    </Badge>
                  );
                })}
              </div>
              <button
                type="button"
                onClick={() => onApplyTags(geminiResult.conditions)}
                className="tap-clean px-2.5 py-1 rounded-md border border-[var(--color-accent-solid)]/35 bg-[var(--color-accent-solid)]/10 text-[var(--color-accent-text)] hover:bg-[var(--color-accent-solid)]/18 text-xs font-semibold whitespace-nowrap cursor-pointer transition-colors duration-150"
              >
                Apply Tags
              </button>
            </div>
          )}

          {geminiResult.needs_manual_review && (
            <div className="flex items-center gap-1.5 text-xs text-[var(--color-status-warning)]">
              <Info className="h-3.5 w-3.5 shrink-0" strokeWidth={1.75} />
              <span>Gemini recommends manual visual confirmation.</span>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
