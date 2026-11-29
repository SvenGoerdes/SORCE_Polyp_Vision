import { useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Loader2,
  Mic,
  ShieldAlert,
  Sparkles,
  Square,
} from "lucide-react";
import type { HealthCondition, TriageResult } from "../../lib/types";
import {
  formatMs,
  formatSlmEngineLabel,
  formatTriagePriority,
  getConditionMeta,
  humanizeDomainText,
  triageDecisionLabel,
} from "../../lib/format";
import { Badge } from "../ui/Badge";
import { Button } from "../ui/Button";
import { startRecording, transcribe, type Recording } from "../../lib/voice";

export interface TriageCardProps {
  notes: string;
  onNotesChange: (next: string) => void;
  selectedConditions?: HealthCondition[];
  triageResult: TriageResult | null;
  onRunTriage: () => void;
  onApplySuggestedTags: (tags: HealthCondition[]) => void;
  isRunning?: boolean;
  errorMessage?: string | null;
  embedded?: boolean;
}

export function TriageCard({
  notes,
  onNotesChange,
  selectedConditions = [],
  triageResult,
  onRunTriage,
  onApplySuggestedTags,
  isRunning = false,
  errorMessage,
  embedded = false,
}: TriageCardProps) {
  const [voiceState, setVoiceState] = useState<"idle" | "recording" | "transcribing">("idle");
  const [voiceError, setVoiceError] = useState<string | null>(null);
  const recording = useRef<Recording | null>(null);

  // Optional online dictation (Gradium): tap to record, tap again to append the transcript to the notes.
  const toggleDictation = async () => {
    setVoiceError(null);
    try {
      if (voiceState === "idle") {
        recording.current = await startRecording();
        setVoiceState("recording");
      } else if (voiceState === "recording" && recording.current) {
        setVoiceState("transcribing");
        const text = await transcribe(await recording.current.stop());
        recording.current = null;
        if (text) onNotesChange(notes.trim() ? `${notes.trim()} ${text}` : text);
        setVoiceState("idle");
      }
    } catch (err) {
      recording.current = null;
      setVoiceState("idle");
      setVoiceError(err instanceof Error ? err.message : "Dictation failed.");
    }
  };

  const decisionMeta = triageResult ? triageDecisionLabel(triageResult.decision) : null;
  const engineLabel = triageResult ? formatSlmEngineLabel(triageResult.engine) : null;
  const allTagsApplied = Boolean(
    triageResult &&
      triageResult.conditions.length > 0 &&
      triageResult.conditions.every((tag) => selectedConditions.includes(tag))
  );

  return (
    <div
      className={
        embedded
          ? "space-y-1.5"
          : "rounded-xl bg-[var(--color-bg-elevated)]/65 border border-[var(--color-border-subtle)] p-2 space-y-1.5"
      }
    >
      {/* Optional Field Notes, typed or dictated (online, Gradium) */}
      <div className="flex items-stretch gap-1.5">
        <textarea
          rows={1}
          value={notes}
          onChange={(e) => onNotesChange(e.target.value)}
          placeholder="Optional field notes…"
          aria-label="Optional field notes"
          className="field-input w-full resize-none rounded-lg px-2.5 py-1.5 text-base sm:text-xs leading-snug"
        />
        <button
          type="button"
          onClick={toggleDictation}
          disabled={voiceState === "transcribing"}
          title={voiceState === "recording" ? "Stop and transcribe" : "Dictate field note (online, Gradium)"}
          aria-label={voiceState === "recording" ? "Stop dictation" : "Dictate field note"}
          className={`tap-clean shrink-0 inline-flex items-center justify-center w-8 rounded-lg border transition-colors duration-150 cursor-pointer ${
            voiceState === "recording"
              ? "border-rose-400/60 bg-rose-500/15 text-rose-300 animate-pulse"
              : "border-white/15 text-slate-300 hover:bg-white/[0.06]"
          }`}
        >
          {voiceState === "transcribing" ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={2} />
          ) : voiceState === "recording" ? (
            <Square className="h-3 w-3" strokeWidth={2.5} />
          ) : (
            <Mic className="h-3.5 w-3.5" strokeWidth={1.75} />
          )}
        </button>
      </div>
      {voiceError && (
        <p className="text-xs text-[var(--color-status-danger)] flex items-center gap-1.5">
          <AlertTriangle className="h-3.5 w-3.5 shrink-0" strokeWidth={1.75} />
          <span>{voiceError}</span>
        </p>
      )}

      <Button
        size="sm"
        variant="ghost"
        onClick={onRunTriage}
        disabled={isRunning}
        className="w-full border border-white/15 bg-transparent hover:bg-white/[0.06] text-slate-200"
        leadingIcon={
          isRunning ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={2} />
          ) : (
            <Sparkles className="h-3.5 w-3.5 text-[var(--color-accent-text)]" strokeWidth={1.75} />
          )
        }
      >
        {isRunning ? "Running Offline Triage…" : "Run Offline Triage"}
      </Button>

      {errorMessage && (
        <p className="text-xs text-[var(--color-status-danger)] flex items-center gap-1.5">
          <AlertTriangle className="h-3.5 w-3.5 shrink-0" strokeWidth={1.75} />
          <span>{errorMessage}</span>
        </p>
      )}

      {triageResult && decisionMeta && (
        <div className="rounded-lg bg-[var(--color-bg-page)]/85 border border-[var(--color-border-subtle)] p-2 space-y-1.5 animate-enter-soft">
          {/* Single non-wrapping header row: FULL untruncated decision pill + Latency */}
          <div className="flex items-center justify-between gap-1.5 flex-wrap">
            <Badge
              tone={decisionMeta.tone}
              className="px-2 py-0.5 text-[11px] shrink-0"
              icon={
                decisionMeta.tone === "success" ? (
                  <CheckCircle2 className="h-3 w-3" strokeWidth={2} />
                ) : decisionMeta.tone === "danger" ? (
                  <ShieldAlert className="h-3 w-3" strokeWidth={2} />
                ) : (
                  <AlertTriangle className="h-3 w-3" strokeWidth={2} />
                )
              }
            >
              {decisionMeta.label} · {formatTriagePriority(triageResult.priority)}
            </Badge>

            <span className="text-[11px] font-medium whitespace-nowrap tabular-nums shrink-0 text-[var(--color-text-secondary)]">
              {formatMs(triageResult.latency_ms)} · Local
            </span>
          </div>

          <p className="text-xs leading-snug text-pretty text-[var(--color-text-secondary)]">
            {humanizeDomainText(triageResult.reason)}
          </p>

          <div className="flex items-center justify-between gap-1.5 pt-1 border-t border-[var(--color-border-subtle)]/70 flex-wrap">
            <span className="text-xs font-medium text-[var(--color-text-muted)]">
              {engineLabel}
            </span>

            {triageResult.conditions.length > 0 && (
              <div className="flex items-center gap-1.5 flex-wrap">
                <div className="flex flex-wrap gap-1">
                  {triageResult.conditions.map((c) => {
                    const meta = getConditionMeta(c);
                    return (
                      <span
                        key={c}
                        title="Suggested condition preview — click Apply Tags to save"
                        className="rounded-md border border-dashed border-emerald-400/45 bg-emerald-500/10 px-1.5 py-0.5 text-xs font-medium text-emerald-300"
                      >
                        {meta.label}
                      </span>
                    );
                  })}
                </div>
                {allTagsApplied ? (
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md border border-emerald-400/30 bg-emerald-500/12 text-emerald-300 text-xs font-medium whitespace-nowrap">
                    <Check className="h-3 w-3 shrink-0" strokeWidth={2.25} />
                    <span>Tags Applied</span>
                  </span>
                ) : (
                  <button
                    type="button"
                    onClick={() => onApplySuggestedTags(triageResult.conditions)}
                    className="tap-clean px-2.5 py-1 rounded-md border border-[var(--color-accent-solid)]/35 bg-[var(--color-accent-solid)]/10 text-[var(--color-accent-text)] hover:bg-[var(--color-accent-solid)]/18 text-xs font-semibold whitespace-nowrap cursor-pointer transition-colors duration-150"
                  >
                    Apply Tags
                  </button>
                )}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
