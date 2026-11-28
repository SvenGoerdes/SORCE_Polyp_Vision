import { Check, Square } from "lucide-react";
import type { HealthCondition } from "../../lib/types";
import { HEALTH_CONDITIONS } from "../../lib/format";

export interface HealthChipsProps {
  selected: HealthCondition[];
  onChange: (next: HealthCondition[]) => void;
  disabled?: boolean;
}

export function HealthChips({ selected, onChange, disabled = false }: HealthChipsProps) {
  const toggle = (id: HealthCondition) => {
    if (disabled) return;
    if (selected.includes(id)) {
      onChange(selected.filter((c) => c !== id));
    } else {
      onChange([...selected, id]);
    }
  };

  const activeStyle = (tone: "success" | "warning" | "danger" | "neutral") => {
    switch (tone) {
      case "success":
        return "ring-2 ring-emerald-400/45 bg-emerald-500/20 text-emerald-200 border-emerald-400/50 font-semibold";
      case "warning":
        return "ring-2 ring-amber-400/45 bg-amber-500/20 text-amber-200 border-amber-400/50 font-semibold";
      case "danger":
        return "ring-2 ring-rose-400/45 bg-rose-500/20 text-rose-200 border-rose-400/50 font-semibold";
      case "neutral":
      default:
        return "ring-2 ring-[var(--color-accent-solid)]/45 bg-[var(--color-accent-solid)]/18 text-[var(--color-accent-text)] border-[var(--color-accent-solid)]/50 font-semibold";
    }
  };

  return (
    <div>
      <div className="flex items-center justify-between mb-2">
        <span className="text-[13px] font-semibold text-[var(--color-text-primary)]">
          Condition <span className="font-normal text-[var(--color-text-muted)]">(Multi-Label)</span>
        </span>
        <span className="text-xs tabular-nums text-[var(--color-text-muted)]">
          {selected.length}/{HEALTH_CONDITIONS.length} selected
        </span>
      </div>

      <div className="flex flex-wrap gap-x-1.5 gap-y-2" role="group" aria-label="Coral health conditions">
        {HEALTH_CONDITIONS.map((cond) => {
          const isActive = selected.includes(cond.id);
          return (
            <button
              key={cond.id}
              type="button"
              aria-pressed={isActive}
              disabled={disabled}
              onClick={() => toggle(cond.id)}
              className={[
                "tap-clean inline-flex items-center gap-1 min-h-[30px] rounded-full px-2.5 py-1 text-[13px] leading-none border cursor-pointer",
                "transition-[background-color,border-color,color,transform] duration-150 active:scale-[0.96]",
                "disabled:opacity-50 disabled:pointer-events-none",
                isActive
                  ? activeStyle(cond.tone)
                  : "bg-[var(--color-bg-elevated)] text-slate-200 border-white/15 hover:border-[var(--color-border-strong)] hover:text-white",
              ].join(" ")}
            >
              {isActive ? (
                <Check className="h-3.5 w-3.5 shrink-0" strokeWidth={2.25} />
              ) : (
                <Square className="h-3 w-3 text-slate-400/80 shrink-0" strokeWidth={1.75} />
              )}
              <span>{cond.label}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
