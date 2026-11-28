import React from "react";

export type BadgeTone = "neutral" | "accent" | "success" | "warning" | "danger";

export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  tone?: BadgeTone;
  /** Kept for API compatibility; all non-CTA status badges render as refined translucent pills so solid fill is reserved exclusively for the single primary CTA per view. */
  filled?: boolean;
  icon?: React.ReactNode;
}

const TRANSLUCENT_TONE: Record<BadgeTone, string> = {
  neutral:
    "bg-[var(--color-bg-elevated)] text-[var(--color-text-secondary)] border border-[var(--color-border-subtle)]",
  accent:
    "bg-[var(--color-accent-solid)]/14 text-[var(--color-accent-text)] border border-[var(--color-accent-solid)]/35",
  success:
    "bg-emerald-500/15 text-emerald-300 border border-emerald-400/30",
  warning:
    "bg-amber-500/15 text-amber-300 border border-amber-400/30",
  danger:
    "bg-rose-500/15 text-rose-300 border border-rose-400/30",
};

const EMPHASIZED_TONE: Record<BadgeTone, string> = {
  neutral:
    "bg-[var(--color-bg-hover)] text-[var(--color-text-primary)] border border-[var(--color-border-strong)]",
  accent:
    "bg-[var(--color-accent-solid)]/18 text-[var(--color-accent-text)] border border-[var(--color-accent-solid)]/45",
  success:
    "bg-emerald-500/18 text-emerald-300 border border-emerald-400/35",
  warning:
    "bg-amber-500/18 text-amber-300 border border-amber-400/35",
  danger:
    "bg-rose-500/18 text-rose-300 border border-rose-400/35",
};

export function Badge({
  tone = "neutral",
  filled = false,
  icon,
  className = "",
  children,
  ...rest
}: BadgeProps) {
  return (
    <span
      className={[
        "inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-semibold leading-none whitespace-nowrap tabular-nums",
        filled ? EMPHASIZED_TONE[tone] : TRANSLUCENT_TONE[tone],
        className,
      ]
        .filter(Boolean)
        .join(" ")}
      {...rest}
    >
      {icon && <span className="inline-flex shrink-0 items-center">{icon}</span>}
      {children}
    </span>
  );
}
