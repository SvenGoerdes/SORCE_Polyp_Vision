import React from "react";

export type ButtonVariant = "primary" | "secondary" | "ghost" | "danger";
export type ButtonSize = "sm" | "md" | "lg";

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: ButtonSize;
  leadingIcon?: React.ReactNode;
  trailingIcon?: React.ReactNode;
  staticMotion?: boolean;
}

const VARIANT_CLASSES: Record<ButtonVariant, string> = {
  primary:
    "bg-[var(--color-accent-solid)] text-[var(--color-accent-on-solid)] font-semibold border border-transparent hover:brightness-105 shadow-[0_1px_0_0_oklch(1_0_0/0.25)_inset,0_4px_14px_-4px_oklch(0.76_0.11_205/0.45)]",
  secondary:
    "bg-[var(--color-bg-elevated)] text-[var(--color-text-primary)] font-medium border border-[var(--color-border-strong)] hover:bg-[var(--color-bg-hover)] hover:border-[var(--color-text-muted)]",
  ghost:
    "bg-transparent text-[var(--color-text-secondary)] font-medium border border-transparent hover:bg-[var(--color-bg-hover)] hover:text-[var(--color-text-primary)]",
  danger:
    "bg-[var(--color-status-danger-subtle)] text-[var(--color-status-danger)] font-medium border border-[var(--color-status-danger)]/40 hover:bg-[var(--color-status-danger)]/15 hover:border-[var(--color-status-danger)]/70",
};

const SIZE_CLASSES: Record<ButtonSize, string> = {
  sm: "min-h-8 px-3 py-1.5 text-[0.8125rem] rounded-lg gap-1.5",
  md: "min-h-10 px-4 py-2 text-sm rounded-lg gap-2",
  lg: "min-h-11 px-5 py-2.5 text-sm rounded-xl gap-2",
};

export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  function Button(
    {
      variant = "secondary",
      size = "md",
      leadingIcon,
      trailingIcon,
      staticMotion = false,
      className = "",
      children,
      disabled,
      type = "button",
      ...rest
    },
    ref
  ) {
    // Optical icon padding adjustment: 2px less padding on icon side
    const opticalPad =
      leadingIcon && !trailingIcon
        ? size === "sm"
          ? "pl-2.5"
          : "pl-3.5"
        : trailingIcon && !leadingIcon
          ? size === "sm"
            ? "pr-2.5"
            : "pr-3.5"
          : "";

    return (
      <button
        ref={ref}
        type={type}
        disabled={disabled}
        className={[
          "tap-clean inline-flex items-center justify-center whitespace-nowrap leading-none cursor-pointer",
          "transition-[transform,background-color,border-color,color,filter,opacity] duration-150 ease-out",
          "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--color-accent-solid)] focus-visible:ring-offset-2 focus-visible:ring-offset-[var(--color-bg-page)]",
          "disabled:opacity-45 disabled:pointer-events-none",
          !staticMotion ? "active:scale-[0.96]" : "",
          VARIANT_CLASSES[variant],
          SIZE_CLASSES[size],
          opticalPad,
          className,
        ]
          .filter(Boolean)
          .join(" ")}
        {...rest}
      >
        {leadingIcon && <span className="inline-flex shrink-0 items-center">{leadingIcon}</span>}
        {children}
        {trailingIcon && <span className="inline-flex shrink-0 items-center">{trailingIcon}</span>}
      </button>
    );
  }
);
