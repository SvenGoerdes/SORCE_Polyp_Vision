export interface SwitchProps {
  checked: boolean;
  onChange: (next: boolean) => void;
  disabled?: boolean;
  label?: string;
  id?: string;
  size?: "sm" | "md";
  tone?: "default" | "calm";
}

export function Switch({
  checked,
  onChange,
  disabled = false,
  label,
  id,
  size = "md",
  tone = "default",
}: SwitchProps) {
  const track = size === "sm" ? "h-5 w-9" : "h-6 w-11";
  const thumb = size === "sm" ? "h-3.5 w-3.5" : "h-4 w-4";
  const translate =
    size === "sm"
      ? checked
        ? "translate-x-[18px]"
        : "translate-x-[3px]"
      : checked
        ? "translate-x-[22px]"
        : "translate-x-[3px]";

  const checkedTrackClass =
    tone === "calm"
      ? "bg-teal-500/30 border-teal-400/45"
      : "bg-white/18 border-white/25";
  const checkedThumbClass =
    tone === "calm" ? "bg-teal-200" : "bg-[var(--color-accent-solid)]";

  return (
    <button
      id={id}
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className={[
        "tap-clean relative inline-flex shrink-0 items-center rounded-full border cursor-pointer",
        "transition-[background-color,border-color] duration-150 ease-out",
        "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--color-accent-solid)] focus-visible:ring-offset-2 focus-visible:ring-offset-[var(--color-bg-surface)]",
        "disabled:opacity-45 disabled:pointer-events-none",
        track,
        checked
          ? checkedTrackClass
          : "bg-[var(--color-bg-elevated)] border-[var(--color-border-strong)]",
      ].join(" ")}
    >
      <span
        className={[
          "pointer-events-none inline-block rounded-full transition-transform duration-150 ease-out",
          thumb,
          translate,
          checked ? checkedThumbClass : "bg-[var(--color-text-secondary)]",
        ].join(" ")}
      />
    </button>
  );
}
