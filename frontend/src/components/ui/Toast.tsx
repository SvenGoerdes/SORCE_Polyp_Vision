import { AlertTriangle, CheckCircle2, Info, X, XCircle } from "lucide-react";

export type ToastTone = "success" | "warning" | "danger" | "info";

export interface ToastItem {
  id: string;
  tone: ToastTone;
  title: string;
  description?: string;
}

interface ToastStackProps {
  items: ToastItem[];
  onDismiss: (id: string) => void;
}

export function ToastStack({ items, onDismiss }: ToastStackProps) {
  if (items.length === 0) return null;

  return (
    <div
      className="fixed bottom-4 right-4 z-50 flex flex-col gap-2 max-w-sm w-full pointer-events-none"
      role="status"
      aria-live="polite"
    >
      {items.map((item) => {
        const icon =
          item.tone === "success" ? (
            <CheckCircle2 className="h-4 w-4 text-[var(--color-status-success)] shrink-0 mt-0.5" strokeWidth={1.75} />
          ) : item.tone === "warning" ? (
            <AlertTriangle className="h-4 w-4 text-[var(--color-status-warning)] shrink-0 mt-0.5" strokeWidth={1.75} />
          ) : item.tone === "danger" ? (
            <XCircle className="h-4 w-4 text-[var(--color-status-danger)] shrink-0 mt-0.5" strokeWidth={1.75} />
          ) : (
            <Info className="h-4 w-4 text-[var(--color-accent-text)] shrink-0 mt-0.5" strokeWidth={1.75} />
          );

        return (
          <div
            key={item.id}
            className="surface-popover animate-enter-soft pointer-events-auto rounded-xl p-3.5 flex items-start gap-3"
          >
            {icon}
            <div className="min-w-0 flex-1">
              <p className="text-sm font-semibold text-[var(--color-text-primary)] leading-snug">
                {item.title}
              </p>
              {item.description && (
                <p className="text-xs text-[var(--color-text-secondary)] mt-0.5 leading-relaxed">
                  {item.description}
                </p>
              )}
            </div>
            <button
              type="button"
              onClick={() => onDismiss(item.id)}
              aria-label="Dismiss notification"
              className="tap-clean rounded-md p-1 text-[var(--color-text-muted)] hover:text-[var(--color-text-primary)] hover:bg-[var(--color-bg-hover)] transition-colors duration-150 cursor-pointer"
            >
              <X className="h-3.5 w-3.5" strokeWidth={1.75} />
            </button>
          </div>
        );
      })}
    </div>
  );
}
