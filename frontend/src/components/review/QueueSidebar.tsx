import React, { useEffect, useRef } from "react";
import {
  CheckCircle2,
  Clock,
  Copy,
  Flag,
  Layers,
  XCircle,
} from "lucide-react";
import type { MeasurementSummary, ReviewStatus } from "../../lib/types";
import { apiUrl, measurementCropUrl } from "../../lib/api";
import { formatAreaCm2, formatDateShort } from "../../lib/format";

export type QueueFilter = "all" | ReviewStatus;

export interface QueueSidebarProps {
  measurements: MeasurementSummary[];
  filter: QueueFilter;
  onFilterChange: (filter: QueueFilter) => void;
  selectedId: number | null;
  onSelect: (id: number) => void;
  loading?: boolean;
}

export function QueueSidebar({
  measurements,
  filter,
  onFilterChange,
  selectedId,
  onSelect,
  loading = false,
}: QueueSidebarProps) {
  const rowRefs = useRef<Map<number, HTMLButtonElement>>(new Map());

  useEffect(() => {
    if (selectedId == null) return;
    const el = rowRefs.current.get(selectedId);
    if (el) {
      el.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  }, [selectedId, filter]);

  const counts = {
    all: measurements.length,
    pending: measurements.filter((m) => m.review_status === "pending").length,
    flagged: measurements.filter((m) => m.review_status === "flagged").length,
    accepted: measurements.filter((m) => m.review_status === "accepted").length,
    excluded: measurements.filter((m) => m.review_status === "excluded").length,
    duplicates: measurements.filter((m) => m.is_duplicate).length,
  };

  const filtered =
    filter === "all"
      ? measurements
      : measurements.filter((m) => m.review_status === filter);

  const filterRows: {
    id: QueueFilter;
    label: string;
    count: number;
    icon: React.ComponentType<{ className?: string; strokeWidth?: number }>;
    activeStyle: string;
  }[] = [
    {
      id: "all",
      label: "All",
      count: counts.all,
      icon: Layers,
      activeStyle:
        "bg-[var(--color-bg-hover)] text-[var(--color-text-primary)] border-[var(--color-border-strong)] font-semibold",
    },
    {
      id: "pending",
      label: "Pending",
      count: counts.pending,
      icon: Clock,
      activeStyle:
        "bg-amber-500/15 text-amber-300 border-amber-400/35 font-semibold",
    },
    {
      id: "flagged",
      label: "Flagged",
      count: counts.flagged,
      icon: Flag,
      activeStyle:
        "bg-amber-500/15 text-amber-300 border-amber-400/35 font-semibold",
    },
    {
      id: "accepted",
      label: "Accepted",
      count: counts.accepted,
      icon: CheckCircle2,
      activeStyle:
        "bg-emerald-500/15 text-emerald-300 border-emerald-400/35 font-semibold",
    },
  ];

  const statusMeta = (status: ReviewStatus) => {
    switch (status) {
      case "accepted":
        return {
          icon: <CheckCircle2 className="h-3.5 w-3.5 text-emerald-300 shrink-0" strokeWidth={2} />,
          label: "Accepted",
          textClass: "text-emerald-300",
        };
      case "flagged":
        return {
          icon: <Flag className="h-3.5 w-3.5 text-amber-300 shrink-0" strokeWidth={2} />,
          label: "Flagged",
          textClass: "text-amber-300",
        };
      case "excluded":
        return {
          icon: <XCircle className="h-3.5 w-3.5 text-rose-300 shrink-0" strokeWidth={2} />,
          label: "Excluded",
          textClass: "text-rose-300",
        };
      case "pending":
      default:
        return {
          icon: <Clock className="h-3.5 w-3.5 text-amber-300 shrink-0" strokeWidth={1.75} />,
          label: "Pending",
          textClass: "text-[var(--color-text-secondary)]",
        };
    }
  };

  return (
    <aside className="surface-card flex h-full min-h-0 w-full flex-col rounded-2xl p-2 overflow-hidden">
      {/* Compact 2x2 Filter Header */}
      <div className="shrink-0 space-y-1.5 pb-2 border-b border-[var(--color-border-subtle)]">
        <div className="flex items-center justify-between px-0.5 gap-1">
          <h2 className="text-xs font-semibold uppercase tracking-[0.04em] text-[var(--color-text-muted)]">
            Queue
          </h2>
          <span className="text-xs font-semibold tabular-nums text-[var(--color-text-secondary)]">
            {counts.accepted}/{counts.all}
            {counts.duplicates > 0 && (
              <span
                className="ml-1 font-normal text-[var(--color-text-muted)]"
                title={`${counts.duplicates} MD5 duplicate photo${counts.duplicates === 1 ? "" : "s"} included in All (${counts.all - counts.duplicates} unique)`}
              >
                · {counts.duplicates} dup
              </span>
            )}
          </span>
        </div>

        <div className="grid grid-cols-2 gap-1">
          {filterRows.map((row) => {
            const active = filter === row.id;
            return (
              <button
                key={row.id}
                type="button"
                onClick={() => onFilterChange(row.id)}
                className={[
                  "tap-clean flex items-center justify-between rounded-lg px-2 py-1 text-xs border cursor-pointer",
                  "transition-[background-color,border-color,color,transform] duration-150 active:scale-[0.98]",
                  active
                    ? row.activeStyle
                    : "bg-[var(--color-bg-elevated)]/70 border-[var(--color-border-subtle)] text-[var(--color-text-secondary)] hover:bg-[var(--color-bg-hover)] hover:text-[var(--color-text-primary)]",
                ].join(" ")}
              >
                <span className="whitespace-nowrap">{row.label}</span>
                <span className="tabular-nums font-semibold ml-1">{row.count}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Compact Horizontal Coral Rows with smooth CSS bottom fade + explicit gradient fade above footer */}
      <div className="relative mt-2 flex-1 min-h-0 overflow-hidden">
        <div
          className="overscroll-contain h-full space-y-1.5 overflow-y-auto pr-0.5 pb-7"
          style={{
            maskImage:
              filtered.length > 9
                ? "linear-gradient(to bottom, #000 calc(100% - 28px), transparent 100%)"
                : undefined,
            WebkitMaskImage:
              filtered.length > 9
                ? "linear-gradient(to bottom, #000 calc(100% - 28px), transparent 100%)"
                : undefined,
          }}
        >
          {loading ? (
            <div className="space-y-1.5">
              {[1, 2, 3, 4, 5, 6].map((i) => (
                <div
                  key={i}
                  className="h-[52px] rounded-xl bg-[var(--color-bg-elevated)]/60 animate-pulse"
                />
              ))}
            </div>
          ) : filtered.length === 0 ? (
            <div className="rounded-xl border border-dashed border-[var(--color-border-strong)] p-3 text-center">
              <p className="text-xs font-medium text-[var(--color-text-secondary)]">
                No corals in {filter}
              </p>
              <p className="mt-1 text-xs text-[var(--color-text-muted)]">
                Switch filter or import a dive.
              </p>
            </div>
          ) : (
            filtered.map((item) => {
              const isSelected = item.id === selectedId;
              const st = statusMeta(item.review_status);
              const thumb = item.thumbnail_url
                ? apiUrl(item.thumbnail_url)
                : measurementCropUrl(item.id);
              const shortDate = formatDateShort(item.dive_date).replace(/\s20(\d{2})$/, " '$1");

              return (
                <button
                  key={item.id}
                  ref={(el) => {
                    if (el) rowRefs.current.set(item.id, el);
                    else rowRefs.current.delete(item.id);
                  }}
                  type="button"
                  onClick={() => onSelect(item.id)}
                  aria-current={isSelected ? "true" : undefined}
                  className={[
                    "tap-clean w-full min-h-[48px] rounded-xl px-2 py-1 flex items-center gap-2 text-left cursor-pointer border",
                    "transition-[background-color,border-color,box-shadow,transform] duration-150 active:scale-[0.98]",
                    isSelected
                      ? "border-[var(--color-accent-solid)]/65 bg-[var(--color-accent-solid)]/12 ring-1 ring-[var(--color-accent-solid)]/30"
                      : "bg-[var(--color-bg-elevated)]/60 border-[var(--color-border-subtle)] hover:bg-[var(--color-bg-hover)] hover:border-[var(--color-border-strong)]",
                  ].join(" ")}
                >
                  <div className="relative h-9 w-9 shrink-0 overflow-hidden rounded-lg bg-[var(--color-bg-canvas)]">
                    <img
                      src={thumb}
                      alt={`Coral ${item.slot_code}`}
                      loading="lazy"
                      className="coral-photo-frame h-full w-full rounded-lg object-cover"
                    />
                    {item.is_duplicate && (
                      <span
                        title="Duplicate photo hash detected"
                        className="absolute bottom-0 right-0 inline-flex items-center rounded bg-amber-500/90 p-0.5 text-[var(--color-accent-on-solid)]"
                      >
                        <Copy className="h-2 w-2" strokeWidth={2.25} />
                      </span>
                    )}
                  </div>

                  <div className="min-w-0 flex-1 flex flex-col justify-between gap-0.5">
                    <div className="flex items-center justify-between gap-1">
                      <span className="text-xs font-semibold text-[var(--color-text-primary)] truncate">
                        {item.slot_code || item.filename}
                      </span>
                      <span className="text-xs font-semibold tabular-nums text-[var(--color-text-primary)] shrink-0">
                        {formatAreaCm2(item.area_cm2, 2)}
                      </span>
                    </div>

                    <div className="flex items-center justify-between gap-1 text-xs">
                      <span className={`inline-flex items-center gap-1 font-medium ${st.textClass}`}>
                        {st.icon}
                        <span className="truncate">{st.label}</span>
                      </span>
                      <span className="tabular-nums text-[var(--color-text-muted)] shrink-0">
                        {shortDate}
                      </span>
                    </div>
                  </div>
                </button>
              );
            })
          )}
        </div>
        {filtered.length > 9 && (
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-x-0 bottom-0 h-8 bg-gradient-to-t from-[#0A1424] via-[#0A1424]/85 to-transparent"
          />
        )}
      </div>

      {filtered.length > 0 && (
        <div className="shrink-0 border-t border-white/10 pt-1.5 mt-1 text-center text-[11px] tabular-nums text-slate-400">
          {filtered.length > 9
            ? `${filtered.length} corals · scroll ↓`
            : `${filtered.length} coral${filtered.length === 1 ? "" : "s"}`}
        </div>
      )}
    </aside>
  );
}
