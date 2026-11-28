import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  BarChart3,
  Check,
  CheckCircle2,
  ChevronRight,
  Cloud,
  Cpu,
  Download,
  GitCompareArrows,
  HardDrive,
  ScanSearch,
  Upload,
  WifiOff,
  XCircle,
} from "lucide-react";
import type { HealthStatus, ModelsStatus, NavTab } from "../../lib/types";

export interface TopNavProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  badges: {
    matchReviewCount?: number;
    pendingReviewCount?: number;
  };
  health?: HealthStatus;
  modelsStatus?: ModelsStatus;
  healthError?: boolean;
}

const TABS: { id: NavTab; label: string; icon: React.ComponentType<{ className?: string; strokeWidth?: number }> }[] = [
  { id: "import", label: "Import", icon: Upload },
  { id: "match-review", label: "Match Review", icon: GitCompareArrows },
  { id: "review", label: "Review", icon: ScanSearch },
  { id: "analytics", label: "Analytics", icon: BarChart3 },
  { id: "export", label: "Export", icon: Download },
];

const MODEL_LABELS: Record<string, string> = {
  isnet: "ISNet Segmentation",
  birefnet: "BiRefNet High-Acc",
  sam2: "SAM 2.1 Refinement",
  dinov2_reid: "DINOv2 Coral Re-ID",
  ruler: "Ruler Auto-Detector",
  chdb: "ClickHouse chDB",
  slm: "Distil Labs Qwen3-4B",
  gemini: "Gemini 4 Carbon (Opt-in)",
};

export function TopNav({
  activeTab,
  onSelectTab,
  badges,
  health,
  modelsStatus,
  healthError,
}: TopNavProps) {
  const [popoverOpen, setPopoverOpen] = useState(false);
  const popoverRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!popoverOpen) return;
    const onOutside = (e: MouseEvent) => {
      if (popoverRef.current && !popoverRef.current.contains(e.target as Node)) {
        setPopoverOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setPopoverOpen(false);
    };
    window.addEventListener("mousedown", onOutside);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("mousedown", onOutside);
      window.removeEventListener("keydown", onKey);
    };
  }, [popoverOpen]);

  const offlineReady = health?.offline_ready ?? !healthError;
  const activeTabIdx = TABS.findIndex((t) => t.id === activeTab);

  return (
    <header className="sticky top-0 z-40 h-16 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-page)]/95 backdrop-blur-md">
      <div className="relative mx-auto flex h-full max-w-[1640px] items-center justify-between gap-3 px-4 lg:px-6">
        {/* Brand Identity — h-11 transparent SORCE logo lockup with clean breathing room */}
        <div className="flex items-center justify-start min-w-0">
          <button
            type="button"
            onClick={() => onSelectTab("import")}
            className="tap-clean flex items-center gap-3.5 rounded-lg py-1 pr-2 text-left cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--color-accent-solid)]"
          >
            <img
              src="/sorce-logo.png"
              alt="SORCE"
              className="h-11 w-auto object-contain shrink-0"
            />
            <span
              aria-hidden="true"
              className="h-7 w-px bg-white/10 hidden sm:inline-block shrink-0"
            />
            <div className="flex flex-col justify-center leading-none pt-0.5">
              <span className="text-[1.0625rem] font-semibold tracking-[-0.015em] text-[var(--color-text-primary)] whitespace-nowrap">
                Polyp Vision
              </span>
              <span className="text-xs font-medium text-[var(--color-text-muted)] mt-0.5 hidden 2xl:inline whitespace-nowrap">
                SORCE Coral Nursery Workbench
              </span>
            </div>
          </button>
        </div>

        {/* 5-Tab Ordered Workflow Nav — fixed desktop width prevents 1px stepper shift; green check ONLY when pending === 0 */}
        <nav
          aria-label="Primary workflow sections"
          className="lg:absolute lg:left-1/2 lg:-translate-x-1/2 lg:w-[732px] lg:justify-between flex items-center justify-center rounded-xl bg-[var(--color-bg-surface)] p-1 border border-transparent shadow-[0_0_0_1px_oklch(1_0_0/0.07)]"
        >
          {TABS.map((tab, idx) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            const badgeCount =
              tab.id === "match-review"
                ? badges.matchReviewCount ?? 0
                : tab.id === "review"
                  ? badges.pendingReviewCount ?? 0
                  : 0;
            const isCompleted =
              activeTabIdx >= 0 && idx < activeTabIdx && badgeCount === 0;

            return (
              <React.Fragment key={tab.id}>
                <button
                  type="button"
                  onClick={() => onSelectTab(tab.id)}
                  aria-current={isActive ? "page" : undefined}
                  className={[
                    "tap-clean relative inline-flex items-center justify-center gap-1.5 rounded-lg px-3 py-1.5 text-sm whitespace-nowrap cursor-pointer",
                    "transition-[background-color,color,border-color,transform] duration-150 ease-out active:scale-[0.97]",
                    "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--color-accent-solid)]",
                    isActive
                      ? "bg-[#0EB8C5]/14 border border-[#0EB8C5]/40 text-white font-semibold"
                      : "border border-transparent text-[var(--color-text-secondary)] font-medium hover:bg-[var(--color-bg-hover)] hover:text-[var(--color-text-primary)]",
                  ].join(" ")}
                >
                  {isCompleted ? (
                    <Check
                      className="h-3.5 w-3.5 text-emerald-400 shrink-0"
                      strokeWidth={2.25}
                      aria-hidden="true"
                    />
                  ) : (
                    <Icon
                      className={[
                        "h-4 w-4 shrink-0",
                        isActive ? "text-[var(--color-accent-text)]" : "",
                      ].join(" ")}
                      strokeWidth={isActive ? 2 : 1.5}
                    />
                  )}
                  <span>{tab.label}</span>
                  {badgeCount > 0 && (
                    <span
                      className={[
                        "inline-flex min-w-[20px] items-center justify-center rounded-full px-1.5 py-0.5 text-xs font-semibold leading-none text-center tabular-nums",
                        isActive
                          ? "bg-[#0EB8C5]/20 text-[var(--color-accent-text)] border border-[#0EB8C5]/40"
                          : "bg-[var(--color-bg-elevated)] text-[var(--color-accent-text)] border border-[var(--color-border-subtle)]",
                      ].join(" ")}
                    >
                      {badgeCount}
                    </span>
                  )}
                </button>
                {idx < TABS.length - 1 && (
                  <ChevronRight
                    aria-hidden="true"
                    className="mx-0.5 h-3.5 w-3.5 text-slate-400/55 shrink-0 hidden sm:inline-block"
                    strokeWidth={1.75}
                  />
                )}
              </React.Fragment>
            );
          })}
        </nav>

        {/* Right Offline / Engine Status Pill + Popover */}
        <div className="relative flex items-center justify-end" ref={popoverRef}>
          <button
            type="button"
            onClick={() => setPopoverOpen((prev) => !prev)}
            aria-expanded={popoverOpen}
            aria-haspopup="dialog"
            className={[
              "tap-clean inline-flex items-center gap-2 rounded-full px-3.5 min-h-9 text-xs font-medium cursor-pointer",
              "bg-[var(--color-bg-surface)] border border-[var(--color-border-subtle)] hover:border-[var(--color-border-strong)] hover:bg-[var(--color-bg-elevated)]",
              "transition-[background-color,border-color,transform] duration-150 active:scale-[0.97]",
              "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--color-accent-solid)]",
            ].join(" ")}
          >
            {healthError ? (
              <>
                <WifiOff className="h-3.5 w-3.5 text-[var(--color-status-warning)]" strokeWidth={1.75} />
                <span className="text-[var(--color-status-warning)]">Backend Offline</span>
              </>
            ) : (
              <>
                <Cpu className="h-3.5 w-3.5 text-[var(--color-status-success)]" strokeWidth={1.75} />
                <span className="text-[var(--color-text-primary)] hidden sm:inline">
                  {offlineReady ? "Offline CPU Ready" : "Initializing Models…"}
                </span>
                <span
                  aria-hidden="true"
                  className={[
                    "h-2 w-2 rounded-full",
                    offlineReady
                      ? "bg-[var(--color-status-success)]"
                      : "bg-[var(--color-status-warning)]",
                  ].join(" ")}
                />
              </>
            )}
          </button>

          {popoverOpen && (
            <div
              role="dialog"
              aria-label="Local AI and runtime readiness"
              className="surface-popover animate-enter-soft overscroll-contain absolute right-0 mt-2 w-[360px] max-w-[calc(100vw-2rem)] max-h-[80vh] overflow-y-auto rounded-2xl p-4 z-50"
            >
              <div className="flex items-start justify-between gap-3 pb-3 border-b border-[var(--color-border-subtle)]">
                <div>
                  <h3 className="text-sm font-semibold text-[var(--color-text-primary)]">
                    Local Field Runtime Status
                  </h3>
                  <p className="text-xs text-[var(--color-text-muted)] mt-0.5">
                    100% offline primary pipeline · Zero internet required
                  </p>
                </div>
                <span className="text-[0.75rem] font-medium text-[var(--color-accent-text)] tabular-nums">
                  v{health?.version || "0.1.0"}
                </span>
              </div>

              {/* Core Engine Summary */}
              <div className="grid grid-cols-3 gap-2 py-3 border-b border-[var(--color-border-subtle)]">
                <div className="rounded-lg bg-[var(--color-bg-elevated)] p-2.5 border border-[var(--color-border-subtle)]">
                  <div className="flex items-center gap-1.5 text-[0.75rem] text-[var(--color-text-muted)]">
                    <HardDrive className="h-3.5 w-3.5" strokeWidth={1.5} />
                    <span>chDB</span>
                  </div>
                  <p className="mt-1 text-xs font-semibold text-[var(--color-text-primary)]">
                    {health?.chdb_available ? "Active" : "SQLite Fallback"}
                  </p>
                </div>
                <div className="rounded-lg bg-[var(--color-bg-elevated)] p-2.5 border border-[var(--color-border-subtle)]">
                  <div className="flex items-center gap-1.5 text-[0.75rem] text-[var(--color-text-muted)]">
                    <Activity className="h-3.5 w-3.5" strokeWidth={1.5} />
                    <span>SLM</span>
                  </div>
                  <p className="mt-1 text-xs font-semibold text-[var(--color-text-primary)] truncate" title={health?.slm_engine}>
                    {health?.slm_online ? "Ollama Live" : "Rule Fallback"}
                  </p>
                </div>
                <div className="rounded-lg bg-[var(--color-bg-elevated)] p-2.5 border border-[var(--color-border-subtle)]">
                  <div className="flex items-center gap-1.5 text-[0.75rem] text-[var(--color-text-muted)]">
                    <Cloud className="h-3.5 w-3.5" strokeWidth={1.5} />
                    <span>Gemini</span>
                  </div>
                  <p className="mt-1 text-xs font-semibold text-[var(--color-text-primary)]">
                    {health?.gemini_configured ? "Opt-in Ready" : "Not Set"}
                  </p>
                </div>
              </div>

              {/* Model Weights Table */}
              <div className="mt-3 space-y-2">
                <p className="text-[0.75rem] font-semibold uppercase tracking-[0.05em] text-[var(--color-text-muted)]">
                  Local Models &amp; Engines
                </p>
                {modelsStatus ? (
                  <div className="space-y-1.5">
                    {Object.entries(modelsStatus).map(([key, info]) => {
                      if (!info) return null;
                      return (
                        <div
                          key={key}
                          className="flex items-start justify-between gap-2 rounded-lg bg-[var(--color-bg-elevated)]/70 px-2.5 py-2 border border-[var(--color-border-subtle)]/70"
                        >
                          <div className="min-w-0">
                            <div className="flex items-center gap-1.5">
                              {info.available ? (
                                <CheckCircle2
                                  className="h-3.5 w-3.5 text-[var(--color-status-success)] shrink-0"
                                  strokeWidth={1.75}
                                />
                              ) : (
                                <XCircle
                                  className="h-3.5 w-3.5 text-[var(--color-text-muted)] shrink-0"
                                  strokeWidth={1.75}
                                />
                              )}
                              <span className="text-xs font-medium text-[var(--color-text-primary)] truncate">
                                {MODEL_LABELS[key] || key}
                              </span>
                            </div>
                            {info.note && (
                              <p className="text-[0.75rem] text-[var(--color-text-muted)] mt-0.5 pl-5 leading-snug">
                                {info.note}
                              </p>
                            )}
                          </div>
                          <div className="text-right shrink-0 tabular-nums">
                            <span className="block text-[0.75rem] font-medium text-[var(--color-text-secondary)]">
                              {info.size_mb > 0 ? `${info.size_mb.toFixed(0)} MB` : "Local"}
                            </span>
                            <span className="block text-[0.6875rem] text-[var(--color-text-muted)]">
                              {info.device || "CPU"}
                            </span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                ) : (
                  <p className="text-xs text-[var(--color-text-muted)] py-2">
                    {healthError
                      ? "Cannot reach local API server. Start FastAPI backend to inspect models."
                      : "Loading local model readiness…"}
                  </p>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </header>
  );
}
