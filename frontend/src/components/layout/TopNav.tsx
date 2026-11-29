import React from "react";
import {
  BarChart3,
  Check,
  ChevronRight,
  Download,
  GitCompareArrows,
  ScanSearch,
  Upload,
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

export function TopNav({
  activeTab,
  onSelectTab,
  badges,
}: TopNavProps) {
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
      </div>
    </header>
  );
}
