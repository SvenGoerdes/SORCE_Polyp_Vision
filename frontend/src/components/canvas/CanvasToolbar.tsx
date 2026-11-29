import {
  Crosshair,
  Loader2,
  Maximize2,
  RotateCcw,
  Ruler,
  Sparkles,
  Undo2,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { Switch } from "../ui/Switch";

export type CanvasTool = "sam" | "ruler";

export interface CanvasToolbarProps {
  tool: CanvasTool;
  onToolChange: (tool: CanvasTool) => void;
  maskOpacity: number;
  onMaskOpacityChange: (opacity: number) => void;
  canUndo: boolean;
  onUndo: () => void;
  onResetMask: () => void;
  resetDisabled?: boolean;
  zoom: number;
  onZoomIn: () => void;
  onZoomOut: () => void;
  onZoomFit: () => void;
  comparePrevious: boolean;
  onToggleComparePrevious: (next: boolean) => void;
  hasPrevious: boolean;
  isBusy?: boolean;
  onGeminiRescan?: () => void;
  isGeminiRescanning?: boolean;
}

export function CanvasToolbar({
  tool,
  onToolChange,
  maskOpacity,
  onMaskOpacityChange,
  canUndo,
  onUndo,
  onResetMask,
  resetDisabled = false,
  zoom,
  onZoomIn,
  onZoomOut,
  onZoomFit,
  comparePrevious,
  onToggleComparePrevious,
  isBusy = false,
  onGeminiRescan,
  isGeminiRescanning = false,
}: CanvasToolbarProps) {
  return (
    <div className="surface-card shrink-0 rounded-2xl px-2 py-1.5 flex items-center justify-between gap-1.5 flex-nowrap overflow-x-auto">
      {/* Left: Tool Mode Switcher */}
      <div className="flex items-center gap-0.5 rounded-xl bg-[var(--color-bg-page)] p-0.5 border border-[var(--color-border-subtle)] shrink-0">
        <button
          type="button"
          onClick={() => onToolChange("sam")}
          className={[
            "tap-clean inline-flex items-center gap-1 min-h-[34px] rounded-lg px-2 py-1 text-xs font-medium whitespace-nowrap cursor-pointer",
            "transition-[background-color,color,transform] duration-150 active:scale-[0.97]",
            tool === "sam"
              ? "bg-[var(--color-accent-solid)]/12 text-[var(--color-accent-text)] ring-1 ring-inset ring-[var(--color-accent-solid)]/35 font-semibold"
              : "text-[var(--color-text-secondary)] hover:bg-[var(--color-bg-hover)] hover:text-[var(--color-text-primary)]",
          ].join(" ")}
          title="SAM 2.1 interactive point refinement"
        >
          <Crosshair className="h-3.5 w-3.5 shrink-0" strokeWidth={tool === "sam" ? 2 : 1.5} />
          <span>SAM 2.1</span>
        </button>

        <button
          type="button"
          onClick={() => onToolChange("ruler")}
          className={[
            "tap-clean inline-flex items-center gap-1 min-h-[34px] rounded-lg px-2 py-1 text-xs font-medium whitespace-nowrap cursor-pointer",
            "transition-[background-color,color,transform] duration-150 active:scale-[0.97]",
            tool === "ruler"
              ? "bg-[var(--color-accent-solid)]/12 text-[var(--color-accent-text)] ring-1 ring-inset ring-[var(--color-accent-solid)]/35 font-semibold"
              : "text-[var(--color-text-secondary)] hover:bg-[var(--color-bg-hover)] hover:text-[var(--color-text-primary)]",
          ].join(" ")}
          title="2-point manual ruler calibration"
        >
          <Ruler className="h-3.5 w-3.5 shrink-0" strokeWidth={tool === "ruler" ? 2 : 1.5} />
          <span>2-Pt Ruler</span>
        </button>
      </div>

      {/* Center: Mask Opacity + Undo/Reset + Zoom with crisp vertical dividers */}
      <div className="flex items-center gap-1.5 shrink-0">
        <label className="flex items-center gap-1.5 text-xs text-[var(--color-text-secondary)]">
          <span className="whitespace-nowrap">
            Mask{" "}
            <span className="tabular-nums font-medium text-[var(--color-text-primary)]">
              {Math.round(maskOpacity * 100)}%
            </span>
          </span>
          <input
            type="range"
            min={0}
            max={90}
            step={5}
            value={Math.round(maskOpacity * 100)}
            onChange={(e) => onMaskOpacityChange(Number(e.target.value) / 100)}
            aria-label="Mask opacity percentage"
            className="w-10 xl:w-12 accent-[var(--color-accent-solid)] cursor-pointer"
          />
        </label>

        <div className="h-4 w-px bg-white/12 shrink-0" />

        <div className="flex items-center gap-0.5">
          <button
            type="button"
            onClick={onUndo}
            disabled={!canUndo || isBusy}
            aria-disabled={!canUndo || isBusy}
            title="Undo last SAM point"
            className="tap-clean inline-flex items-center gap-1 min-h-[34px] rounded-lg px-1.5 py-1 text-xs font-medium text-[var(--color-text-secondary)] hover:bg-[var(--color-bg-hover)] hover:text-[var(--color-text-primary)] disabled:text-slate-300/60 disabled:pointer-events-none transition-colors duration-150 cursor-pointer whitespace-nowrap"
          >
            <Undo2 className="h-3.5 w-3.5 shrink-0" strokeWidth={1.5} />
            <span>Undo</span>
          </button>

          <button
            type="button"
            onClick={onResetMask}
            disabled={resetDisabled || isBusy}
            aria-disabled={resetDisabled || isBusy}
            title="Reset to automatic segmentation mask"
            className="tap-clean inline-flex items-center gap-1 min-h-[34px] rounded-lg px-1.5 py-1 text-xs font-medium text-[var(--color-text-secondary)] hover:bg-[var(--color-bg-hover)] hover:text-[var(--color-text-primary)] disabled:text-slate-300/60 disabled:pointer-events-none transition-colors duration-150 cursor-pointer whitespace-nowrap"
          >
            <RotateCcw className="h-3.5 w-3.5 shrink-0" strokeWidth={1.5} />
            <span>Reset</span>
          </button>
        </div>

        <div className="h-4 w-px bg-white/12 shrink-0" />

        <div className="flex items-center gap-0.5">
          <button
            type="button"
            onClick={onZoomOut}
            aria-label="Zoom out"
            className="tap-clean inline-flex items-center justify-center min-h-[34px] min-w-[24px] rounded-lg text-[var(--color-text-secondary)] hover:bg-[var(--color-bg-hover)] hover:text-[var(--color-text-primary)] transition-colors duration-150 cursor-pointer"
          >
            <ZoomOut className="h-3.5 w-3.5" strokeWidth={1.5} />
          </button>
          <button
            type="button"
            onClick={onZoomFit}
            title="Fit image to canvas"
            className="tap-clean inline-flex items-center justify-center min-h-[34px] rounded-lg px-1 text-xs font-medium tabular-nums text-[var(--color-text-secondary)] hover:bg-[var(--color-bg-hover)] hover:text-[var(--color-text-primary)] transition-colors duration-150 cursor-pointer"
          >
            {Math.round(zoom * 100)}%
          </button>
          <button
            type="button"
            onClick={onZoomIn}
            aria-label="Zoom in"
            className="tap-clean inline-flex items-center justify-center min-h-[34px] min-w-[24px] rounded-lg text-[var(--color-text-secondary)] hover:bg-[var(--color-bg-hover)] hover:text-[var(--color-text-primary)] transition-colors duration-150 cursor-pointer"
          >
            <ZoomIn className="h-3.5 w-3.5" strokeWidth={1.5} />
          </button>
          <button
            type="button"
            onClick={onZoomFit}
            aria-label="Fit view"
            className="tap-clean inline-flex items-center justify-center min-h-[34px] min-w-[24px] rounded-lg text-[var(--color-text-secondary)] hover:bg-[var(--color-bg-hover)] hover:text-[var(--color-text-primary)] transition-colors duration-150 cursor-pointer"
          >
            <Maximize2 className="h-3.5 w-3.5" strokeWidth={1.5} />
          </button>
        </div>
      </div>

      {/* Right: Compare Previous Toggle + Rerun with Gemini Action */}
      <div className="flex items-center gap-1.5 pl-1.5 border-l border-white/12 shrink-0">
        <span className="text-xs font-medium text-[var(--color-text-secondary)] whitespace-nowrap">
          Compare
        </span>
        <Switch
          size="sm"
          tone="calm"
          checked={comparePrevious}
          onChange={onToggleComparePrevious}
          label="Toggle side-by-side previous dive comparison"
        />

        <div className="h-4 w-px bg-white/12 shrink-0" />

        <button
          type="button"
          onClick={onGeminiRescan}
          disabled={!onGeminiRescan || isGeminiRescanning || isBusy}
          aria-busy={isGeminiRescanning}
          title="Re-scan mask, ruler & health with Gemini 4 Carbon (~87 KB JPEG)"
          className={[
            "tap-clean inline-flex items-center gap-1.5 min-h-[34px] rounded-lg px-2 py-1 text-xs font-medium whitespace-nowrap shrink-0 cursor-pointer",
            "bg-[var(--color-bg-elevated)] text-[var(--color-text-primary)] border border-[var(--color-border-strong)]",
            "hover:bg-[var(--color-bg-hover)] hover:border-[var(--color-accent-solid)]/55",
            "transition-[background-color,border-color,color,transform] duration-150 ease-out active:scale-[0.97]",
            "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--color-accent-solid)]",
            "disabled:opacity-50 disabled:pointer-events-none",
          ].join(" ")}
        >
          {isGeminiRescanning ? (
            <Loader2
              className="h-3.5 w-3.5 animate-spin text-[var(--color-accent-text)] shrink-0"
              strokeWidth={2}
            />
          ) : (
            <Sparkles
              className="h-3.5 w-3.5 text-[var(--color-accent-text)] shrink-0"
              strokeWidth={1.75}
            />
          )}
          <span>{isGeminiRescanning ? "Scanning…" : "Rerun with Gemini"}</span>
        </button>
      </div>
    </div>
  );
}
