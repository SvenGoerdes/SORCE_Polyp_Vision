import type { HealthCondition, TriageDecision } from "./types";

export function todayIso(): string {
  const now = new Date();
  const y = now.getFullYear();
  const m = String(now.getMonth() + 1).padStart(2, "0");
  const d = String(now.getDate()).padStart(2, "0");
  return `${y}-${m}-${d}`;
}

export function offsetDaysIso(daysOffset: number): string {
  const dt = new Date();
  dt.setDate(dt.getDate() + daysOffset);
  const y = dt.getFullYear();
  const m = String(dt.getMonth() + 1).padStart(2, "0");
  const d = String(dt.getDate()).padStart(2, "0");
  return `${y}-${m}-${d}`;
}

export function formatAreaCm2(val: number | null | undefined, decimals = 2): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return `${val.toFixed(decimals)} cm²`;
}

export function formatPercent(val: number | null | undefined, decimals = 0): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  const pct = val <= 1 && val >= 0 ? val * 100 : val;
  return `${pct.toFixed(decimals)}%`;
}

export function formatGrowthPct(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  const sign = val > 0 ? "+" : "";
  return `${sign}${val.toFixed(1)}%`;
}

export function formatDateShort(iso: string | null | undefined): string {
  if (!iso) return "—";
  const parts = iso.split("-");
  if (parts.length !== 3) return iso;
  const year = Number(parts[0]);
  const month = Number(parts[1]) - 1;
  const day = Number(parts[2]);
  const dt = new Date(year, month, day);
  if (Number.isNaN(dt.getTime())) return iso;
  return dt.toLocaleDateString("en-US", { month: "short", year: "numeric" });
}

export function formatDateFull(iso: string | null | undefined): string {
  if (!iso) return "—";
  const parts = iso.split("-");
  if (parts.length !== 3) return iso;
  const year = Number(parts[0]);
  const month = Number(parts[1]) - 1;
  const day = Number(parts[2]);
  const dt = new Date(year, month, day);
  if (Number.isNaN(dt.getTime())) return iso;
  return dt.toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
  });
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined) return "—";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || Number.isNaN(ms)) return "—";
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)}s`;
  return `${Math.round(ms)} ms`;
}

export function rulerTypeLabel(rulerType: string | null | undefined): string {
  switch (rulerType) {
    case "grid_slate":
      return "Grid Slate";
    case "blue_slate":
      return "Blue Slate";
    case "tank_banger":
      return "Tank Banger";
    case "manual_two_point":
      return "Manual 2-Pt";
    case "gemini_fallback":
      return "Gemini Fallback";
    case "failed":
      return "Ruler Failed";
    case "auto":
    default:
      return "Auto-Detect";
  }
}

export interface HealthConditionMeta {
  id: HealthCondition;
  label: string;
  shortLabel: string;
  tone: "success" | "warning" | "danger" | "neutral";
}

export const HEALTH_CONDITIONS: HealthConditionMeta[] = [
  { id: "alive_healthy", label: "Alive Healthy", shortLabel: "Healthy", tone: "success" },
  { id: "partially_bleached", label: "Partially Bleached", shortLabel: "Part. Bleached", tone: "warning" },
  { id: "bleached", label: "Bleached", shortLabel: "Bleached", tone: "warning" },
  { id: "damaged", label: "Damaged", shortLabel: "Damaged", tone: "warning" },
  { id: "partial_mortality", label: "Partial Mortality", shortLabel: "Part. Mortality", tone: "danger" },
  { id: "diseased", label: "Diseased", shortLabel: "Diseased", tone: "danger" },
  { id: "dead", label: "Dead", shortLabel: "Dead", tone: "danger" },
  { id: "missing_or_dislodged", label: "Missing / Dislodged", shortLabel: "Missing", tone: "danger" },
  { id: "uncertain", label: "Uncertain", shortLabel: "Uncertain", tone: "neutral" },
];

export function getConditionMeta(id: string): HealthConditionMeta {
  return (
    HEALTH_CONDITIONS.find((c) => c.id === id) || {
      id: "uncertain",
      label: id.replace(/_/g, " "),
      shortLabel: id.replace(/_/g, " "),
      tone: "neutral",
    }
  );
}

export function humanizeDomainText(text: string | null | undefined): string {
  if (!text) return "";
  return text
    .replace(/\bRe-ID\b/g, "Re\u2011ID")
    .replace(/\bAuto\s*\(\s*isnet\s*\)/gi, "ISNet Auto-Mask")
    .replace(/\bAuto\s*\(\s*birefnet\s*\)/gi, "BiRefNet Auto-Mask")
    .replace(/\bAuto\s*\(\s*opencv\s*\)/gi, "OpenCV Auto-Mask")
    .replace(/\bgrid_slate\b/gi, "Grid Slate")
    .replace(/\bblue_slate\b/gi, "Blue Slate")
    .replace(/\btank_banger\b/gi, "Tank Banger")
    .replace(/\bmanual_two_point\b/gi, "Manual 2-Pt")
    .replace(/\bgemini_fallback\b/gi, "Gemini Fallback")
    .replace(/\bbirefnet\b/gi, "BiRefNet Auto-Mask")
    .replace(/\bsam2(?:\.1)?\b/gi, "SAM 2.1 Refined")
    .replace(/\bisnet\b/gi, "ISNet")
    .replace(/\bcm2\s*\/\s*(?:month|mo)\b/gi, "cm²/mo")
    .replace(/\bcm2\b/gi, "cm²")
    .replace(/\(\s*0\.(\d{2,4})\s*\)/g, (_m, frac: string) => {
      const pct = Math.round(Number.parseFloat(`0.${frac}`) * 100);
      return `(${pct}%)`;
    })
    .replace(/([+-]?\d+\.\d{2,})%/g, (_m, num: string) => {
      const parsed = Number.parseFloat(num);
      const sign = num.startsWith("+") ? "+" : "";
      return `${sign}${parsed.toFixed(1)}%`;
    });
}

export function formatSegModelBadge(
  segModel: string | null | undefined,
  isEdited: boolean
): string {
  if (isEdited) return "SAM 2.1 Refined";
  switch ((segModel || "").toLowerCase()) {
    case "isnet":
      return "ISNet Auto-Mask";
    case "birefnet":
      return "BiRefNet Auto-Mask";
    case "opencv":
      return "OpenCV Auto-Mask";
    default:
      return humanizeDomainText(segModel) || "ISNet Auto-Mask";
  }
}

export function formatEngineName(engine: string | null | undefined): string {
  switch (engine) {
    case "winner_lite_89mb":
      return "Winner-Lite 89 MB";
    case "winner_lite_multiscale_90mb":
      return "Winner-Lite Multi-Scale 90 MB";
    case "dual_202mb":
      return "Dual-202MB High-Acc";
    case "manual":
      return "Manual IDs";
    case "test_fast":
      return "Fast Offline Matcher";
    default:
      return engine ? engine.replace(/_/g, " ") : "Winner-Lite 89 MB";
  }
}

export function confidenceTier(val: number | null | undefined): {
  label: "High" | "Medium" | "Low";
  tone: "success" | "warning" | "danger";
} {
  const n = val == null ? 0 : val > 1 ? val / 100 : val;
  if (n >= 0.85) return { label: "High", tone: "success" };
  if (n >= 0.6) return { label: "Medium", tone: "warning" };
  return { label: "Low", tone: "danger" };
}

export function formatTriagePriority(priority: string | null | undefined): string {
  switch ((priority || "").toLowerCase()) {
    case "low":
      return "Low Risk";
    case "medium":
      return "Med Risk";
    case "high":
      return "High Risk";
    case "critical":
      return "Critical Risk";
    default:
      return priority ? `${priority} Risk` : "Medium Risk";
  }
}

export function formatSlmEngineLabel(engine: string | null | undefined): string {
  if (!engine) return "Source: Offline Rules (local)";
  const lower = engine.toLowerCase();
  if (lower.startsWith("ollama:")) {
    return "Source: Distil Labs Qwen3-4B (local)";
  }
  if (
    lower.includes("deterministic") ||
    lower.includes("fallback") ||
    lower.includes("rules")
  ) {
    return "Source: Offline Rules (local)";
  }
  return `Source: ${engine}`;
}

export function triageDecisionLabel(decision: TriageDecision | string): {
  label: string;
  tone: "success" | "warning" | "danger" | "accent";
} {
  switch (decision) {
    case "accept":
      return { label: "Accept", tone: "success" };
    case "flag_recheck":
      return { label: "Recheck", tone: "warning" };
    case "recalibrate_ruler":
      return { label: "Recalibrate Ruler", tone: "warning" };
    case "urgent_dive_inspect":
      return { label: "Urgent Inspect", tone: "danger" };
    case "replant_candidate":
      return { label: "Replant Candidate", tone: "accent" };
    default:
      return { label: decision.replace(/_/g, " "), tone: "warning" };
  }
}
