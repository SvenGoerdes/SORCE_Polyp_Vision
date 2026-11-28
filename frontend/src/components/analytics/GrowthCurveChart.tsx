import { useMemo, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  type TooltipProps,
  XAxis,
  YAxis,
} from "recharts";
import type { NameType, ValueType } from "recharts/types/component/DefaultTooltipContent";
import {
  AlertTriangle,
  ArrowUpRight,
  Eye,
  GitBranch,
  LineChart as LineChartIcon,
  SlidersHorizontal,
  TrendingDown,
} from "lucide-react";
import type { AnalyticsAnomaly, AnalyticsSeries } from "../../lib/types";
import { formatAreaCm2, formatDateFull, formatDateShort } from "../../lib/format";
import { Badge } from "../ui/Badge";
import { Card } from "../ui/Card";

export interface GrowthCurveChartProps {
  dates: string[];
  series: AnalyticsSeries[];
  anomalies: AnalyticsAnomaly[];
  onJumpToMeasurement: (measurementId: number) => void;
}

type AnomalyKind = "calibration" | "bio_risk";

function getAnomalyKind(type: string): AnomalyKind {
  const lower = type.toLowerCase();
  if (
    lower === "shrinkage_alert" ||
    lower === "bleaching_spike" ||
    lower === "disease_spike" ||
    lower === "bio_shrinkage"
  ) {
    return "bio_risk";
  }
  return "calibration";
}

/**
 * Semantic-first focus curve palette (zero purple):
 * - Flagged Bio-Risk (e.g. E4): Coral-Rose #FB7185, dashed "6 4"
 * - Flagged Calibration Dip (e.g. B1): Warm Amber #F59E0B, solid
 * - Healthy focus triad (C6, E1, E2): cohesive cool ocean-sky / ice-slate tints + distinct dash patterns
 */
const BIO_RISK_STYLE = { stroke: "#FB7185", dash: "6 4" } as const;
const CALIB_DIP_STYLE = { stroke: "#F59E0B", dash: undefined } as const;

const HEALTHY_COOL_TRIAD: { stroke: string; dash?: string }[] = [
  { stroke: "#7DD3FC", dash: "8 4" }, // Light Sky — long dash
  { stroke: "#38BDF8", dash: "2 3" }, // Ocean Sky — dotted
  { stroke: "#CBD5E1", dash: "10 3 2 3" }, // Ice-Slate — dash-dot
  { stroke: "#93C5FD", dash: undefined }, // Soft Blue — solid fallback
  { stroke: "#94A3B8", dash: "5 3" }, // Slate — medium dash fallback
];

const DIMMED_TRACK_STROKE =
  "color-mix(in oklab, var(--color-border-strong) 62%, var(--color-text-muted))";

const PLOT_TOP = 10;
const PLOT_BOTTOM = 186;
const MIN_LABEL_GAP_PX = 16;

interface ChartRow {
  ts: number;
  date: string;
  [key: string]: string | number | null | undefined;
}

interface PointMeta {
  measurementId: number;
  isAnomaly: boolean;
  anomalyKind?: AnomalyKind;
  areaCm2: number;
  seriesLabel: string;
  slotCode: string;
}

interface AnomalyMarker {
  anomaly: AnalyticsAnomaly;
  kind: AnomalyKind;
  ts: number;
  date: string;
  areaCm2: number;
  calloutText: string;
  placement: "above" | "trough_offset";
  dyOffset: number;
}

interface TrendSegment {
  id: string;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

interface ReplantJumpMarker {
  id: string;
  ts: number;
  label: string;
}

type CustomTooltipProps = TooltipProps<ValueType, NameType>;

function seriesKey(s: AnalyticsSeries): string {
  return `${s.slot_id}:${s.replant_cycle}`;
}

function isoToUtcMs(iso: string): number {
  const parsed = Date.parse(`${iso}T00:00:00Z`);
  return Number.isNaN(parsed) ? 0 : parsed;
}

function formatAnomalyType(raw: string): string {
  switch (raw.toLowerCase()) {
    case "calibration_dip":
      return "Calibration Dip";
    case "shrinkage_alert":
      return "Shrinkage Alert";
    case "bleaching_spike":
      return "Bleaching Spike";
    case "disease_spike":
      return "Disease Spike";
    default:
      return raw
        .replace(/_/g, " ")
        .replace(/\b\w/g, (ch) => ch.toUpperCase());
  }
}

function formatAnomalyTypeCompact(raw: string): string {
  switch (raw.toLowerCase()) {
    case "calibration_dip":
      return "Calibration Dip";
    case "shrinkage_alert":
      return "Shrinkage";
    case "bleaching_spike":
      return "Bleaching";
    case "disease_spike":
      return "Disease";
    default:
      return formatAnomalyType(raw);
  }
}

function formatSignedDeltaPct(val: number): string {
  if (val < 0) return `−${Math.abs(val).toFixed(1)}%`;
  if (val > 0) return `+${val.toFixed(1)}%`;
  return "0.0%";
}

function shortMonthFromIso(iso: string): string {
  const short = formatDateShort(iso);
  return short.split(" ")[0] || iso;
}

function formatInlineAnomalyCallout(anomaly: AnalyticsAnomaly): string {
  const pct = Math.round(Math.abs(anomaly.delta_pct));
  const sign = anomaly.delta_pct < 0 ? "−" : "+";
  if (anomaly.type.toLowerCase() === "calibration_dip") {
    return `${sign}${pct}% ${shortMonthFromIso(anomaly.date)} dip`;
  }
  return `${sign}${pct}% ${anomaly.slot_code}`;
}

function resolveLabelCollisions(
  items: { key: string; rawY: number }[],
  minGap: number,
  minY: number,
  maxY: number
): Map<string, number> {
  if (items.length === 0) return new Map();

  const sorted = [...items]
    .sort((a, b) => a.rawY - b.rawY)
    .map((item) => ({
      key: item.key,
      rawY: item.rawY,
      y: Math.min(maxY, Math.max(minY, item.rawY)),
    }));

  for (let iter = 0; iter < 45; iter++) {
    let moved = false;
    for (let i = 1; i < sorted.length; i++) {
      const overlap = minGap - (sorted[i].y - sorted[i - 1].y);
      if (overlap > 0.05) {
        const half = overlap / 2;
        sorted[i - 1].y -= half;
        sorted[i].y += half;
        moved = true;
      }
    }
    for (const node of sorted) {
      if (node.y < minY) node.y = minY;
      if (node.y > maxY) node.y = maxY;
    }
    if (!moved) break;
  }

  for (let i = 1; i < sorted.length; i++) {
    if (sorted[i].y < sorted[i - 1].y + minGap) {
      sorted[i].y = sorted[i - 1].y + minGap;
    }
  }
  if (sorted[sorted.length - 1].y > maxY) {
    sorted[sorted.length - 1].y = maxY;
    for (let i = sorted.length - 2; i >= 0; i--) {
      if (sorted[i].y > sorted[i + 1].y - minGap) {
        sorted[i].y = Math.max(minY, sorted[i + 1].y - minGap);
      }
    }
  }

  const deltaMap = new Map<string, number>();
  for (const node of sorted) {
    deltaMap.set(node.key, node.y - node.rawY);
  }
  return deltaMap;
}

export function GrowthCurveChart({
  dates,
  series,
  anomalies,
  onJumpToMeasurement,
}: GrowthCurveChartProps) {
  const [showAllTracks, setShowAllTracks] = useState(false);
  const [manualPins, setManualPins] = useState<Set<string>>(() => new Set());

  const orderedSeries = useMemo(() => {
    return [...series].sort((a, b) => {
      if (a.slot_code !== b.slot_code) {
        return a.slot_code.localeCompare(b.slot_code, undefined, { numeric: true });
      }
      return a.replant_cycle - b.replant_cycle;
    });
  }, [series]);

  const anomalyByMeasurementId = useMemo(() => {
    const map = new Map<number, AnalyticsAnomaly>();
    for (const a of anomalies) map.set(a.measurement_id, a);
    return map;
  }, [anomalies]);

  const anomalyKindBySlot = useMemo(() => {
    const map = new Map<string, AnomalyKind>();
    for (const a of anomalies) {
      const code = a.slot_code.toUpperCase();
      const kind = getAnomalyKind(a.type);
      // Prefer bio_risk if a slot has both
      if (!map.has(code) || kind === "bio_risk") {
        map.set(code, kind);
      }
    }
    return map;
  }, [anomalies]);

  // Default Focus Mode: strictly 5 key tracks (anomalies + top 2 growers + 1 median reference)
  const defaultFocusKeys = useMemo(() => {
    if (orderedSeries.length <= 5) {
      return new Set(orderedSeries.map(seriesKey));
    }

    const focus = new Set<string>();

    for (const s of orderedSeries) {
      if (anomalyKindBySlot.has(s.slot_code.toUpperCase()) || s.replant_cycle > 1) {
        focus.add(seriesKey(s));
      }
    }

    const remaining = orderedSeries
      .filter((s) => !focus.has(seriesKey(s)))
      .map((s) => {
        const valid = [...s.points]
          .filter((p) => p.area_cm2 != null)
          .sort((a, b) => a.date.localeCompare(b.date));
        const first = valid[0]?.area_cm2 ?? 0;
        const last = valid[valid.length - 1]?.area_cm2 ?? 0;
        const gain = valid.length >= 2 ? last - first : last;
        return { key: seriesKey(s), gain, last };
      });

    const byGainDesc = [...remaining].sort((a, b) => b.gain - a.gain);
    const pickedTop = new Set<string>();
    for (const g of byGainDesc.slice(0, 2)) {
      if (focus.size < 5) {
        focus.add(g.key);
        pickedTop.add(g.key);
      }
    }

    const restForMedian = remaining
      .filter((r) => !pickedTop.has(r.key))
      .sort((a, b) => a.last - b.last);
    if (restForMedian.length > 0 && focus.size < 5) {
      const midIdx = Math.floor(restForMedian.length / 2);
      focus.add(restForMedian[midIdx].key);
    }

    for (const r of byGainDesc) {
      if (focus.size >= 5) break;
      focus.add(r.key);
    }

    return focus;
  }, [orderedSeries, anomalyKindBySlot]);

  const highlightedKeys = useMemo(() => {
    if (showAllTracks || orderedSeries.length <= 5) {
      return new Set(orderedSeries.map(seriesKey));
    }
    const merged = new Set(defaultFocusKeys);
    for (const k of manualPins) {
      if (merged.has(k)) {
        if (merged.size > 2) merged.delete(k);
      } else {
        merged.add(k);
      }
    }
    return merged;
  }, [showAllTracks, orderedSeries, defaultFocusKeys, manualPins]);

  // Semantic-first style assignment:
  // - Bio-Risk anomalies (E4) -> Coral-Rose #FB7185 dashed "6 4"
  // - Calibration Dip anomalies (B1) -> Warm Amber #F59E0B solid
  // - Healthy focus tracks (C6, E1, E2) -> Cool scientific triad (#38BDF8, #A78BFA, #CBD5E1)
  const seriesStyleMap = useMemo(() => {
    const map = new Map<string, { stroke: string; dash?: string }>();
    let healthyIdx = 0;

    for (const s of orderedSeries) {
      const key = seriesKey(s);
      const kind = anomalyKindBySlot.get(s.slot_code.toUpperCase());
      if (kind === "bio_risk") {
        map.set(key, BIO_RISK_STYLE);
      } else if (kind === "calibration") {
        map.set(key, CALIB_DIP_STYLE);
      } else if (highlightedKeys.has(key)) {
        map.set(key, HEALTHY_COOL_TRIAD[healthyIdx % HEALTHY_COOL_TRIAD.length]);
        healthyIdx += 1;
      }
    }

    let unfocusedIdx = 0;
    for (const s of orderedSeries) {
      const key = seriesKey(s);
      if (!map.has(key)) {
        map.set(key, HEALTHY_COOL_TRIAD[unfocusedIdx % HEALTHY_COOL_TRIAD.length]);
        unfocusedIdx += 1;
      }
    }

    return map;
  }, [orderedSeries, anomalyKindBySlot, highlightedKeys]);

  const renderOrderSeries = useMemo(() => {
    const dimmed: AnalyticsSeries[] = [];
    const highlightedHealthy: AnalyticsSeries[] = [];
    const highlightedFlagged: AnalyticsSeries[] = [];
    for (const s of orderedSeries) {
      if (!highlightedKeys.has(seriesKey(s))) {
        dimmed.push(s);
      } else if (anomalyKindBySlot.has(s.slot_code.toUpperCase())) {
        highlightedFlagged.push(s);
      } else {
        highlightedHealthy.push(s);
      }
    }
    return [...dimmed, ...highlightedHealthy, ...highlightedFlagged];
  }, [orderedSeries, highlightedKeys, anomalyKindBySlot]);

  const {
    chartData,
    diveTimestamps,
    tsToIso,
    pointLookup,
    replantMarkers,
    replantJumpMarkers,
    anomalyMarkers,
    trendSegments,
    lastPointIndexByKey,
    yMax,
    labelDeltaY,
  } = useMemo(() => {
    const dateSet = new Set<string>(dates);
    for (const s of orderedSeries) {
      for (const p of s.points) {
        if (p.date) dateSet.add(p.date);
      }
    }
    const sortedDates = Array.from(dateSet).sort();

    const tsMap = new Map<number, string>();
    const timestamps: number[] = [];
    const rows: ChartRow[] = [];
    const rowByDate = new Map<string, ChartRow>();

    for (const d of sortedDates) {
      const ts = isoToUtcMs(d);
      tsMap.set(ts, d);
      timestamps.push(ts);
      const row: ChartRow = { ts, date: d };
      rows.push(row);
      rowByDate.set(d, row);
    }

    const lookup = new Map<string, PointMeta>();
    const replants: { ts: number; label: string }[] = [];
    const seenReplantDates = new Set<string>();
    const lastIdx = new Map<string, number>();
    const endValues: { key: string; value: number }[] = [];
    const areaByMeasurementId = new Map<number, { ts: number; date: string; area: number }>();
    const maxAreaByDate = new Map<string, number>();
    let peakVal = 0;

    for (const s of orderedSeries) {
      const key = seriesKey(s);
      const sortedPts = [...s.points].sort((a, b) => a.date.localeCompare(b.date));
      if (s.replant_cycle > 1 && sortedPts.length > 0) {
        const firstDate = sortedPts[0].date;
        const markerKey = `${firstDate}:${s.series_label}`;
        if (!seenReplantDates.has(markerKey)) {
          seenReplantDates.add(markerKey);
          replants.push({ ts: isoToUtcMs(firstDate), label: `Replant ${s.series_label}` });
        }
      }
      let maxIdx = -1;
      let lastVal = 0;
      for (const pt of sortedPts) {
        const row = rowByDate.get(pt.date);
        if (!row) continue;
        if (pt.area_cm2 !== null && pt.area_cm2 !== undefined) {
          const area = Number(pt.area_cm2.toFixed(2));
          row[key] = area;
          areaByMeasurementId.set(pt.measurement_id, {
            ts: row.ts,
            date: pt.date,
            area,
          });
          if (area > peakVal) peakVal = area;
          if (highlightedKeys.has(key)) {
            const curMax = maxAreaByDate.get(pt.date) ?? 0;
            if (area > curMax) maxAreaByDate.set(pt.date, area);
          }
          const idx = sortedDates.indexOf(pt.date);
          if (idx >= maxIdx) {
            maxIdx = idx;
            lastVal = area;
          }
          const matchedAnom = anomalyByMeasurementId.get(pt.measurement_id);
          lookup.set(`${key}__${row.ts}`, {
            measurementId: pt.measurement_id,
            isAnomaly: matchedAnom !== undefined,
            anomalyKind: matchedAnom ? getAnomalyKind(matchedAnom.type) : undefined,
            areaCm2: area,
            seriesLabel: s.replant_cycle > 1 ? s.series_label : s.slot_code,
            slotCode: s.slot_code,
          });
        }
      }
      if (maxIdx >= 0) {
        lastIdx.set(key, maxIdx);
        if (highlightedKeys.has(key)) {
          endValues.push({ key, value: lastVal });
        }
      }
    }

    const computedYMax = Math.max(20, Math.ceil((peakVal * 1.1) / 10) * 10);
    const plotSpan = PLOT_BOTTOM - PLOT_TOP;

    const segments: TrendSegment[] = [];
    for (const a of anomalies) {
      if (a.type.toLowerCase() !== "calibration_dip") continue;
      const matchingSeries = orderedSeries.find(
        (s) =>
          s.slot_code.toUpperCase() === a.slot_code.toUpperCase() &&
          s.points.some((p) => p.measurement_id === a.measurement_id)
      );
      if (!matchingSeries) continue;
      const sortedValid = [...matchingSeries.points]
        .filter((p) => p.area_cm2 != null && Boolean(p.date))
        .sort((p1, p2) => p1.date.localeCompare(p2.date));
      const dipIdx = sortedValid.findIndex((p) => p.measurement_id === a.measurement_id);
      if (dipIdx > 0 && dipIdx < sortedValid.length - 1) {
        const prevPt = sortedValid[dipIdx - 1];
        const nextPt = sortedValid[dipIdx + 1];
        segments.push({
          id: `trend-${a.measurement_id}`,
          x1: isoToUtcMs(prevPt.date),
          y1: Number((prevPt.area_cm2 ?? 0).toFixed(2)),
          x2: isoToUtcMs(nextPt.date),
          y2: Number((nextPt.area_cm2 ?? 0).toFixed(2)),
        });
      }
    }

    // Detect large post-shrinkage replant jumps (e.g. E4 Sep 7.98 -> Nov 39.49 = 4.9×)
    const jumpMarkers: ReplantJumpMarker[] = [];
    for (const a of anomalies) {
      if (getAnomalyKind(a.type) !== "bio_risk") continue;
      const matchingSeries = orderedSeries.find(
        (s) =>
          s.slot_code.toUpperCase() === a.slot_code.toUpperCase() &&
          s.points.some((p) => p.measurement_id === a.measurement_id)
      );
      if (!matchingSeries) continue;
      const sortedValid = [...matchingSeries.points]
        .filter((p) => p.area_cm2 != null && Boolean(p.date))
        .sort((p1, p2) => p1.date.localeCompare(p2.date));
      const dipIdx = sortedValid.findIndex((p) => p.measurement_id === a.measurement_id);
      if (dipIdx >= 0 && dipIdx < sortedValid.length - 1) {
        const dipPt = sortedValid[dipIdx];
        const nextPt = sortedValid[dipIdx + 1];
        const dipArea = dipPt.area_cm2 ?? 0;
        const nextArea = nextPt.area_cm2 ?? 0;
        if (dipArea > 0 && nextArea / dipArea >= 2.5) {
          const ratio = nextArea / dipArea;
          const midTs = Math.round((isoToUtcMs(dipPt.date) + isoToUtcMs(nextPt.date)) / 2);
          jumpMarkers.push({
            id: `replant-jump-${a.measurement_id}`,
            ts: midTs,
            label: `${ratio.toFixed(1)}× replant?`,
          });
        }
      }
    }

    const markers: AnomalyMarker[] = [];
    for (const a of anomalies.slice(0, 4)) {
      const pt = areaByMeasurementId.get(a.measurement_id);
      if (pt) {
        const bundleMax = maxAreaByDate.get(pt.date) ?? pt.area;
        const kind = getAnomalyKind(a.type);
        const isLowTrough =
          kind === "bio_risk" || (pt.area < computedYMax * 0.25 && bundleMax > pt.area * 1.8);

        markers.push({
          anomaly: a,
          kind,
          ts: pt.ts,
          date: pt.date,
          areaCm2: pt.area,
          calloutText: formatInlineAnomalyCallout(a),
          placement: isLowTrough ? "trough_offset" : "above",
          dyOffset: isLowTrough ? -18 : -36,
        });
      }
    }

    const rawLabelItems = endValues.map((ev) => ({
      key: ev.key,
      rawY: PLOT_BOTTOM - (ev.value / computedYMax) * plotSpan,
    }));
    const resolvedDeltas = resolveLabelCollisions(
      rawLabelItems,
      MIN_LABEL_GAP_PX,
      PLOT_TOP + 6,
      PLOT_BOTTOM - 4
    );

    return {
      chartData: rows,
      diveTimestamps: timestamps,
      tsToIso: tsMap,
      pointLookup: lookup,
      replantMarkers: replants,
      replantJumpMarkers: jumpMarkers,
      anomalyMarkers: markers,
      trendSegments: segments,
      lastPointIndexByKey: lastIdx,
      yMax: computedYMax,
      labelDeltaY: resolvedDeltas,
    };
  }, [dates, orderedSeries, anomalies, anomalyByMeasurementId, highlightedKeys]);

  const toggleSeriesHighlight = (key: string) => {
    if (showAllTracks) {
      setShowAllTracks(false);
      setManualPins(new Set());
      return;
    }
    setManualPins((prev) => {
      const next = new Set(prev);
      if (next.has(key)) {
        next.delete(key);
      } else {
        next.add(key);
      }
      return next;
    });
  };

  const renderTooltip = ({ active, payload, label }: CustomTooltipProps) => {
    if (!active || !payload || payload.length === 0 || label === undefined || label === null) {
      return null;
    }

    const labelTs = Number(label);
    const labelIso = tsToIso.get(labelTs) ?? String(label);
    const dateAnomalies = anomalies.filter((a) => a.date === labelIso);
    const items = payload
      .filter((entry) => entry.value !== null && entry.value !== undefined)
      .sort((a, b) => {
        const aHi = highlightedKeys.has(String(a.dataKey ?? "")) ? 1 : 0;
        const bHi = highlightedKeys.has(String(b.dataKey ?? "")) ? 1 : 0;
        if (aHi !== bHi) return bHi - aHi;
        return Number(b.value ?? 0) - Number(a.value ?? 0);
      });

    return (
      <div className="surface-popover rounded-xl p-3 min-w-[210px] max-w-[280px] space-y-2">
        <div className="flex items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] pb-1.5">
          <span className="text-xs font-semibold text-[var(--color-text-primary)] tabular-nums">
            {formatDateFull(labelIso)}
          </span>
          <span className="text-xs text-[var(--color-text-muted)] tabular-nums">
            {items.length} {items.length === 1 ? "track" : "tracks"}
          </span>
        </div>

        <div className="space-y-1 max-h-44 overflow-y-auto pr-0.5">
          {items.slice(0, 8).map((entry) => {
            const key = String(entry.dataKey ?? "");
            const meta = pointLookup.get(`${key}__${labelTs}`);
            const isHighlighted = highlightedKeys.has(key);
            const style = seriesStyleMap.get(key);
            return (
              <div
                key={key}
                className={`flex items-center justify-between gap-3 text-xs ${
                  isHighlighted ? "opacity-100" : "opacity-60"
                }`}
              >
                <span className="flex items-center gap-1.5 min-w-0">
                  <span
                    className="h-2 w-2 rounded-full shrink-0"
                    style={{
                      backgroundColor: isHighlighted
                        ? style?.stroke || "#38BDF8"
                        : DIMMED_TRACK_STROKE,
                    }}
                  />
                  <span className="font-medium text-[var(--color-text-primary)] truncate tabular-nums">
                    {entry.name}
                  </span>
                  {meta?.isAnomaly &&
                    (meta.anomalyKind === "bio_risk" ? (
                      <TrendingDown
                        className="h-3 w-3 text-rose-400 shrink-0"
                        strokeWidth={1.75}
                      />
                    ) : (
                      <AlertTriangle
                        className="h-3 w-3 text-amber-400 shrink-0"
                        strokeWidth={1.75}
                      />
                    ))}
                </span>
                <span className="font-semibold text-[var(--color-text-primary)] tabular-nums shrink-0">
                  {formatAreaCm2(Number(entry.value), 2)}
                </span>
              </div>
            );
          })}
          {items.length > 8 && (
            <p className="text-xs text-[var(--color-text-muted)] pt-0.5 tabular-nums">
              +{items.length - 8} more fragments
            </p>
          )}
        </div>

        {dateAnomalies.length > 0 && (
          <div
            className={
              getAnomalyKind(dateAnomalies[0].type) === "bio_risk"
                ? "rounded-lg bg-rose-500/15 border border-rose-400/40 px-2.5 py-1.5 text-xs text-rose-200 leading-snug"
                : "rounded-lg bg-amber-500/15 border border-amber-400/40 px-2.5 py-1.5 text-xs text-amber-200 leading-snug"
            }
          >
            <span className="font-semibold">{formatAnomalyType(dateAnomalies[0].type)}:</span>{" "}
            {dateAnomalies[0].message}
          </div>
        )}

        <p className="text-xs text-[var(--color-text-muted)]">
          Click any highlighted point to inspect in Review
        </p>
      </div>
    );
  };

  const dimmedCount = Math.max(0, orderedSeries.length - highlightedKeys.size);
  const highlightedSeriesList = orderedSeries.filter((s) => highlightedKeys.has(seriesKey(s)));

  return (
    <Card padding="none" className="rounded-2xl p-3 flex flex-col gap-2 h-full">
      {/* Single-Line Header Row: Title + Semantically Colored Anomaly Jump Pills */}
      <div className="flex flex-wrap items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-1.5 shrink-0">
          <LineChartIcon
            className="h-4 w-4 text-[var(--color-accent-text)] shrink-0"
            strokeWidth={1.5}
          />
          <h2 className="text-[0.9375rem] font-semibold tracking-[-0.01em] text-[var(--color-text-primary)] whitespace-nowrap">
            Longitudinal Growth (cm²)
          </h2>
        </div>

        {anomalies.length > 0 && (
          <div className="flex flex-wrap items-center gap-1.5">
            {anomalies.slice(0, 2).map((anomaly) => {
              const kind = getAnomalyKind(anomaly.type);
              const isBioRisk = kind === "bio_risk" || anomaly.severity === "critical";
              const isCalibrationDip = anomaly.type.toLowerCase() === "calibration_dip";
              const deltaText = isCalibrationDip
                ? `${formatSignedDeltaPct(anomaly.delta_pct)} vs trend`
                : formatSignedDeltaPct(anomaly.delta_pct);

              return (
                <button
                  key={`${anomaly.measurement_id}-${anomaly.date}-${anomaly.slot_code}`}
                  type="button"
                  onClick={() => onJumpToMeasurement(anomaly.measurement_id)}
                  title={`${formatDateShort(anomaly.date)} · ${formatAnomalyType(anomaly.type)} (${deltaText}) · ${anomaly.slot_code} — ${anomaly.message}`}
                  className={[
                    "tap-clean inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-xs font-semibold cursor-pointer whitespace-nowrap",
                    "border transition-[background-color,border-color,transform] duration-150 ease-out active:scale-[0.96]",
                    "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--color-accent-solid)]",
                    isBioRisk
                      ? "bg-rose-500/15 text-rose-200 border-rose-400/40 hover:border-rose-400"
                      : "bg-amber-500/15 text-amber-200 border-amber-400/40 hover:border-amber-400",
                  ].join(" ")}
                >
                  {isBioRisk ? (
                    <TrendingDown className="h-3 w-3 shrink-0 text-rose-300" strokeWidth={1.75} />
                  ) : (
                    <AlertTriangle className="h-3 w-3 shrink-0 text-amber-300" strokeWidth={1.75} />
                  )}
                  <span className="tabular-nums">
                    {formatDateShort(anomaly.date)} · {formatAnomalyTypeCompact(anomaly.type)} (
                    {deltaText}) · {anomaly.slot_code}
                  </span>
                  <ArrowUpRight className="h-3 w-3 shrink-0" strokeWidth={1.75} />
                </button>
              );
            })}
            {anomalies.length > 2 && (
              <Badge
                tone="warning"
                icon={<AlertTriangle className="h-3 w-3" strokeWidth={1.75} />}
              >
                +{anomalies.length - 2}
              </Badge>
            )}
          </div>
        )}
      </div>

      {/* Recharts Line Chart — True Elapsed-Time X-Axis Scale, Horizontal 12px Area Caption */}
      {chartData.length === 0 || orderedSeries.length === 0 ? (
        <div className="flex-1 min-h-[205px] flex flex-col items-center justify-center rounded-xl bg-[var(--color-bg-elevated)]/50 border border-[var(--color-border-subtle)] p-4 text-center">
          <LineChartIcon className="h-6 w-6 text-[var(--color-text-muted)] mb-1.5" strokeWidth={1.5} />
          <p className="text-sm font-medium text-[var(--color-text-primary)]">
            No longitudinal points match the current filter
          </p>
          <p className="text-xs text-[var(--color-text-muted)] mt-0.5">
            Try switching species or selecting another nursery above.
          </p>
        </div>
      ) : (
        <div className="flex-1 min-h-0 flex flex-col w-full rounded-xl bg-[var(--color-bg-canvas)]/55 border border-[var(--color-border-subtle)]/70 px-1.5 pt-1.5 pb-1">
          <div className="px-1.5 pb-0.5 text-xs font-medium text-[var(--color-text-secondary)] leading-none shrink-0">
            Area (cm²)
          </div>
          <div className="flex-1 min-h-[220px] w-full">
            <ResponsiveContainer width="100%" height="100%" minHeight={220}>
              <LineChart
                data={chartData}
                margin={{ top: PLOT_TOP, right: 44, left: 0, bottom: 2 }}
              >
                <CartesianGrid
                  stroke="rgba(255,255,255,0.09)"
                  strokeDasharray="3 3"
                  vertical={false}
                />
                <XAxis
                  dataKey="ts"
                  type="number"
                  scale="time"
                  domain={["dataMin", "dataMax"]}
                  ticks={diveTimestamps}
                  padding={{ left: 12, right: 12 }}
                  height={24}
                  tickFormatter={(val: number) => {
                    const iso = tsToIso.get(val) ?? new Date(val).toISOString().slice(0, 10);
                    return formatDateShort(iso);
                  }}
                  stroke="var(--color-border-subtle)"
                  tick={{ fill: "#CBD5E1", fontSize: 12 }}
                  tickLine={false}
                  axisLine={{ stroke: "rgba(255,255,255,0.14)" }}
                  dy={3}
                />
                <YAxis
                  domain={[0, yMax]}
                  stroke="var(--color-border-subtle)"
                  tick={{ fill: "#CBD5E1", fontSize: 12 }}
                  tickLine={false}
                  axisLine={false}
                  width={36}
                  tickFormatter={(val: number) => String(Math.round(val))}
                />
                <Tooltip
                  content={renderTooltip}
                  cursor={{
                    stroke: "var(--color-border-strong)",
                    strokeWidth: 1,
                    strokeDasharray: "4 4",
                  }}
                />

                {replantMarkers.slice(0, 3).map((marker) => (
                  <ReferenceLine
                    key={`${marker.ts}-${marker.label}`}
                    x={marker.ts}
                    stroke="var(--color-border-strong)"
                    strokeDasharray="4 4"
                    label={{
                      value: marker.label,
                      position: "top",
                      fill: "var(--color-text-secondary)",
                      fontSize: 10,
                    }}
                  />
                ))}

                {/* Subtle Dashed Expected-Trend Bridge Across Calibration Dips (May -> Sep on B1) */}
                {trendSegments.map((seg) => (
                  <ReferenceLine
                    key={seg.id}
                    segment={[
                      { x: seg.x1, y: seg.y1 },
                      { x: seg.x2, y: seg.y2 },
                    ]}
                    stroke="#F59E0B"
                    strokeWidth={1.5}
                    strokeDasharray="3 3"
                    strokeOpacity={0.42}
                  />
                ))}

                {/* Subtle Vertical Rose Marker Highlighting Large Post-Shrinkage Replant Jumps (anchored in upper open sky near y ≈ 104 cm²) */}
                {replantJumpMarkers.map((jm) => (
                  <ReferenceLine
                    key={jm.id}
                    x={jm.ts}
                    stroke="#FB7185"
                    strokeOpacity={0.5}
                    strokeDasharray="3 4"
                    label={(labelProps: { viewBox?: { x?: number; y?: number; height?: number } }) => {
                      const vx = labelProps.viewBox?.x;
                      const vyTop = labelProps.viewBox?.y ?? PLOT_TOP;
                      const vHeight = labelProps.viewBox?.height ?? (PLOT_BOTTOM - PLOT_TOP);
                      if (vx === undefined) return <g />;
                      const targetRatio = Math.min(0.24, Math.max(0.1, 1 - 104 / Math.max(110, yMax)));
                      const pillH = 18;
                      const pillW = Math.max(76, jm.label.length * 6.2 + 12);
                      const pillCenterY = vyTop + Math.max(22, Math.min(36, targetRatio * vHeight));
                      const pillY = pillCenterY - pillH / 2;
                      const pillX = vx - pillW / 2;
                      return (
                        <g>
                          <rect
                            x={pillX}
                            y={pillY}
                            width={pillW}
                            height={pillH}
                            rx={4}
                            fill="#081424"
                            fillOpacity={0.94}
                            stroke="#FB7185"
                            strokeOpacity={0.55}
                            strokeWidth={1}
                          />
                          <text
                            x={vx}
                            y={pillY + 12.5}
                            textAnchor="middle"
                            fill="#FDA4AF"
                            fontSize={10.5}
                            fontWeight={600}
                            style={{ fontVariantNumeric: "tabular-nums" }}
                          >
                            {jm.label}
                          </text>
                        </g>
                      );
                    }}
                  />
                ))}

                {renderOrderSeries.map((s) => {
                  const key = seriesKey(s);
                  const isHighlighted = highlightedKeys.has(key);
                  const isFlaggedTrack = anomalyKindBySlot.has(s.slot_code.toUpperCase());
                  const focusStyle = seriesStyleMap.get(key) ?? HEALTHY_COOL_TRIAD[0];
                  const strokeColor = isHighlighted ? focusStyle.stroke : DIMMED_TRACK_STROKE;
                  const isReplantCycle = s.replant_cycle > 1;
                  const dashPattern = isHighlighted
                    ? isReplantCycle
                      ? "6 3"
                      : focusStyle.dash
                    : undefined;
                  const lastIdx = lastPointIndexByKey.get(key) ?? -1;
                  const resolvedDeltaY = labelDeltaY.get(key) ?? 0;
                  const showEndLabel = isHighlighted && !showAllTracks;
                  const displayName = isReplantCycle ? s.series_label : s.slot_code;

                  return (
                    <Line
                      key={key}
                      type="monotone"
                      dataKey={key}
                      name={displayName}
                      stroke={strokeColor}
                      strokeWidth={isHighlighted ? (isFlaggedTrack ? 3 : 2.4) : 1.25}
                      strokeOpacity={isHighlighted ? 1 : 0.14}
                      strokeDasharray={dashPattern}
                      connectNulls
                      isAnimationActive={false}
                      dot={
                        !isHighlighted
                          ? false
                          : (dotProps: {
                              cx?: number;
                              cy?: number;
                              payload?: ChartRow;
                              index?: number;
                            }) => {
                              const { cx, cy, payload, index } = dotProps;
                              const dotKey = `dot-${key}-${index ?? 0}`;
                              if (cx === undefined || cy === undefined || !payload) {
                                return <g key={dotKey} />;
                              }
                              const meta = pointLookup.get(`${key}__${payload.ts}`);
                              if (!meta) return <g key={dotKey} />;

                              const isLast = showEndLabel && index === lastIdx;
                              const labelY = cy + resolvedDeltaY;
                              const needsLeader = Math.abs(resolvedDeltaY) > 3;

                              return (
                                <g
                                  key={dotKey}
                                  className="cursor-pointer"
                                  onClick={() => onJumpToMeasurement(meta.measurementId)}
                                >
                                  {!meta.isAnomaly && (
                                    <circle
                                      cx={cx}
                                      cy={cy}
                                      r={4}
                                      fill={strokeColor}
                                      stroke="#0A1626"
                                      strokeWidth={1.75}
                                    />
                                  )}
                                  {isLast && (
                                    <>
                                      {needsLeader && (
                                        <polyline
                                          points={`${cx + 6},${cy} ${cx + 10},${cy} ${cx + 14},${labelY}`}
                                          fill="none"
                                          stroke={strokeColor}
                                          strokeOpacity={0.6}
                                          strokeWidth={1}
                                        />
                                      )}
                                      <text
                                        x={cx + (needsLeader ? 17 : 9)}
                                        y={labelY + 3.5}
                                        fill={strokeColor}
                                        fontSize={11}
                                        fontWeight={600}
                                        style={{ fontVariantNumeric: "tabular-nums" }}
                                      >
                                        {displayName}
                                      </text>
                                    </>
                                  )}
                                </g>
                              );
                            }
                      }
                      activeDot={
                        !isHighlighted
                          ? {
                              r: 3.5,
                              fill: DIMMED_TRACK_STROKE,
                              stroke: "#0A1626",
                              strokeWidth: 1.5,
                            }
                          : (dotProps: {
                              cx?: number;
                              cy?: number;
                              payload?: ChartRow;
                              index?: number;
                            }) => {
                              const { cx, cy, payload, index } = dotProps;
                              const dotKey = `active-${key}-${index ?? 0}`;
                              if (cx === undefined || cy === undefined || !payload) {
                                return <g key={dotKey} />;
                              }
                              const meta = pointLookup.get(`${key}__${payload.ts}`);
                              const fillDot = meta?.isAnomaly
                                ? meta.anomalyKind === "bio_risk"
                                  ? "#FB7185"
                                  : "#F59E0B"
                                : strokeColor;
                              return (
                                <circle
                                  key={dotKey}
                                  cx={cx}
                                  cy={cy}
                                  r={meta?.isAnomaly ? 7 : 5.5}
                                  fill={fillDot}
                                  stroke="var(--color-text-primary)"
                                  strokeWidth={2}
                                  className="cursor-pointer"
                                  onClick={() => {
                                    if (meta) onJumpToMeasurement(meta.measurementId);
                                  }}
                                />
                              );
                            }
                      }
                    />
                  );
                })}

                {/* Collision-Free Top-Layer Semantic SVG Pill Callouts (Rose for Bio-Risk, Amber for Calib Dip) */}
                {anomalyMarkers.map((m) => {
                  const accentStroke = m.kind === "bio_risk" ? "#FB7185" : "#F59E0B";
                  const textFill = m.kind === "bio_risk" ? "#FDA4AF" : "#FBBF24";
                  return (
                    <ReferenceDot
                      key={`anom-ref-${m.anomaly.measurement_id}`}
                      x={m.ts}
                      y={m.areaCm2}
                      r={6}
                      fill={accentStroke}
                      stroke="#EEF2F7"
                      strokeWidth={1.5}
                      className="cursor-pointer"
                      onClick={() => onJumpToMeasurement(m.anomaly.measurement_id)}
                      label={(labelProps: { viewBox?: { x?: number; y?: number } }) => {
                        const vx = labelProps.viewBox?.x;
                        const vy = labelProps.viewBox?.y;
                        if (vx === undefined || vy === undefined) return <g />;

                        const pillW = Math.max(58, m.calloutText.length * 6.3 + 12);
                        const pillH = 18;

                        if (m.placement === "trough_offset") {
                          const pillCenterX = vx + 48;
                          const pillX = pillCenterX - pillW / 2;
                          const pillCenterY = Math.max(PLOT_TOP + 12, vy + m.dyOffset);
                          const pillY = pillCenterY - pillH / 2;

                          return (
                            <g
                              className="cursor-pointer"
                              onClick={() => onJumpToMeasurement(m.anomaly.measurement_id)}
                            >
                              <line
                                x1={vx + 5}
                                y1={vy - 2}
                                x2={pillX}
                                y2={pillCenterY}
                                stroke="#060E1A"
                                strokeWidth={3}
                                strokeLinecap="round"
                              />
                              <line
                                x1={vx + 5}
                                y1={vy - 2}
                                x2={pillX}
                                y2={pillCenterY}
                                stroke={accentStroke}
                                strokeWidth={1}
                                strokeDasharray="2 2"
                                strokeOpacity={0.95}
                              />
                              <rect
                                x={pillX}
                                y={pillY}
                                width={pillW}
                                height={pillH}
                                rx={4}
                                fill="#081424"
                                fillOpacity={0.96}
                                stroke={accentStroke}
                                strokeWidth={1}
                              />
                              <text
                                x={pillCenterX}
                                y={pillY + 12.5}
                                textAnchor="middle"
                                fill={textFill}
                                fontSize={10.5}
                                fontWeight={600}
                                style={{ fontVariantNumeric: "tabular-nums" }}
                              >
                                {m.calloutText}
                              </text>
                            </g>
                          );
                        }

                        const pillBottomY = Math.max(pillH + 2, vy + m.dyOffset);
                        const pillY = pillBottomY - pillH;
                        const pillX = vx - pillW / 2;

                        return (
                          <g
                            className="cursor-pointer"
                            onClick={() => onJumpToMeasurement(m.anomaly.measurement_id)}
                          >
                            <line
                              x1={vx}
                              y1={vy - 7}
                              x2={vx}
                              y2={pillBottomY}
                              stroke="#060E1A"
                              strokeWidth={3}
                              strokeLinecap="round"
                            />
                            <line
                              x1={vx}
                              y1={vy - 7}
                              x2={vx}
                              y2={pillBottomY}
                              stroke={accentStroke}
                              strokeWidth={1}
                              strokeDasharray="3 3"
                              strokeOpacity={0.95}
                            />
                            <rect
                              x={pillX}
                              y={pillY}
                              width={pillW}
                              height={pillH}
                              rx={4}
                              fill="#081424"
                              fillOpacity={0.96}
                              stroke={accentStroke}
                              strokeWidth={1}
                            />
                            <text
                              x={vx}
                              y={pillY + 12.5}
                              textAnchor="middle"
                              fill={textFill}
                              fontSize={10.5}
                              fontWeight={600}
                              style={{ fontVariantNumeric: "tabular-nums" }}
                            >
                              {m.calloutText}
                            </text>
                          </g>
                        );
                      }}
                    />
                  );
                })}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Compact Bottom Legend Strip with Semantically Matched Swatches & Icons + Inline Show All */}
      {orderedSeries.length > 0 && (
        <div className="flex flex-wrap items-center justify-between gap-1.5 shrink-0">
          <div className="flex flex-wrap items-center gap-1.5 min-w-0">
            {(showAllTracks ? orderedSeries : highlightedSeriesList).map((s) => {
              const key = seriesKey(s);
              const focusStyle = seriesStyleMap.get(key) ?? HEALTHY_COOL_TRIAD[0];
              const isReplant = s.replant_cycle > 1;
              const dashPattern = isReplant ? "6 3" : focusStyle.dash;
              const chipLabel = isReplant ? s.series_label : s.slot_code;
              const anomKind = anomalyKindBySlot.get(s.slot_code.toUpperCase());

              return (
                <button
                  key={key}
                  type="button"
                  onClick={() => toggleSeriesHighlight(key)}
                  title={`${chipLabel} · ${s.species || "Acropora sp."} (${s.structure_name})`}
                  className="tap-clean inline-flex items-center gap-1.5 rounded-md px-2 py-0.5 text-xs font-medium bg-[var(--color-bg-elevated)] text-[var(--color-text-primary)] border border-[var(--color-border-subtle)] hover:border-[var(--color-border-strong)] transition-[background-color,border-color,transform] duration-150 ease-out active:scale-[0.96] cursor-pointer tabular-nums focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--color-accent-solid)]"
                >
                  <svg
                    aria-hidden="true"
                    width="18"
                    height="6"
                    viewBox="0 0 18 6"
                    className="shrink-0"
                  >
                    <line
                      x1="0"
                      y1="3"
                      x2="18"
                      y2="3"
                      stroke={focusStyle.stroke}
                      strokeWidth="2.4"
                      strokeDasharray={dashPattern}
                      strokeLinecap="round"
                    />
                  </svg>
                  <span>{chipLabel}</span>
                  {isReplant && (
                    <GitBranch
                      className="h-3 w-3 text-[var(--color-accent-text)] shrink-0"
                      strokeWidth={1.75}
                    />
                  )}
                  {anomKind === "bio_risk" && (
                    <TrendingDown className="h-3 w-3 text-rose-400 shrink-0" strokeWidth={1.75} />
                  )}
                  {anomKind === "calibration" && (
                    <AlertTriangle className="h-3 w-3 text-amber-400 shrink-0" strokeWidth={1.75} />
                  )}
                </button>
              );
            })}

            {!showAllTracks && dimmedCount > 0 && (
              <button
                type="button"
                onClick={() => {
                  setShowAllTracks(true);
                  setManualPins(new Set());
                }}
                title={`Show all ${orderedSeries.length} coral tracks`}
                className="tap-clean inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-xs text-slate-300 bg-slate-800/60 hover:bg-slate-700/60 hover:text-slate-100 border border-white/10 transition-[background-color,color,border-color,transform] duration-150 ease-out active:scale-[0.96] cursor-pointer tabular-nums focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--color-accent-solid)]"
              >
                <span
                  aria-hidden="true"
                  className="inline-block h-0.5 w-3 rounded-full shrink-0 opacity-60"
                  style={{ backgroundColor: DIMMED_TRACK_STROKE }}
                />
                <span>+{dimmedCount} dimmed</span>
              </button>
            )}
          </div>

          {orderedSeries.length > 5 && (
            <button
              type="button"
              onClick={() => {
                setShowAllTracks((prev) => !prev);
                setManualPins(new Set());
              }}
              className="tap-clean inline-flex items-center gap-1.5 rounded-md px-2.5 py-0.5 text-xs font-medium bg-[var(--color-bg-elevated)] text-[var(--color-text-secondary)] border border-[var(--color-border-strong)] hover:text-[var(--color-text-primary)] hover:bg-[var(--color-bg-hover)] transition-[background-color,color,border-color,transform] duration-150 ease-out active:scale-[0.96] cursor-pointer whitespace-nowrap tabular-nums focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--color-accent-solid)]"
            >
              {showAllTracks ? (
                <SlidersHorizontal className="h-3 w-3 shrink-0" strokeWidth={1.5} />
              ) : (
                <Eye className="h-3 w-3 shrink-0" strokeWidth={1.5} />
              )}
              <span>{showAllTracks ? "Focus Key 5" : `Show All ${orderedSeries.length}`}</span>
            </button>
          )}
        </div>
      )}
    </Card>
  );
}
