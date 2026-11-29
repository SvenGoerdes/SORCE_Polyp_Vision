import { useMemo, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  type TooltipProps,
  XAxis,
  YAxis,
} from "recharts";
import type { NameType, ValueType } from "recharts/types/component/DefaultTooltipContent";
import { LineChart as LineChartIcon } from "lucide-react";
import type { AnalyticsAnomaly, AnalyticsSeries } from "../../lib/types";
import { formatAreaCm2, formatDateFull, formatDateShort } from "../../lib/format";
import { Card } from "../ui/Card";
import { Select } from "../ui/Select";

export interface GrowthCurveChartProps {
  dates: string[];
  series: AnalyticsSeries[];
  anomalies: AnalyticsAnomaly[];
  onJumpToMeasurement: (measurementId: number) => void;
}

const SELECTED_CORAL_STROKE = "#3DC6D4";

const MULTI_TRACK_PALETTE: string[] = [
  "#3DC6D4", // Ocean Teal
  "#38BDF8", // Ocean Sky
  "#7DD3FC", // Light Sky
  "#34D399", // Sea Emerald
  "#60A5FA", // Soft Azure
  "#CBD5E1", // Ice Slate
  "#FBBF24", // Warm Amber
  "#2DD4BF", // Reef Teal
  "#93C5FD", // Pale Blue
  "#FB7185", // Coral Rose
  "#22D3EE", // Bright Cyan
  "#94A3B8", // Cool Slate
];

interface ChartRow {
  ts: number;
  date: string;
  [key: string]: string | number | null | undefined;
}

interface PointMeta {
  measurementId: number;
  areaCm2: number;
  seriesLabel: string;
  slotCode: string;
}

type CustomTooltipProps = TooltipProps<ValueType, NameType>;

function seriesKey(s: AnalyticsSeries): string {
  return `${s.slot_id}:${s.replant_cycle}`;
}

function seriesDisplayName(s: AnalyticsSeries): string {
  return s.replant_cycle > 1 ? s.series_label : s.slot_code;
}

function isoToUtcMs(iso: string): number {
  const parsed = Date.parse(`${iso}T00:00:00Z`);
  return Number.isNaN(parsed) ? 0 : parsed;
}

export function GrowthCurveChart({
  dates,
  series,
  onJumpToMeasurement,
}: GrowthCurveChartProps) {
  const [selectedSeriesKey, setSelectedSeriesKey] = useState<string>("");

  const orderedSeries = useMemo(() => {
    return [...series].sort((a, b) => {
      if (a.slot_code !== b.slot_code) {
        return a.slot_code.localeCompare(b.slot_code, undefined, { numeric: true });
      }
      return a.replant_cycle - b.replant_cycle;
    });
  }, [series]);

  const activeSeriesKey = useMemo(() => {
    if (!selectedSeriesKey) return "";
    return orderedSeries.some((s) => seriesKey(s) === selectedSeriesKey)
      ? selectedSeriesKey
      : "";
  }, [selectedSeriesKey, orderedSeries]);

  const isSingleCoralMode = activeSeriesKey !== "";

  const visibleSeries = useMemo(() => {
    if (!isSingleCoralMode) return orderedSeries;
    return orderedSeries.filter((s) => seriesKey(s) === activeSeriesKey);
  }, [orderedSeries, isSingleCoralMode, activeSeriesKey]);

  const seriesColorMap = useMemo(() => {
    const map = new Map<string, string>();
    orderedSeries.forEach((s, idx) => {
      map.set(seriesKey(s), MULTI_TRACK_PALETTE[idx % MULTI_TRACK_PALETTE.length]);
    });
    return map;
  }, [orderedSeries]);

  const { chartData, diveTimestamps, tsToIso, pointLookup, yMax } = useMemo(() => {
    const dateSet = new Set<string>(dates);
    for (const s of visibleSeries) {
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
    let peakVal = 0;

    for (const s of visibleSeries) {
      const key = seriesKey(s);
      const displayName = seriesDisplayName(s);
      const sortedPts = [...s.points].sort((a, b) => a.date.localeCompare(b.date));
      for (const pt of sortedPts) {
        const row = rowByDate.get(pt.date);
        if (!row) continue;
        if (pt.area_cm2 !== null && pt.area_cm2 !== undefined) {
          const area = Number(pt.area_cm2.toFixed(2));
          row[key] = area;
          if (area > peakVal) peakVal = area;
          lookup.set(`${key}__${row.ts}`, {
            measurementId: pt.measurement_id,
            areaCm2: area,
            seriesLabel: displayName,
            slotCode: s.slot_code,
          });
        }
      }
    }

    const computedYMax = isSingleCoralMode
      ? Math.max(10, Math.ceil((peakVal * 1.15) / 5) * 5)
      : Math.max(20, Math.ceil((peakVal * 1.1) / 10) * 10);

    return {
      chartData: rows,
      diveTimestamps: timestamps,
      tsToIso: tsMap,
      pointLookup: lookup,
      yMax: computedYMax,
    };
  }, [dates, visibleSeries, isSingleCoralMode]);

  const renderTooltip = ({ active, payload, label }: CustomTooltipProps) => {
    if (!active || !payload || payload.length === 0 || label === undefined || label === null) {
      return null;
    }

    const labelTs = Number(label);
    const labelIso = tsToIso.get(labelTs) ?? String(label);
    const items = payload
      .filter((entry) => entry.value !== null && entry.value !== undefined)
      .sort((a, b) => Number(b.value ?? 0) - Number(a.value ?? 0));

    if (items.length === 0) return null;

    return (
      <div className="surface-popover rounded-xl p-3 min-w-[200px] max-w-[260px] space-y-2">
        <div className="flex items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] pb-1.5">
          <span className="text-xs font-semibold text-[var(--color-text-primary)] tabular-nums">
            {formatDateFull(labelIso)}
          </span>
          <span className="text-xs text-[var(--color-text-muted)] tabular-nums">
            {items.length} {items.length === 1 ? "track" : "tracks"}
          </span>
        </div>

        <div className="space-y-1 max-h-48 overflow-y-auto pr-0.5">
          {items.slice(0, 8).map((entry) => {
            const key = String(entry.dataKey ?? "");
            const strokeColor = isSingleCoralMode
              ? SELECTED_CORAL_STROKE
              : seriesColorMap.get(key) ?? SELECTED_CORAL_STROKE;
            return (
              <div key={key} className="flex items-center justify-between gap-3 text-xs">
                <span className="flex items-center gap-1.5 min-w-0">
                  <span
                    className="h-2 w-2 rounded-full shrink-0"
                    style={{ backgroundColor: strokeColor }}
                  />
                  <span className="font-medium text-[var(--color-text-primary)] truncate tabular-nums">
                    {entry.name}
                  </span>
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
      </div>
    );
  };

  return (
    <Card padding="none" className="rounded-2xl p-3 flex flex-col gap-2 h-full">
      {/* Clean Single-Line Header Row with Coral Filter Dropdown */}
      <div className="flex items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-1.5 min-w-0">
          <LineChartIcon
            className="h-4 w-4 text-[var(--color-accent-text)] shrink-0"
            strokeWidth={1.5}
          />
          <h2 className="text-[0.9375rem] font-semibold tracking-[-0.01em] text-[var(--color-text-primary)] whitespace-nowrap truncate">
            Longitudinal Growth (cm²)
          </h2>
        </div>

        <Select
          aria-label="Filter coral track"
          value={activeSeriesKey}
          onChange={(e) => setSelectedSeriesKey(e.target.value)}
          disabled={orderedSeries.length === 0}
          wrapperClassName="w-[152px] shrink-0"
          className="rounded-lg pl-2.5 py-1 text-xs font-medium min-h-7 tabular-nums"
        >
          <option value="">All Corals ({orderedSeries.length})</option>
          {orderedSeries.map((s) => {
            const key = seriesKey(s);
            return (
              <option key={key} value={key}>
                {seriesDisplayName(s)}
              </option>
            );
          })}
        </Select>
      </div>

      {/* Recharts Line Chart — Clean Elapsed-Time X-Axis Scale */}
      {chartData.length === 0 || visibleSeries.length === 0 ? (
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
              <LineChart data={chartData} margin={{ top: 10, right: 16, left: 0, bottom: 2 }}>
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

                {visibleSeries.map((s) => {
                  const key = seriesKey(s);
                  const displayName = seriesDisplayName(s);
                  const strokeColor = isSingleCoralMode
                    ? SELECTED_CORAL_STROKE
                    : seriesColorMap.get(key) ?? SELECTED_CORAL_STROKE;

                  return (
                    <Line
                      key={key}
                      type="monotone"
                      dataKey={key}
                      name={displayName}
                      stroke={strokeColor}
                      strokeWidth={isSingleCoralMode ? 2.75 : 1.9}
                      strokeOpacity={isSingleCoralMode ? 1 : 0.88}
                      connectNulls
                      isAnimationActive={false}
                      dot={(dotProps: {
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

                        return (
                          <circle
                            key={dotKey}
                            cx={cx}
                            cy={cy}
                            r={isSingleCoralMode ? 4.5 : 2.75}
                            fill={strokeColor}
                            stroke="#0A1626"
                            strokeWidth={isSingleCoralMode ? 1.75 : 1.25}
                            className="cursor-pointer"
                            onClick={() => onJumpToMeasurement(meta.measurementId)}
                          />
                        );
                      }}
                      activeDot={(dotProps: {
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
                        return (
                          <circle
                            key={dotKey}
                            cx={cx}
                            cy={cy}
                            r={isSingleCoralMode ? 6.5 : 5}
                            fill={strokeColor}
                            stroke="var(--color-text-primary)"
                            strokeWidth={2}
                            className="cursor-pointer"
                            onClick={() => {
                              if (meta) onJumpToMeasurement(meta.measurementId);
                            }}
                          />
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
    </Card>
  );
}
