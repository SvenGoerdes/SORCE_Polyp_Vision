import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Check, Crop, Loader2, Maximize2, Ruler, X } from "lucide-react";
import type { MeasurementDetail, SamPoint } from "../../lib/types";
import {
  apiUrl,
  measurementCropUrl,
  measurementImageUrl,
  transparentCropUrl,
} from "../../lib/api";
import {
  formatAreaCm2,
  formatDateShort,
  formatGrowthPct,
  getConditionMeta,
} from "../../lib/format";
import { Badge } from "../ui/Badge";
import { Button } from "../ui/Button";
import type { CanvasTool } from "./CanvasToolbar";

export interface CoralHistoryPoint {
  id: number;
  dive_date: string;
  area_cm2: number | null;
}

export interface CoralCanvasProps {
  measurement: MeasurementDetail;
  coralHistory?: CoralHistoryPoint[];
  tool: CanvasTool;
  maskOpacity: number;
  zoom: number;
  onZoomChange: (next: number) => void;
  samPoints: SamPoint[];
  onAddSamPoint: (pt: SamPoint) => void;
  onCalibrateRuler: (p1: [number, number], p2: [number, number], knownCm: number) => void;
  comparePrevious: boolean;
  isBusy?: boolean;
  busyLabel?: string;
}

function formatMonthYr(isoDate: string): string {
  const parts = isoDate.split("-");
  if (parts.length < 2) return isoDate;
  const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const mIdx = Number(parts[1]) - 1;
  const yr = parts[0].slice(-2);
  return mIdx >= 0 && mIdx < 12 ? `${months[mIdx]} '${yr}` : isoDate;
}

interface DrawRect {
  x: number;
  y: number;
  w: number;
  h: number;
  scaleX: number;
  scaleY: number;
}

export function CoralCanvas({
  measurement,
  coralHistory,
  tool,
  maskOpacity,
  zoom,
  onZoomChange,
  samPoints,
  onAddSamPoint,
  onCalibrateRuler,
  comparePrevious,
  isBusy = false,
  busyLabel,
}: CoralCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const drawRectRef = useRef<DrawRect | null>(null);

  const [imgLoaded, setImgLoaded] = useState(false);
  const [imgError, setImgError] = useState(false);
  const [canvasSize, setCanvasSize] = useState({ width: 800, height: 560 });
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState(false);
  const panStartRef = useRef<{ x: number; y: number; panX: number; panY: number } | null>(null);

  // 2-Point Ruler local state
  const [rulerP1, setRulerP1] = useState<[number, number] | null>(null);
  const [rulerP2, setRulerP2] = useState<[number, number] | null>(null);
  const [hoverNativePt, setHoverNativePt] = useState<[number, number] | null>(null);
  const [knownCmInput, setKnownCmInput] = useState("5.0");
  const [prevCropped, setPrevCropped] = useState(false);

  // Reset pan & ruler draft when measurement changes
  useEffect(() => {
    setPan({ x: 0, y: 0 });
    setRulerP1(null);
    setRulerP2(null);
    setHoverNativePt(null);
  }, [measurement.id]);

  // Reset ruler draft when leaving ruler tool
  useEffect(() => {
    if (tool !== "ruler") {
      setRulerP1(null);
      setRulerP2(null);
      setHoverNativePt(null);
    }
  }, [tool]);

  // Load EXIF-aligned image
  const imageSrc = useMemo(
    () => measurementImageUrl(measurement.id, 1440),
    [measurement.id]
  );

  useEffect(() => {
    setImgLoaded(false);
    setImgError(false);
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      imgRef.current = img;
      setImgLoaded(true);
    };
    img.onerror = () => {
      imgRef.current = null;
      setImgError(true);
    };
    img.src = imageSrc;
    return () => {
      img.onload = null;
      img.onerror = null;
    };
  }, [imageSrc]);

  // Observe container resize
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(240, Math.floor(entry.contentRect.width));
        const h = Math.max(260, Math.floor(entry.contentRect.height));
        setCanvasSize({ width: w, height: h });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const nativeW = measurement.img_width || imgRef.current?.naturalWidth || 1000;
  const nativeH = measurement.img_height || imgRef.current?.naturalHeight || 750;

  // Render canvas whenever state changes
  const renderCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    const img = imgRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const { width, height } = canvasSize;
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
    }

    ctx.save();
    ctx.scale(dpr, dpr);

    // Ultra-dark optical canvas background (#030A13)
    ctx.fillStyle = "#030A13";
    ctx.fillRect(0, 0, width, height);

    if (!img || !imgLoaded) {
      ctx.restore();
      return;
    }

    const padX = 6;
    const padTop = 6;
    const padBottom = 6;
    const availW = Math.max(40, width - padX * 2);
    const availH = Math.max(40, height - padTop - padBottom);
    const fitScale = Math.min(availW / img.naturalWidth, availH / img.naturalHeight);
    const drawW = img.naturalWidth * fitScale * zoom;
    const drawH = img.naturalHeight * fitScale * zoom;
    const drawX = (width - drawW) / 2 + pan.x;
    const drawY = (height - drawH) / 2 + pan.y;

    const scaleX = drawW / nativeW;
    const scaleY = drawH / nativeH;
    drawRectRef.current = { x: drawX, y: drawY, w: drawW, h: drawH, scaleX, scaleY };

    // 1. Coral photo with subtle crisp pure-white 1px inset frame
    ctx.save();
    ctx.beginPath();
    ctx.roundRect(drawX, drawY, drawW, drawH, 10);
    ctx.clip();
    ctx.drawImage(img, drawX, drawY, drawW, drawH);

    // 2. High-contrast double-edge mask + holes:
    //    - Ocean Teal evenodd fill
    //    - Dark contrast halo + bright #61DCE9 2px outer contour
    //    - Contrasting amber #EFB146 1.5px dashed interior-hole contours
    const polygons = measurement.polygons;
    if (polygons && maskOpacity > 0) {
      const outerRings = polygons.outer || [];
      const holeRings = polygons.holes || [];
      const maskPath = new Path2D();
      const outerPath = new Path2D();
      const holesPath = new Path2D();

      const addRing = (path: Path2D, ring: [number, number][]) => {
        if (!ring || ring.length < 3) return;
        path.moveTo(drawX + ring[0][0] * scaleX, drawY + ring[0][1] * scaleY);
        for (let i = 1; i < ring.length; i++) {
          path.lineTo(drawX + ring[i][0] * scaleX, drawY + ring[i][1] * scaleY);
        }
        path.closePath();
      };

      for (const ring of outerRings) {
        addRing(maskPath, ring);
        addRing(outerPath, ring);
      }
      for (const ring of holeRings) {
        addRing(maskPath, ring);
        addRing(holesPath, ring);
      }

      ctx.fillStyle = `rgba(61, 198, 212, ${maskOpacity})`;
      ctx.fill(maskPath, "evenodd");

      // Outer contour: subtle dark contrast halo + crisp #61DCE9 2px stroke
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.strokeStyle = "rgba(3, 10, 19, 0.72)";
      ctx.lineWidth = 3.6;
      ctx.stroke(outerPath);

      ctx.strokeStyle = "#61DCE9";
      ctx.lineWidth = 2;
      ctx.stroke(outerPath);

      // Interior branch holes: contrasting amber #EFB146 1.5px dashed stroke
      if (holeRings.length > 0) {
        ctx.save();
        ctx.strokeStyle = "rgba(3, 10, 19, 0.65)";
        ctx.lineWidth = 2.8;
        ctx.setLineDash([5, 3]);
        ctx.stroke(holesPath);

        ctx.strokeStyle = "#EFB146";
        ctx.lineWidth = 1.5;
        ctx.stroke(holesPath);
        ctx.restore();
      }
    }

    ctx.restore();

    // Pure white 10% inset outline on content photograph (better-ui)
    ctx.strokeStyle = "rgba(255, 255, 255, 0.10)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(drawX + 0.5, drawY + 0.5, drawW - 1, drawH - 1, 10);
    ctx.stroke();

    // 2.5 Calibrated visual scale bar overlay (5 cm default, or 2 cm / 10 cm depending on zoom)
    const pxPerCm = measurement.px_per_cm;
    if (pxPerCm && pxPerCm > 0) {
      let barCm = 5;
      let barPx = barCm * pxPerCm * scaleX;
      if (barPx > drawW * 0.42) {
        barCm = 2;
        barPx = barCm * pxPerCm * scaleX;
      } else if (barPx < 44) {
        barCm = 10;
        barPx = barCm * pxPerCm * scaleX;
      }

      if (barPx >= 24 && barPx <= drawW - 36) {
        const label = `${barCm} cm`;
        ctx.font = "600 11px Inter, -apple-system, sans-serif";
        const labelW = ctx.measureText(label).width;
        const padH = 10;
        const gap = 8;
        const pillW = Math.ceil(padH * 2 + barPx + gap + labelW);
        const pillH = 24;
        const pillX = Math.min(width - pillW - 10, drawX + drawW - pillW - 10);
        const pillY = Math.min(height - pillH - 10, drawY + drawH - pillH - 10);

        ctx.save();
        ctx.fillStyle = "rgba(3, 10, 19, 0.82)";
        ctx.strokeStyle = "rgba(255, 255, 255, 0.16)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(pillX, pillY, pillW, pillH, 7);
        ctx.fill();
        ctx.stroke();

        // Crisp calibrated scale line + vertical end ticks
        const bx1 = pillX + padH;
        const bx2 = bx1 + barPx;
        const by = pillY + pillH / 2;
        ctx.strokeStyle = "#EEF2F7";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(bx1, by);
        ctx.lineTo(bx2, by);
        ctx.moveTo(bx1, by - 4);
        ctx.lineTo(bx1, by + 4);
        ctx.moveTo(bx2, by - 4);
        ctx.lineTo(bx2, by + 4);
        ctx.stroke();

        // Label
        ctx.fillStyle = "#EEF2F7";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(label, bx2 + gap, by + 0.5);
        ctx.restore();
      }
    }

    // 3. Draw SAM 2.1 points (+1 emerald green, −1 coral red) — crisp 14px circles with +/− glyphs + 2px dark ring
    for (const pt of samPoints) {
      const cx = drawX + pt.x * scaleX;
      const cy = drawY + pt.y * scaleY;
      const isPos = pt.label === 1;
      const fill = isPos ? "#4EBE7D" : "#EF6663";
      const glyph = isPos ? "+" : "−";
      const badgeText = isPos ? "+1" : "−1";

      // 2px dark outer contrast ring around 14px circle
      ctx.beginPath();
      ctx.arc(cx, cy, 9, 0, Math.PI * 2);
      ctx.fillStyle = "#040E1A";
      ctx.fill();

      ctx.beginPath();
      ctx.arc(cx, cy, 7, 0, Math.PI * 2);
      ctx.fillStyle = fill;
      ctx.fill();

      ctx.font = "700 12px Inter, -apple-system, sans-serif";
      ctx.fillStyle = "#040E1A";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(glyph, cx, cy + 0.5);

      // Pill badge above point
      ctx.font = "600 11px Inter, -apple-system, sans-serif";
      const pillW = 24;
      const pillH = 18;
      const pillX = cx - pillW / 2;
      const pillY = cy - 30;
      ctx.fillStyle = fill;
      ctx.beginPath();
      ctx.roundRect(pillX, pillY, pillW, pillH, 6);
      ctx.fill();
      ctx.fillStyle = "#040E1A";
      ctx.fillText(badgeText, cx, pillY + pillH / 2 + 0.5);
    }

    // 4. Draw 2-Point Ruler line + endpoints
    if (rulerP1) {
      const x1 = drawX + rulerP1[0] * scaleX;
      const y1 = drawY + rulerP1[1] * scaleY;
      const endPt = rulerP2 || hoverNativePt;

      if (endPt) {
        const x2 = drawX + endPt[0] * scaleX;
        const y2 = drawY + endPt[1] * scaleY;

        ctx.save();
        ctx.strokeStyle = "#040E1A";
        ctx.lineWidth = 4.5;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();

        ctx.strokeStyle = "#3DC6D4";
        ctx.lineWidth = 2.2;
        if (!rulerP2) ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
        ctx.restore();

        // Pixel length readout midpoint badge
        const nativeDistPx = Math.hypot(endPt[0] - rulerP1[0], endPt[1] - rulerP1[1]);
        const midX = (x1 + x2) / 2;
        const midY = (y1 + y2) / 2 - 16;
        const txt = `${Math.round(nativeDistPx)} px`;
        ctx.font = "600 11px Inter, -apple-system, sans-serif";
        const tw = ctx.measureText(txt).width + 14;
        ctx.fillStyle = "rgba(15, 30, 46, 0.92)";
        ctx.strokeStyle = "#3DC6D4";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(midX - tw / 2, midY - 10, tw, 20, 6);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = "#EEF2F7";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(txt, midX, midY + 0.5);

        // Endpoint 2
        ctx.beginPath();
        ctx.arc(x2, y2, 6, 0, Math.PI * 2);
        ctx.fillStyle = "#040E1A";
        ctx.fill();
        ctx.beginPath();
        ctx.arc(x2, y2, 4, 0, Math.PI * 2);
        ctx.fillStyle = "#61DCE9";
        ctx.fill();
      }

      // Endpoint 1
      ctx.beginPath();
      ctx.arc(x1, y1, 6, 0, Math.PI * 2);
      ctx.fillStyle = "#040E1A";
      ctx.fill();
      ctx.beginPath();
      ctx.arc(x1, y1, 4, 0, Math.PI * 2);
      ctx.fillStyle = "#3DC6D4";
      ctx.fill();
    }

    ctx.restore();
  }, [
    canvasSize,
    imgLoaded,
    zoom,
    pan,
    nativeW,
    nativeH,
    measurement.polygons,
    measurement.px_per_cm,
    maskOpacity,
    samPoints,
    rulerP1,
    rulerP2,
    hoverNativePt,
    comparePrevious,
  ]);

  useEffect(() => {
    renderCanvas();
  }, [renderCanvas]);

  const clientToNative = (clientX: number, clientY: number): [number, number] | null => {
    const canvas = canvasRef.current;
    const rect = drawRectRef.current;
    if (!canvas || !rect) return null;
    const bounds = canvas.getBoundingClientRect();
    const cx = clientX - bounds.left;
    const cy = clientY - bounds.top;

    if (cx < rect.x || cx > rect.x + rect.w || cy < rect.y || cy > rect.y + rect.h) {
      return null;
    }
    const nx = Math.max(0, Math.min(nativeW, (cx - rect.x) / rect.scaleX));
    const ny = Math.max(0, Math.min(nativeH, (cy - rect.y) / rect.scaleY));
    return [Math.round(nx * 10) / 10, Math.round(ny * 10) / 10];
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    // Middle-button or Alt+drag pans when zoomed
    if (e.button === 1 || (e.button === 0 && e.altKey)) {
      e.preventDefault();
      setIsPanning(true);
      panStartRef.current = { x: e.clientX, y: e.clientY, panX: pan.x, panY: pan.y };
      return;
    }

    if (isBusy) return;
    const pt = clientToNative(e.clientX, e.clientY);
    if (!pt) return;

    if (tool === "sam") {
      if (e.button === 0) {
        onAddSamPoint({ x: pt[0], y: pt[1], label: 1 });
      }
    } else if (tool === "ruler") {
      if (e.button !== 0) return;
      if (!rulerP1 || (rulerP1 && rulerP2)) {
        setRulerP1(pt);
        setRulerP2(null);
      } else {
        setRulerP2(pt);
      }
    }
  };

  const handleContextMenu = (e: React.MouseEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    if (isBusy || tool !== "sam") return;
    const pt = clientToNative(e.clientX, e.clientY);
    if (!pt) return;
    onAddSamPoint({ x: pt[0], y: pt[1], label: 0 });
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (isPanning && panStartRef.current) {
      const dx = e.clientX - panStartRef.current.x;
      const dy = e.clientY - panStartRef.current.y;
      setPan({ x: panStartRef.current.panX + dx, y: panStartRef.current.panY + dy });
      return;
    }
    if (tool === "ruler" && rulerP1 && !rulerP2) {
      setHoverNativePt(clientToNative(e.clientX, e.clientY));
    }
  };

  const handleMouseUp = () => {
    if (isPanning) {
      setIsPanning(false);
      panStartRef.current = null;
    }
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    if (!e.ctrlKey && !e.metaKey) return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.15 : 0.87;
    onZoomChange(Math.max(0.5, Math.min(4, Number((zoom * factor).toFixed(2)))));
  };

  const handleApplyRuler = () => {
    if (!rulerP1 || !rulerP2) return;
    const known = Number.parseFloat(knownCmInput);
    if (!Number.isFinite(known) || known <= 0) return;
    onCalibrateRuler(rulerP1, rulerP2, known);
    setRulerP1(null);
    setRulerP2(null);
  };

  const prev = measurement.previous_measurement;
  const needsRulerVerify =
    !measurement.is_ruler_manual &&
    measurement.ruler_confidence != null &&
    measurement.ruler_confidence < 0.8;
  const rulerPixelDist =
    rulerP1 && rulerP2 ? Math.hypot(rulerP2[0] - rulerP1[0], rulerP2[1] - rulerP1[1]) : 0;

  // Polygon vertex & hole QA metrics for the Compare Previous Ruler & Mask QA card
  const maskQaStats = useMemo(() => {
    const outer = measurement.polygons?.outer ?? [];
    const holes = measurement.polygons?.holes ?? [];
    let outerPts = 0;
    for (const ring of outer) outerPts += ring.length;
    return {
      outerPts,
      holeCount: holes.length,
    };
  }, [measurement.polygons]);

  // Non-redundant longitudinal interval & growth velocity (cm²/mo) for Compare Previous pane
  const longitudinalMeta = useMemo(() => {
    if (!prev || !prev.dive_date || !measurement.dive_date) return null;
    const tPrev = Date.parse(prev.dive_date);
    const tCurr = Date.parse(measurement.dive_date);
    if (Number.isNaN(tPrev) || Number.isNaN(tCurr) || tCurr <= tPrev) return null;
    const days = Math.round((tCurr - tPrev) / (1000 * 60 * 60 * 24));
    const months = Math.max(0.25, days / 30.4375);
    const deltaCm2 =
      measurement.area_cm2 != null && prev.area_cm2 != null
        ? measurement.area_cm2 - prev.area_cm2
        : null;
    const velocity = deltaCm2 != null ? deltaCm2 / months : null;
    return { days, months, deltaCm2, velocity };
  }, [prev, measurement.dive_date, measurement.area_cm2]);

  // Full multi-dive sparkline points (up to 5 dives: May → Jul → Sep → Nov → Mar)
  const sparklinePoints = useMemo(() => {
    const validHistory = (coralHistory ?? []).filter(
      (p): p is { id: number; dive_date: string; area_cm2: number } =>
        p.area_cm2 != null && Number.isFinite(p.area_cm2)
    );
    if (validHistory.length >= 2) {
      return validHistory.slice(-5);
    }
    if (prev && prev.area_cm2 != null && measurement.area_cm2 != null) {
      return [
        { id: prev.id, dive_date: prev.dive_date, area_cm2: prev.area_cm2 },
        { id: measurement.id, dive_date: measurement.dive_date, area_cm2: measurement.area_cm2 },
      ];
    }
    return [];
  }, [coralHistory, prev, measurement.id, measurement.dive_date, measurement.area_cm2]);

  return (
    <div
      className={
        comparePrevious
          ? "flex-1 min-h-0 grid grid-cols-[minmax(0,1fr)_216px] gap-2.5 items-stretch overflow-hidden"
          : "flex-1 min-h-0 flex flex-col overflow-hidden"
      }
    >
      {/* Left: Full-Height Active SAM 2.1 Optical Canvas Card (#030A13) */}
      <div className="bg-[#030A13] border border-white/10 rounded-2xl flex flex-col min-h-0 overflow-hidden">
        <div
          ref={containerRef}
          className="relative flex-1 min-h-0 w-full overflow-hidden select-none"
        >
          <canvas
            ref={canvasRef}
            onMouseDown={handleMouseDown}
            onContextMenu={handleContextMenu}
            onMouseMove={handleMouseMove}
            onMouseUp={handleMouseUp}
            onMouseLeave={handleMouseUp}
            onWheel={handleWheel}
            style={{ width: "100%", height: "100%", display: "block" }}
            className={
              isPanning
                ? "cursor-grabbing"
                : tool === "ruler"
                  ? "cursor-crosshair"
                  : "cursor-crosshair"
            }
          />

          {/* Loading / Error State */}
          {!imgLoaded && !imgError && (
            <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center gap-2 text-xs text-[var(--color-text-secondary)]">
              <Loader2 className="h-5 w-5 animate-spin text-[var(--color-accent-text)]" strokeWidth={1.75} />
              <span>Loading EXIF-aligned image…</span>
            </div>
          )}
          {imgError && (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-1.5 text-center p-6">
              <p className="text-sm font-medium text-[var(--color-text-primary)]">
                Unable to load coral photograph
              </p>
              <p className="text-xs text-[var(--color-text-muted)]">
                Check that the backend API is running and the source photo path is accessible.
              </p>
            </div>
          )}

          {/* Busy Overlay (SAM 2.1 / Ruler Recalc) */}
          {isBusy && (
            <div className="absolute top-3 left-3 z-20 inline-flex items-center gap-2 rounded-full bg-[var(--color-bg-surface)]/95 px-3 py-1.5 text-xs font-medium text-[var(--color-accent-text)] border border-[var(--color-accent-solid)]/40 shadow-lg">
              <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={2} />
              <span>{busyLabel || "Updating mask…"}</span>
            </div>
          )}

          {/* Floating 2-Pt Ruler Known-CM Calibration Popover */}
          {tool === "ruler" && rulerP1 && rulerP2 && (
            <div className="surface-popover animate-enter-soft absolute bottom-4 right-4 z-30 w-72 rounded-2xl p-4">
              <div className="flex items-center justify-between gap-2 pb-2 border-b border-[var(--color-border-subtle)]">
                <div className="flex items-center gap-1.5">
                  <Ruler className="h-4 w-4 text-[var(--color-accent-text)]" strokeWidth={1.75} />
                  <h4 className="text-sm font-semibold text-[var(--color-text-primary)]">
                    Calibrate Scale Bar
                  </h4>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    setRulerP1(null);
                    setRulerP2(null);
                  }}
                  aria-label="Cancel ruler calibration"
                  className="rounded-md p-1 text-[var(--color-text-muted)] hover:text-[var(--color-text-primary)] cursor-pointer"
                >
                  <X className="h-3.5 w-3.5" strokeWidth={1.75} />
                </button>
              </div>

              <p className="mt-2.5 text-xs text-[var(--color-text-secondary)] tabular-nums">
                Measured span: <strong className="text-[var(--color-text-primary)]">{rulerPixelDist.toFixed(1)} px</strong>
              </p>

              <label className="mt-3 block text-xs text-[var(--color-text-secondary)]">
                <span>Known length (cm)</span>
                <input
                  type="number"
                  step="0.5"
                  min="0.5"
                  value={knownCmInput}
                  onChange={(e) => setKnownCmInput(e.target.value)}
                  className="field-input mt-1 w-full rounded-lg px-3 py-2 text-base sm:text-sm tabular-nums"
                />
              </label>

              <div className="mt-2 flex items-center gap-1.5">
                {["5.0", "10.0", "15.0"].map((preset) => (
                  <button
                    key={preset}
                    type="button"
                    onClick={() => setKnownCmInput(preset)}
                    className={[
                      "tap-clean rounded-md px-2 py-1 text-xs tabular-nums border cursor-pointer transition-colors duration-150",
                      knownCmInput === preset
                        ? "bg-[var(--color-accent-subtle)] border-[var(--color-accent-solid)] text-[var(--color-accent-text)] font-semibold"
                        : "bg-[var(--color-bg-elevated)] border-[var(--color-border-subtle)] text-[var(--color-text-secondary)] hover:text-[var(--color-text-primary)]",
                    ].join(" ")}
                  >
                    {preset} cm
                  </button>
                ))}
              </div>

              <div className="mt-3.5 flex items-center justify-end gap-2">
                <Button
                  size="sm"
                  variant="ghost"
                  onClick={() => {
                    setRulerP1(null);
                    setRulerP2(null);
                  }}
                >
                  Cancel
                </Button>
                <Button
                  size="sm"
                  variant="secondary"
                  onClick={handleApplyRuler}
                  leadingIcon={<Check className="h-3.5 w-3.5" strokeWidth={2} />}
                >
                  Apply Scale
                </Button>
              </div>
            </div>
          )}
        </div>

        {/* Current Mask QA Telemetry Strip — anchored directly beneath the active coral canvas */}
        <div className="shrink-0 h-7 border-t border-white/10 bg-[#07111F]/90 px-3 flex items-center justify-between gap-3 text-[11px] tabular-nums text-slate-300 overflow-hidden">
          <div className="flex items-center gap-3 min-w-0 truncate">
            <span className="whitespace-nowrap">
              <span className="text-slate-400">Scale Bar:</span>{" "}
              {needsRulerVerify && measurement.ruler_confidence != null ? (
                <strong className="font-medium text-amber-300">
                  ⚠ 5 cm ({Math.round(measurement.ruler_confidence * 100)}% conf. · verify)
                </strong>
              ) : (
                <strong className="font-medium text-slate-200">
                  {measurement.px_per_cm ? "5 cm calibrated" : "Uncalibrated"}
                </strong>
              )}
            </span>
            <span aria-hidden="true" className="text-white/20">·</span>
            <span className="whitespace-nowrap">
              <span className="text-slate-400">Contour:</span>{" "}
              <strong className="font-medium text-slate-200">
                Smooth {maskQaStats.outerPts} pts
              </strong>
            </span>
            <span aria-hidden="true" className="text-white/20">·</span>
            <span className="whitespace-nowrap">
              <span className="text-slate-400">Branch Holes:</span>{" "}
              <strong className="font-medium text-slate-200">
                {maskQaStats.holeCount > 0
                  ? `${maskQaStats.holeCount} excluded`
                  : "Preserved (evenodd)"}
              </strong>
            </span>
          </div>
          <span className="hidden xl:inline text-[10px] uppercase tracking-wider font-semibold text-slate-400 shrink-0">
            Mask QA
          </span>
        </div>

        {/* Compact h-9 Interaction & Explicit Mouse Pointer + Non-Color-Only Shape+Text Legend Bar */}
        <div className="shrink-0 h-9 border-t border-white/10 bg-[#050C16]/95 px-3 flex items-center justify-between gap-2 text-xs text-[#EEF2F7] overflow-hidden">
          {tool === "sam" ? (
            <span className="truncate">
              <strong className="text-emerald-300">Click: +1</strong> Add coral ·{" "}
              <strong className="text-rose-300">Right-click: −1</strong> Exclude hole
            </span>
          ) : (
            <span className="truncate">
              <strong className="text-[var(--color-accent-text)]">2-Pt Ruler:</strong>{" "}
              {!rulerP1
                ? "Click start point on scale bar"
                : !rulerP2
                  ? "Click end point on scale bar"
                  : "Enter known length (cm) and apply"}
            </span>
          )}
          <span className="inline-flex items-center gap-2.5 text-xs text-[var(--color-text-secondary)] shrink-0">
            <span className="inline-flex items-center gap-1">
              <span aria-hidden="true" className="font-bold text-[#61DCE9]">━</span>
              <span>Outer contour</span>
            </span>
            <span className="inline-flex items-center gap-1">
              <span aria-hidden="true" className="font-bold text-[#EFB146]">┅</span>
              <span>Branch holes</span>
            </span>
          </span>
        </div>
      </div>

      {/* Right: Compare Previous Card — flex-col gap-3 so Audit stacks cleanly with ZERO dead middle gap */}
      {comparePrevious && (
        <aside className="surface-card animate-enter-soft overscroll-contain rounded-2xl p-3 flex flex-col gap-3 min-h-0 overflow-y-auto">
          {prev ? (
            <>
              <div className="space-y-2.5">
                {/* Non-overlapping Historical Ref Header Strip ABOVE Thumbnail */}
                <div className="overflow-hidden rounded-xl border border-white/10 bg-[#030A13]">
                  <div className="h-7 bg-[#061120] border-b border-white/10 px-2.5 flex items-center justify-between gap-1.5">
                    <span className="text-[11px] font-medium text-slate-300 whitespace-nowrap">
                      Historical Ref
                    </span>
                    <button
                      type="button"
                      onClick={() => setPrevCropped((v) => !v)}
                      className="tap-clean inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] font-semibold bg-white/[0.06] border border-white/15 text-[var(--color-text-primary)] hover:bg-white/[0.12] cursor-pointer transition-colors duration-150"
                    >
                      {prevCropped ? (
                        <>
                          <Crop className="h-3 w-3 text-[var(--color-accent-text)]" strokeWidth={1.75} />
                          <span>Cropped</span>
                        </>
                      ) : (
                        <>
                          <Maximize2 className="h-3 w-3 text-[var(--color-accent-text)]" strokeWidth={1.75} />
                          <span>Full</span>
                        </>
                      )}
                    </button>
                  </div>
                  <div className="h-[172px] w-full bg-[#030A13]">
                    <img
                      src={
                        prevCropped
                          ? transparentCropUrl(prev.crop_url, prev.id) || measurementCropUrl(prev.id)
                          : apiUrl(prev.image_url || measurementImageUrl(prev.id, 800))
                      }
                      alt={`Previous dive photo from ${prev.dive_date}`}
                      className="h-full w-full object-contain"
                    />
                  </div>
                </div>

                <div>
                  <h3 className="text-sm font-semibold text-[var(--color-text-primary)] whitespace-nowrap">
                    Previous Dive · {formatDateShort(prev.dive_date)}
                  </h3>
                  {prev.growth_pct != null && (
                    <div className="mt-1">
                      <span
                        className={[
                          "inline-flex items-center rounded-full px-2 py-0.5 text-xs font-semibold tabular-nums whitespace-nowrap border",
                          prev.growth_pct >= 0
                            ? "bg-emerald-500/12 border-emerald-400/30 text-emerald-300"
                            : "bg-amber-500/12 border-amber-400/30 text-amber-300",
                        ].join(" ")}
                      >
                        {formatGrowthPct(prev.growth_pct)} vs {formatDateShort(prev.dive_date)}
                      </span>
                    </div>
                  )}
                </div>

                {/* Single De-duplicated Longitudinal Metrics Card */}
                <div className="rounded-xl bg-[var(--color-bg-elevated)]/70 p-2.5 border border-[var(--color-border-subtle)] space-y-1.5 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[var(--color-text-muted)] whitespace-nowrap">Prior Area</span>
                    <span className="font-semibold tabular-nums text-[var(--color-text-primary)] whitespace-nowrap">
                      {formatAreaCm2(prev.area_cm2, 2)}
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[var(--color-text-muted)] whitespace-nowrap">Delta</span>
                    <span
                      className={
                        longitudinalMeta?.deltaCm2 != null && longitudinalMeta.deltaCm2 < 0
                          ? "font-semibold tabular-nums text-amber-300 whitespace-nowrap"
                          : "font-semibold tabular-nums text-emerald-300 whitespace-nowrap"
                      }
                    >
                      {longitudinalMeta?.deltaCm2 != null
                        ? `${longitudinalMeta.deltaCm2 >= 0 ? "+" : ""}${longitudinalMeta.deltaCm2.toFixed(2)} cm²`
                        : "—"}
                      {prev.growth_pct != null ? ` (${formatGrowthPct(prev.growth_pct)})` : ""}
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[var(--color-text-muted)] whitespace-nowrap">Interval</span>
                    <span className="font-medium tabular-nums text-[var(--color-text-secondary)] whitespace-nowrap">
                      {longitudinalMeta
                        ? `${longitudinalMeta.days}d · ${longitudinalMeta.months.toFixed(1)} mo`
                        : "—"}
                    </span>
                  </div>
                  <div
                    className="flex items-center justify-between gap-2 pt-1 border-t border-[var(--color-border-subtle)]"
                    title={`Last interval slope (${formatDateShort(prev.dive_date)} → ${formatDateShort(measurement.dive_date)})`}
                  >
                    <span className="text-[var(--color-text-muted)] whitespace-nowrap">Last Velocity</span>
                    <span
                      className={
                        longitudinalMeta?.velocity != null && longitudinalMeta.velocity < 0
                          ? "font-semibold tabular-nums text-amber-300 whitespace-nowrap"
                          : "font-semibold tabular-nums text-emerald-300 whitespace-nowrap"
                      }
                    >
                      {longitudinalMeta?.velocity != null
                        ? `${longitudinalMeta.velocity >= 0 ? "+" : ""}${longitudinalMeta.velocity.toFixed(1)} cm²/mo`
                        : "—"}
                    </span>
                  </div>
                </div>

                {prev.conditions.length > 0 && (
                  <div>
                    <p className="text-xs font-medium text-[var(--color-text-muted)] mb-1">
                      Prior Dive Health Tags
                    </p>
                    <div className="flex flex-wrap gap-1.5">
                      {prev.conditions.map((c) => {
                        const meta = getConditionMeta(c);
                        return (
                          <Badge key={c} tone={meta.tone}>
                            {meta.label}
                          </Badge>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>

              {/* Multi-Dive Growth Sparkline Card — flex-1 fills Compare column gracefully with min/max guide ticks */}
              <div className="flex-1 min-h-[148px] flex flex-col justify-between rounded-xl bg-[var(--color-bg-page)]/80 border border-white/10 p-2.5 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-[var(--color-text-primary)] whitespace-nowrap">
                    Trend · {sparklinePoints.length}{" "}
                    {sparklinePoints.length === 1 ? "dive" : "dives"}
                  </span>
                  {sparklinePoints.length >= 2 && (
                    <span className="text-[11px] tabular-nums text-[var(--color-text-muted)] whitespace-nowrap">
                      cm²
                    </span>
                  )}
                </div>

                {sparklinePoints.length >= 2 && (() => {
                  const values = sparklinePoints.map((p) => p.area_cm2);
                  const maxV = Math.max(...values, 1);
                  const minV = 0;
                  const midV = maxV / 2;
                  const span = Math.max(1, maxV - minV);
                  const leftX = 8;
                  const rightX = 154;
                  const topY = 14;
                  const midY = 60;
                  const bottomY = 106;
                  const coords = sparklinePoints.map((p, idx) => {
                    const t =
                      sparklinePoints.length > 1
                        ? idx / (sparklinePoints.length - 1)
                        : 1;
                    const x = leftX + t * (rightX - leftX);
                    const y = bottomY - ((p.area_cm2 - minV) / span) * (bottomY - topY);
                    return { ...p, x, y };
                  });
                  const firstVal = values[0];
                  const lastVal = values[values.length - 1];
                  const strokeCol = lastVal >= firstVal ? "#4EBE7D" : "#EFB146";
                  const lineD = coords
                    .map((c, idx) => `${idx === 0 ? "M" : "L"} ${c.x.toFixed(1)} ${c.y.toFixed(1)}`)
                    .join(" ");
                  const areaD = `${lineD} L ${coords[coords.length - 1].x.toFixed(1)} ${bottomY} L ${coords[0].x.toFixed(1)} ${bottomY} Z`;
                  const guides = [
                    { y: topY, label: `${Math.round(maxV)}` },
                    { y: midY, label: `${Math.round(midV)}` },
                    { y: bottomY, label: "0" },
                  ];
                  return (
                    <div className="flex-1 min-h-[120px] flex flex-col justify-between pt-2">
                      <svg
                        viewBox="0 0 180 120"
                        preserveAspectRatio="xMidYMid meet"
                        className="w-full flex-1 min-h-[115px] overflow-visible"
                        aria-label={`${sparklinePoints.length}-dive planar area trajectory from ${firstVal.toFixed(2)} to ${lastVal.toFixed(2)} square centimeters`}
                      >
                        <defs>
                          <linearGradient id={`sparkFill-${measurement.id}`} x1="0" y1="0" x2="0" y2="1">
                            <stop offset="0%" stopColor={strokeCol} stopOpacity="0.24" />
                            <stop offset="100%" stopColor={strokeCol} stopOpacity="0.01" />
                          </linearGradient>
                        </defs>
                        {/* 3 clean dashed horizontal reference lines (max, mid, 0 cm²) + right-aligned tick labels */}
                        {guides.map((g) => (
                          <g key={g.y}>
                            <line
                              x1={leftX}
                              y1={g.y}
                              x2={rightX}
                              y2={g.y}
                              stroke="rgba(255,255,255,0.11)"
                              strokeWidth="1"
                              strokeDasharray="2 3"
                            />
                            <text
                              x="178"
                              y={g.y + 3}
                              textAnchor="end"
                              fill="#CBD5E1"
                              fontSize="9.5"
                              fontWeight="500"
                              style={{ fontVariantNumeric: "tabular-nums" }}
                            >
                              {g.label}
                            </text>
                          </g>
                        ))}

                        <path d={areaD} fill={`url(#sparkFill-${measurement.id})`} />
                        <path
                          d={lineD}
                          fill="none"
                          stroke={strokeCol}
                          strokeWidth="2.25"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                        />
                        {coords.map((c, idx) => {
                          const isCurrent =
                            c.id === measurement.id || idx === coords.length - 1;
                          return (
                            <g key={c.id}>
                              {isCurrent && (
                                <circle
                                  cx={c.x}
                                  cy={c.y}
                                  r="7"
                                  fill={strokeCol}
                                  fillOpacity="0.22"
                                />
                              )}
                              <circle
                                cx={c.x}
                                cy={c.y}
                                r={isCurrent ? 4.2 : 3.2}
                                fill={isCurrent ? strokeCol : "#9AA9BA"}
                                stroke="#030A13"
                                strokeWidth="1.5"
                              >
                                <title>{`${formatDateShort(c.dive_date)}: ${c.area_cm2.toFixed(2)} cm²`}</title>
                              </circle>
                            </g>
                          );
                        })}
                      </svg>
                      <div className="pt-1.5 border-t border-white/10 flex items-center justify-between text-[10px] tabular-nums text-[var(--color-text-muted)]">
                        <span>{formatMonthYr(sparklinePoints[0].dive_date)} · {firstVal.toFixed(1)}</span>
                        <span className="text-[var(--color-text-secondary)] font-medium">
                          {formatMonthYr(sparklinePoints[sparklinePoints.length - 1].dive_date)} · {lastVal.toFixed(1)}
                        </span>
                      </div>
                    </div>
                  );
                })()}
              </div>
            </>
          ) : (
            <div className="flex flex-1 flex-col items-center justify-center rounded-xl border border-dashed border-[var(--color-border-strong)] p-5 text-center">
              <p className="text-xs font-semibold text-[var(--color-text-primary)]">
                Baseline Measurement · {measurement.slot_code}
              </p>
              <p className="mt-1 text-xs text-[var(--color-text-muted)]">
                No prior dive recorded yet. Future dive sessions will appear here side-by-side.
              </p>
            </div>
          )}
        </aside>
      )}
    </div>
  );
}
