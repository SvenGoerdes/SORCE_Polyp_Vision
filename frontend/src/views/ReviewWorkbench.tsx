import { useCallback, useEffect, useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Loader2, ScanSearch } from "lucide-react";
import type {
  HealthCondition,
  MeasurementSummary,
  ReviewStatus,
  SamPoint,
} from "../lib/types";
import {
  ApiError,
  calibrateMeasurementRuler,
  getMeasurementDetail,
  getSessionMatches,
  listMeasurements,
  listNurserySlots,
  patchMeasurementReview,
  refineMeasurementMask,
  rescanMeasurementWithGemini,
  runOfflineTriage,
} from "../lib/api";
import { CanvasToolbar, type CanvasTool } from "../components/canvas/CanvasToolbar";
import { CoralCanvas } from "../components/canvas/CoralCanvas";
import { QueueSidebar, type QueueFilter } from "../components/review/QueueSidebar";
import { InspectorPanel } from "../components/review/InspectorPanel";
import { Button } from "../components/ui/Button";
import { Card } from "../components/ui/Card";
import type { ToastTone } from "../components/ui/Toast";

export interface ReviewWorkbenchProps {
  nurseryId: number | null;
  sessionId: number | null;
  selectedMeasurementId: number | null;
  onSelectMeasurement: (id: number | null) => void;
  onGoToImport: () => void;
  onContinueToAnalytics?: () => void;
  onToast: (tone: ToastTone, title: string, description?: string) => void;
}

export function ReviewWorkbench({
  nurseryId,
  sessionId,
  selectedMeasurementId,
  onSelectMeasurement,
  onGoToImport,
  onContinueToAnalytics,
  onToast,
}: ReviewWorkbenchProps) {
  const queryClient = useQueryClient();

  const [queueFilter, setQueueFilter] = useState<QueueFilter>("all");
  const [tool, setTool] = useState<CanvasTool>("sam");
  const [maskOpacity, setMaskOpacity] = useState(0.4);
  const [zoom, setZoom] = useState(1);
  const [comparePrevious, setComparePrevious] = useState(true);
  const [samPoints, setSamPoints] = useState<SamPoint[]>([]);

  const [conditions, setConditions] = useState<HealthCondition[]>([]);
  const [notes, setNotes] = useState("");
  const [triageError, setTriageError] = useState<string | null>(null);

  const listQuery = useQuery({
    queryKey: ["measurements", nurseryId, sessionId],
    queryFn: () =>
      listMeasurements({
        nursery_id: nurseryId ?? undefined,
        session_id: sessionId ?? undefined,
      }),
  });

  const measurements: MeasurementSummary[] = listQuery.data ?? [];

  const allReviewed = useMemo(
    () =>
      measurements.length > 0 &&
      measurements.every(
        (m) => m.review_status === "accepted" || m.review_status === "excluded"
      ),
    [measurements]
  );

  const filteredQueue = useMemo(() => {
    if (queueFilter === "all") return measurements;
    return measurements.filter((m) => m.review_status === queueFilter);
  }, [measurements, queueFilter]);

  // Auto-select first measurement when none selected
  useEffect(() => {
    if (measurements.length === 0) return;
    const exists = measurements.some((m) => m.id === selectedMeasurementId);
    if (!exists) {
      const firstPending = measurements.find((m) => m.review_status === "pending");
      onSelectMeasurement((firstPending || measurements[0]).id);
    }
  }, [measurements, selectedMeasurementId, onSelectMeasurement]);

  const detailQuery = useQuery({
    queryKey: ["measurement-detail", selectedMeasurementId],
    queryFn: () => getMeasurementDetail(selectedMeasurementId!),
    enabled: selectedMeasurementId != null,
  });

  const slotsQuery = useQuery({
    queryKey: ["nursery-slots", nurseryId],
    queryFn: () => listNurserySlots(nurseryId!),
    enabled: nurseryId != null,
  });

  const detail = detailQuery.data ?? null;

  const slotHistoryQuery = useQuery({
    queryKey: ["slot-history", detail?.slot_id],
    queryFn: () =>
      listMeasurements({
        slot_id: detail!.slot_id!,
        include_duplicates: false,
      }),
    enabled: detail?.slot_id != null,
  });

  const sessionMatchesQuery = useQuery({
    queryKey: ["session-matches", detail?.session_id],
    queryFn: () => getSessionMatches(detail!.session_id),
    enabled: detail?.session_id != null,
    retry: false,
  });

  const activeReidConfidence = useMemo(() => {
    if (!detail) return null;
    const match = sessionMatchesQuery.data?.proposals.find(
      (p) => p.measurement_id === detail.id
    );
    return match ? match.confidence : null;
  }, [detail, sessionMatchesQuery.data]);

  const coralHistory = useMemo(() => {
    const items = slotHistoryQuery.data ?? [];
    return items
      .filter((m) => m.area_cm2 != null && m.review_status !== "excluded")
      .map((m) => ({
        id: m.id,
        dive_date: m.dive_date,
        area_cm2: m.area_cm2,
      }))
      .sort((a, b) => a.dive_date.localeCompare(b.dive_date));
  }, [slotHistoryQuery.data]);

  // Sync local editable fields whenever selected measurement changes
  useEffect(() => {
    if (!detail) return;
    setConditions(detail.conditions ?? []);
    setNotes(detail.notes ?? "");
    setSamPoints([]);
    setZoom(1);
    setTriageError(null);
  }, [detail?.id]);

  // Mutations
  const refineMaskMutation = useMutation({
    mutationFn: (payload: { points: SamPoint[]; reset_to_auto?: boolean }) =>
      refineMeasurementMask(selectedMeasurementId!, payload),
    onSuccess: (updated) => {
      queryClient.setQueryData(["measurement-detail", updated.id], updated);
      queryClient.invalidateQueries({ queryKey: ["measurements"] });
    },
    onError: (err) => {
      onToast(
        "danger",
        "SAM 2.1 refinement failed",
        err instanceof Error ? err.message : String(err)
      );
    },
  });

  const calibrateRulerMutation = useMutation({
    mutationFn: (payload: {
      p1: [number, number];
      p2: [number, number];
      known_cm: number;
    }) =>
      calibrateMeasurementRuler(selectedMeasurementId!, {
        mode: "manual_two_point",
        ...payload,
      }),
    onSuccess: (updated) => {
      queryClient.setQueryData(["measurement-detail", updated.id], updated);
      queryClient.invalidateQueries({ queryKey: ["measurements"] });
      onToast(
        "success",
        "Scale recalibrated",
        `${updated.px_per_cm?.toFixed(1) ?? "—"} px/cm · Area updated to ${updated.area_cm2?.toFixed(2) ?? "—"} cm².`
      );
    },
    onError: (err) => {
      onToast(
        "danger",
        "Ruler calibration failed",
        err instanceof Error ? err.message : String(err)
      );
    },
  });

  const advanceToNext = useCallback(
    (currentId: number) => {
      const pool = filteredQueue.length > 0 ? filteredQueue : measurements;
      const idx = pool.findIndex((m) => m.id === currentId);
      if (idx >= 0 && idx + 1 < pool.length) {
        onSelectMeasurement(pool[idx + 1].id);
      } else {
        const nextPending = measurements.find(
          (m) => m.id !== currentId && m.review_status === "pending"
        );
        if (nextPending) onSelectMeasurement(nextPending.id);
      }
    },
    [filteredQueue, measurements, onSelectMeasurement]
  );

  const saveReviewMutation = useMutation({
    mutationFn: (payload: {
      review_status?: ReviewStatus;
      conditions?: HealthCondition[];
      notes?: string;
      slot_id?: number;
      advance?: boolean;
    }) => {
      const { advance: _adv, ...body } = payload;
      return patchMeasurementReview(selectedMeasurementId!, body).then((updated) => ({
        updated,
        advance: Boolean(_adv),
      }));
    },
    onSuccess: ({ updated, advance }) => {
      queryClient.setQueryData(["measurement-detail", updated.id], updated);
      queryClient.setQueryData<MeasurementSummary[]>(
        ["measurements", nurseryId, sessionId],
        (prev) =>
          prev
            ? prev.map((m) =>
                m.id === updated.id
                  ? { ...m, review_status: updated.review_status, conditions: updated.conditions }
                  : m
              )
            : prev
      );
      queryClient.invalidateQueries({ queryKey: ["measurements"] });
      queryClient.invalidateQueries({ queryKey: ["analytics"] });
      if (advance) {
        advanceToNext(updated.id);
      }
    },
    onError: (err) => {
      onToast(
        "danger",
        "Could not save review",
        err instanceof Error ? err.message : String(err)
      );
    },
  });

  const triageMutation = useMutation({
    mutationFn: () => runOfflineTriage(selectedMeasurementId!, notes),
    onSuccess: (res) => {
      setTriageError(null);
      queryClient.setQueryData(
        ["measurement-detail", selectedMeasurementId],
        (prev: typeof detail) => (prev ? { ...prev, triage_result: res } : prev)
      );
      onToast("info", `Offline Triage: ${res.decision.replace(/_/g, " ")}`, res.reason);
    },
    onError: (err) => {
      setTriageError(err instanceof Error ? err.message : String(err));
    },
  });

  const geminiRescanMutation = useMutation({
    mutationFn: (measurementId: number) => rescanMeasurementWithGemini(measurementId),
    onSuccess: (updated) => {
      setSamPoints([]);
      setConditions(updated.conditions ?? []);
      queryClient.setQueryData(["measurement-detail", updated.id], updated);
      queryClient.invalidateQueries({ queryKey: ["measurements"] });
      queryClient.invalidateQueries({ queryKey: ["slot-history"] });
      queryClient.invalidateQueries({ queryKey: ["analytics-overview"] });
      queryClient.invalidateQueries({ queryKey: ["analytics"] });
      queryClient.invalidateQueries({ queryKey: ["export-preview"] });
      const kb = updated.gemini_result?.payload_kb;
      const areaTxt =
        updated.area_cm2 != null ? `${updated.area_cm2.toFixed(2)} cm²` : "updated";
      onToast(
        "success",
        kb != null
          ? `Gemini rescan complete (${kb.toFixed(1)} KB)`
          : "Gemini rescan complete",
        `Updated mask, ruler & health · Area ${areaTxt}.`
      );
    },
    onError: (err) => {
      if (err instanceof ApiError && err.status === 503) {
        onToast(
          "warning",
          "Gemini rescan unavailable offline",
          err.detail ||
            "Gemini 4 Carbon requires internet and GEMINI_API_KEY. All offline tools remain fully operational."
        );
      } else {
        onToast(
          "danger",
          "Gemini rescan failed",
          err instanceof Error ? err.message : "Could not reach Gemini 4 Carbon."
        );
      }
    },
  });

  const handleAddSamPoint = (pt: SamPoint) => {
    const next = [...samPoints, pt];
    setSamPoints(next);
    refineMaskMutation.mutate({ points: next, reset_to_auto: false });
  };

  const handleUndoSamPoint = () => {
    if (samPoints.length === 0) return;
    const next = samPoints.slice(0, -1);
    setSamPoints(next);
    if (next.length === 0) {
      refineMaskMutation.mutate({ points: [], reset_to_auto: true });
    } else {
      refineMaskMutation.mutate({ points: next, reset_to_auto: false });
    }
  };

  const handleResetMask = () => {
    setSamPoints([]);
    refineMaskMutation.mutate({ points: [], reset_to_auto: true });
  };

  const handleReviewAction = useCallback(
    (status: ReviewStatus) => {
      if (selectedMeasurementId == null) return;
      saveReviewMutation.mutate({
        review_status: status,
        conditions,
        notes,
        advance: true,
      });
    },
    [selectedMeasurementId, conditions, notes, saveReviewMutation]
  );

  // Keyboard shortcuts: A (Accept), F (Flag), X (Exclude), S (SAM), R (Ruler), C (Compare), Up/Down
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }
      if (e.metaKey || e.ctrlKey || e.altKey) return;

      const key = e.key.toLowerCase();
      if (key === "a") {
        e.preventDefault();
        handleReviewAction("accepted");
      } else if (key === "f") {
        e.preventDefault();
        handleReviewAction("flagged");
      } else if (key === "x") {
        e.preventDefault();
        handleReviewAction("excluded");
      } else if (key === "s") {
        e.preventDefault();
        setTool("sam");
      } else if (key === "r") {
        e.preventDefault();
        setTool("ruler");
      } else if (key === "c") {
        e.preventDefault();
        setComparePrevious((v) => !v);
      } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        if (filteredQueue.length === 0 || selectedMeasurementId == null) return;
        const idx = filteredQueue.findIndex((m) => m.id === selectedMeasurementId);
        if (idx < 0) return;
        const nextIdx =
          e.key === "ArrowDown"
            ? Math.min(filteredQueue.length - 1, idx + 1)
            : Math.max(0, idx - 1);
        if (nextIdx !== idx) {
          e.preventDefault();
          onSelectMeasurement(filteredQueue[nextIdx].id);
        }
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleReviewAction, filteredQueue, selectedMeasurementId, onSelectMeasurement]);

  if (!listQuery.isLoading && measurements.length === 0) {
    return (
      <div className="mx-auto max-w-3xl px-4 py-16 text-center animate-enter-soft">
        <Card padding="lg" className="space-y-4">
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]">
            <ScanSearch className="h-6 w-6" strokeWidth={1.75} />
          </div>
          <h1 className="text-xl font-semibold text-[var(--color-text-primary)]">
            No Coral Measurements Yet
          </h1>
          <p className="text-sm text-[var(--color-text-secondary)] max-w-md mx-auto">
            Load the real SORCE demo dataset or import a dive photo folder to inspect segmentation masks, refine branches with SAM 2.1, and record health conditions.
          </p>
          <div className="pt-1">
            <Button variant="primary" onClick={onGoToImport}>
              Open Import &amp; Demo Seed
            </Button>
          </div>
        </Card>
      </div>
    );
  }

  return (
    <div className="mx-auto grid h-[calc(100vh-4rem)] max-w-[1640px] grid-cols-[194px_minmax(0,1fr)_308px] gap-3 px-3.5 py-2.5 overflow-hidden">
      {/* Left Queue Sidebar */}
      <QueueSidebar
        measurements={measurements}
        filter={queueFilter}
        onFilterChange={setQueueFilter}
        selectedId={selectedMeasurementId}
        onSelect={onSelectMeasurement}
        loading={listQuery.isLoading}
      />

      {/* Center Canvas Stage + Floating Toolbar */}
      <main className="flex min-w-0 flex-1 flex-col gap-3 overflow-hidden">
        <CanvasToolbar
          tool={tool}
          onToolChange={setTool}
          maskOpacity={maskOpacity}
          onMaskOpacityChange={setMaskOpacity}
          canUndo={samPoints.length > 0}
          onUndo={handleUndoSamPoint}
          onResetMask={handleResetMask}
          resetDisabled={!detail?.is_mask_edited && samPoints.length === 0}
          zoom={zoom}
          onZoomIn={() => setZoom((z) => Math.min(4, Number((z * 1.25).toFixed(2))))}
          onZoomOut={() => setZoom((z) => Math.max(0.5, Number((z * 0.8).toFixed(2))))}
          onZoomFit={() => setZoom(1)}
          comparePrevious={comparePrevious}
          onToggleComparePrevious={setComparePrevious}
          hasPrevious={Boolean(detail?.previous_measurement)}
          isBusy={
            refineMaskMutation.isPending ||
            calibrateRulerMutation.isPending ||
            geminiRescanMutation.isPending
          }
          onGeminiRescan={
            detail ? () => geminiRescanMutation.mutate(detail.id) : undefined
          }
          isGeminiRescanning={geminiRescanMutation.isPending}
        />

        {detail ? (
          <CoralCanvas
            measurement={detail}
            coralHistory={coralHistory}
            tool={tool}
            maskOpacity={maskOpacity}
            zoom={zoom}
            onZoomChange={setZoom}
            samPoints={samPoints}
            onAddSamPoint={handleAddSamPoint}
            onCalibrateRuler={(p1, p2, knownCm) =>
              calibrateRulerMutation.mutate({ p1, p2, known_cm: knownCm })
            }
            comparePrevious={comparePrevious}
            isBusy={
              refineMaskMutation.isPending ||
              calibrateRulerMutation.isPending ||
              geminiRescanMutation.isPending
            }
            busyLabel={
              geminiRescanMutation.isPending
                ? "Re-scanning mask, ruler & health with Gemini…"
                : calibrateRulerMutation.isPending
                  ? "Recalibrating ruler & area…"
                  : "Running SAM 2.1 mask refinement…"
            }
          />
        ) : (
          <div className="flex flex-1 items-center justify-center rounded-2xl bg-[var(--color-bg-canvas)] border border-[var(--color-border-subtle)] text-sm text-[var(--color-text-secondary)] gap-2">
            <Loader2 className="h-4 w-4 animate-spin text-[var(--color-accent-text)]" strokeWidth={2} />
            <span>Loading coral measurement…</span>
          </div>
        )}
      </main>

      {/* Right Inspector Panel */}
      {detail && (
        <InspectorPanel
          measurement={detail}
          slots={slotsQuery.data ?? []}
          conditions={conditions}
          onConditionsChange={(next) => {
            setConditions(next);
            saveReviewMutation.mutate({ conditions: next, notes });
          }}
          notes={notes}
          onNotesChange={setNotes}
          onSlotChange={(slotId) => saveReviewMutation.mutate({ slot_id: slotId })}
          reidConfidence={activeReidConfidence}
          onActivateRulerTool={() => setTool("ruler")}
          onRunTriage={() => triageMutation.mutate()}
          isTriageRunning={triageMutation.isPending}
          triageError={triageError}
          onAcceptAndNext={() => handleReviewAction("accepted")}
          onNextCoral={() => advanceToNext(detail.id)}
          allReviewed={allReviewed}
          onContinue={onContinueToAnalytics}
          onFlag={() => handleReviewAction("flagged")}
          onExclude={() => handleReviewAction("excluded")}
          isSaving={saveReviewMutation.isPending}
        />
      )}
    </div>
  );
}
