import React, { useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  ArrowRight,
  Calendar,
  Check,
  CheckCircle2,
  Database,
  FolderOpen,
  Image as ImageIcon,
  Layers,
  Loader2,
  Play,
  Plus,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Upload,
} from "lucide-react";
import type {
  BatchJobStatus,
  Nursery,
  ReidEngine,
  RulerType,
  ScannedFile,
  SegModel,
} from "../lib/types";
import {
  apiUrl,
  createNursery,
  listNurseries,
  listNurserySlots,
  resetDemoData,
  scanFolder,
  seedDemoData,
  startBatchJob,
  subscribeBatchJob,
  uploadImportFiles,
} from "../lib/api";
import {
  formatBytes,
  formatMs,
  offsetDaysIso,
  rulerTypeLabel,
  todayIso,
} from "../lib/format";
import { Badge } from "../components/ui/Badge";
import { Button } from "../components/ui/Button";
import { Card } from "../components/ui/Card";
import { Select } from "../components/ui/Select";
import { Switch } from "../components/ui/Switch";
import type { ToastTone } from "../components/ui/Toast";

export interface ImportViewProps {
  selectedNurseryId: number | null;
  onSelectNursery: (id: number | null) => void;
  onBatchComplete: (opts: {
    sessionId: number;
    nurseryId: number;
    goToMatchReview: boolean;
  }) => void;
  onToast: (tone: ToastTone, title: string, description?: string) => void;
}

interface StagedFile extends ScannedFile {
  editedCoralCode: string;
  localPreviewUrl?: string;
}

const DEMO_UNIMPORTED_FOLDER = "Data/5. March 2026";
const ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

function StagedThumbnail({
  src,
  filename,
}: {
  src: string | null;
  filename: string;
}) {
  const [failed, setFailed] = useState(false);

  if (!src || failed) {
    return (
      <div className="h-10 w-10 rounded-lg bg-[var(--color-bg-canvas)] ring-1 ring-inset ring-white/10 flex items-center justify-center shrink-0">
        <ImageIcon
          className="h-4 w-4 text-[var(--color-text-muted)]"
          strokeWidth={1.5}
        />
      </div>
    );
  }

  return (
    <img
      src={src}
      alt={filename}
      loading="lazy"
      onError={() => setFailed(true)}
      className="h-10 w-10 rounded-lg object-cover shrink-0 ring-1 ring-inset ring-white/10 bg-[var(--color-bg-canvas)]"
    />
  );
}

export function ImportView({
  selectedNurseryId,
  onSelectNursery,
  onBatchComplete,
  onToast,
}: ImportViewProps) {
  const queryClient = useQueryClient();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const nativeDateRef = useRef<HTMLInputElement | null>(null);
  const unsubJobRef = useRef<(() => void) | null>(null);

  const [nurseryMode, setNurseryMode] = useState<"existing" | "new">("existing");
  const [newNurseryName, setNewNurseryName] = useState("");
  const [newNurserySite, setNewNurserySite] = useState("Lombok — Sunken Dawa");
  const [newStructureName, setNewStructureName] = useState("Rope B");
  const [newDefaultSpecies, setNewDefaultSpecies] = useState("Acropora sp.");

  const [diveDate, setDiveDate] = useState<string>(todayIso());
  const [folderInput, setFolderInput] = useState<string>(DEMO_UNIMPORTED_FOLDER);
  const [sourceFolder, setSourceFolder] = useState<string>("");
  const [exifInferredDate, setExifInferredDate] = useState<string | null>(null);
  const [stagedFiles, setStagedFiles] = useState<StagedFile[]>([]);
  const [isDragging, setIsDragging] = useState(false);

  const [segModel, setSegModel] = useState<SegModel>("isnet");
  const [reidEngine, setReidEngine] = useState<ReidEngine>("winner_lite_89mb");
  const [rulerHint, setRulerHint] = useState<RulerType>("auto");
  const [runGemini, setRunGemini] = useState(false);
  const [skipDuplicates, setSkipDuplicates] = useState(true);

  const [activeJob, setActiveJob] = useState<BatchJobStatus | null>(null);

  const nurseriesQuery = useQuery({
    queryKey: ["nurseries"],
    queryFn: listNurseries,
  });

  const nurseries: Nursery[] = nurseriesQuery.data ?? [];
  const activeNursery = useMemo(
    () => nurseries.find((n) => n.id === selectedNurseryId) ?? nurseries[0] ?? null,
    [nurseries, selectedNurseryId]
  );

  const activeSlotsQuery = useQuery({
    queryKey: ["nursery-slots", activeNursery?.id ?? null],
    queryFn: () => listNurserySlots(activeNursery!.id),
    enabled: activeNursery != null,
  });

  const lastDiveIso = useMemo(() => {
    const dates = (activeSlotsQuery.data ?? [])
      .map((s) => s.latest_date)
      .filter((d): d is string => Boolean(d))
      .sort();
    return dates.length > 0 ? dates[dates.length - 1] : null;
  }, [activeSlotsQuery.data]);

  useEffect(() => {
    if (activeNursery && selectedNurseryId !== activeNursery.id) {
      onSelectNursery(activeNursery.id);
    }
  }, [activeNursery, selectedNurseryId, onSelectNursery]);

  // Cleanup SSE subscription & object URLs on unmount
  useEffect(() => {
    return () => {
      unsubJobRef.current?.();
      for (const f of stagedFiles) {
        if (f.localPreviewUrl) URL.revokeObjectURL(f.localPreviewUrl);
      }
    };
  }, []);

  const isBaselineMode =
    nurseryMode === "new" || (activeNursery != null && activeNursery.enrolled_corals === 0);

  const effectiveReid: ReidEngine = isBaselineMode ? "manual" : reidEngine;

  // Common EXIF date across staged files (or inferred date) when different from selected diveDate
  const commonExifDate = useMemo(() => {
    const exifDates = stagedFiles
      .map((f) => f.exif_date)
      .filter((d): d is string => Boolean(d));
    if (exifDates.length > 0) {
      const counts = new Map<string, number>();
      for (const d of exifDates) counts.set(d, (counts.get(d) ?? 0) + 1);
      const top = Array.from(counts.entries()).sort((a, b) => b[1] - a[1])[0];
      if (top) return top[0];
    }
    return exifInferredDate;
  }, [stagedFiles, exifInferredDate]);

  const showExifDateHint = Boolean(commonExifDate && commonExifDate !== diveDate);

  const createNurseryMutation = useMutation({
    mutationFn: createNursery,
    onSuccess: (created) => {
      queryClient.invalidateQueries({ queryKey: ["nurseries"] });
      onSelectNursery(created.id);
      setNurseryMode("existing");
      setNewNurseryName("");
      onToast("success", `Created nursery “${created.name}”`, "Ready for baseline photo enrollment.");
    },
    onError: (err) => {
      onToast("danger", "Could not create nursery", err instanceof Error ? err.message : String(err));
    },
  });

  const seedMutation = useMutation({
    mutationFn: () => seedDemoData(false),
    onSuccess: (res) => {
      queryClient.invalidateQueries({ queryKey: ["nurseries"] });
      queryClient.invalidateQueries({ queryKey: ["measurements"] });
      queryClient.invalidateQueries({ queryKey: ["analytics"] });
      onSelectNursery(res.nursery_id);
      setNurseryMode("existing");
      setFolderInput(res.unimported_demo_folder || DEMO_UNIMPORTED_FOLDER);
      onToast(
        "success",
        `Loaded ${res.nursery_name}`,
        `${res.sessions_seeded} sessions · ${res.measurements_seeded} measurements · ${res.enrolled_corals} enrolled corals. Ready to scan ${res.unimported_demo_folder}.`
      );
    },
    onError: (err) => {
      onToast("danger", "Demo seed failed", err instanceof Error ? err.message : String(err));
    },
  });

  const resetMutation = useMutation({
    mutationFn: resetDemoData,
    onSuccess: () => {
      queryClient.invalidateQueries();
      onSelectNursery(null);
      setStagedFiles([]);
      setActiveJob(null);
      onToast("info", "Workspace database reset", "Raw Data/ photos and local weights are untouched.");
    },
    onError: (err) => {
      onToast("danger", "Reset failed", err instanceof Error ? err.message : String(err));
    },
  });

  const scanMutation = useMutation({
    mutationFn: (folder: string) => scanFolder(folder, activeNursery?.id ?? null),
    onSuccess: (res) => {
      setSourceFolder(res.folder_path);
      const firstExif = res.files.find((f) => f.exif_date)?.exif_date || res.inferred_date || null;
      setExifInferredDate(firstExif);
      setStagedFiles(
        res.files.map((f) => ({
          ...f,
          editedCoralCode: f.inferred_coral_code || "",
        }))
      );
      onToast(
        "success",
        `Staged ${res.files.length} photo${res.files.length === 1 ? "" : "s"}`,
        res.folder_path
      );
    },
    onError: (err) => {
      onToast("danger", "Folder scan failed", err instanceof Error ? err.message : String(err));
    },
  });

  const uploadMutation = useMutation({
    mutationFn: async (files: File[]) => {
      const previewMap = new Map<string, string>();
      for (const f of files) {
        previewMap.set(f.name, URL.createObjectURL(f));
      }
      const res = await uploadImportFiles(files, activeNursery?.id ?? null);
      return { res, previewMap };
    },
    onSuccess: ({ res, previewMap }) => {
      setSourceFolder(res.folder_path);
      const firstExif = res.files.find((f) => f.exif_date)?.exif_date || res.inferred_date || null;
      setExifInferredDate(firstExif);
      setStagedFiles(
        res.files.map((f) => ({
          ...f,
          editedCoralCode: f.inferred_coral_code || "",
          localPreviewUrl: previewMap.get(f.filename),
        }))
      );
      onToast(
        "success",
        `Uploaded & staged ${res.files.length} photo${res.files.length === 1 ? "" : "s"}`,
        "MD5 hashes checked for duplicates."
      );
    },
    onError: (err) => {
      onToast("danger", "Upload failed", err instanceof Error ? err.message : String(err));
    },
  });

  const startBatchMutation = useMutation({
    mutationFn: async () => {
      let targetNurseryId = activeNursery?.id ?? null;
      let baseline = isBaselineMode;

      if (nurseryMode === "new") {
        const trimmed = newNurseryName.trim();
        if (!trimmed) {
          throw new Error("Enter a nursery name before starting the baseline batch.");
        }
        const created = await createNursery({
          name: trimmed,
          site: newNurserySite.trim() || "Lombok",
          structure_name: newStructureName.trim() || "Rope A",
          default_species: newDefaultSpecies.trim() || "Acropora sp.",
        });
        targetNurseryId = created.id;
        baseline = true;
        queryClient.invalidateQueries({ queryKey: ["nurseries"] });
        onSelectNursery(created.id);
        setNurseryMode("existing");
      }

      if (!targetNurseryId) {
        throw new Error("Select an existing nursery or create a new nursery first.");
      }

      const safeDate = ISO_DATE_RE.test(diveDate.trim()) ? diveDate.trim() : todayIso();

      const filesToSend = stagedFiles.map((f) => ({
        source_path: f.source_path,
        coral_code: baseline || effectiveReid === "manual" ? f.editedCoralCode.trim() || null : null,
      }));

      const resp = await startBatchJob({
        nursery_id: targetNurseryId,
        is_new_nursery_baseline: baseline,
        dive_date: safeDate,
        source_folder: sourceFolder || folderInput,
        seg_model: segModel,
        ruler_hint: rulerHint,
        reid_engine: baseline ? "manual" : reidEngine,
        run_gemini: runGemini,
        skip_duplicates: skipDuplicates,
        files: filesToSend,
      });

      return { resp, targetNurseryId, baseline };
    },
    onSuccess: ({ resp, targetNurseryId, baseline }) => {
      unsubJobRef.current?.();
      setActiveJob({
        job_id: resp.job_id,
        job_type: "batch_measure_and_match",
        session_id: resp.session_id,
        status: "running",
        total: resp.total,
        processed: 0,
        current_file: null,
        stage: "initializing",
        timings_ms: {},
        error: null,
      });

      unsubJobRef.current = subscribeBatchJob(
        resp.job_id,
        (status) => {
          setActiveJob(status);
          if (status.status === "completed") {
            queryClient.invalidateQueries({ queryKey: ["nurseries"] });
            queryClient.invalidateQueries({ queryKey: ["measurements"] });
            queryClient.invalidateQueries({ queryKey: ["analytics"] });
            const shouldGoMatchReview = !baseline && reidEngine !== "manual";
            onToast(
              "success",
              `Batch completed (${status.processed}/${status.total} photos)`,
              shouldGoMatchReview
                ? "Opening side-by-side Coral Re-ID Match Review…"
                : "Opening Interactive Review Workbench…"
            );
            onBatchComplete({
              sessionId: status.session_id,
              nurseryId: targetNurseryId,
              goToMatchReview: shouldGoMatchReview,
            });
          } else if (status.status === "failed") {
            onToast("danger", "Batch processing failed", status.error || "Unknown pipeline error");
          }
        },
        (err) => {
          onToast("warning", "Progress stream interrupted", err.message);
        }
      );
    },
    onError: (err) => {
      onToast("danger", "Could not start batch", err instanceof Error ? err.message : String(err));
    },
  });

  const duplicateCount = stagedFiles.filter((f) => f.is_duplicate).length;
  const runnableCount = skipDuplicates
    ? stagedFiles.length - duplicateCount
    : stagedFiles.length;

  const isJobRunning =
    activeJob?.status === "queued" || activeJob?.status === "running";

  const handleDropFiles = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const list = Array.from(e.dataTransfer.files).filter((f) =>
      /\.(jpe?g|png|webp|bmp|tif|tiff)$/i.test(f.name)
    );
    if (list.length > 0) {
      uploadMutation.mutate(list);
    }
  };

  const handleFilePicker = (e: React.ChangeEvent<HTMLInputElement>) => {
    const list = Array.from(e.target.files || []).filter((f) =>
      /\.(jpe?g|png|webp|bmp|tif|tiff)$/i.test(f.name)
    );
    if (list.length > 0) {
      uploadMutation.mutate(list);
    }
    e.target.value = "";
  };

  const dateChips = [
    { id: "today", label: "Today", value: todayIso(), disabled: false },
    { id: "yesterday", label: "Yesterday", value: offsetDaysIso(-1), disabled: false },
    { id: "minus2", label: "−2 Days", value: offsetDaysIso(-2), disabled: false },
    {
      id: "exif",
      label: "EXIF Date",
      value: commonExifDate || "",
      disabled: !commonExifDate,
    },
  ];

  const progressPct =
    activeJob && activeJob.total > 0
      ? Math.min(100, Math.round((activeJob.processed / activeJob.total) * 100))
      : 0;

  return (
    <div className="mx-auto max-w-[1520px] px-4 lg:px-6 py-3.5 animate-enter-soft">
      {/* Empty Database Demo Banner */}
      {!nurseriesQuery.isLoading && nurseries.length === 0 && (
        <div className="surface-card mb-4 rounded-2xl p-4 flex items-center justify-between gap-4 flex-wrap border border-[var(--color-accent-solid)]/30">
          <div className="flex items-start gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]">
              <Database className="h-5 w-5" strokeWidth={1.75} />
            </div>
            <div>
              <h2 className="text-base font-semibold text-[var(--color-text-primary)]">
                Start with Real SORCE Lombok Nursery Data
              </h2>
              <p className="text-sm text-[var(--color-text-secondary)] mt-0.5 max-w-2xl">
                Seed 4 historical dives (May–Nov 2025, 13 enrolled corals) into{" "}
                <strong className="text-[var(--color-text-primary)]">SORCE Nursery — Rope A</strong>{" "}
                while leaving <code className="text-xs text-[var(--color-accent-text)]">Data/5. March 2026</code>{" "}
                ready for live offline Re-ID auto-matching.
              </p>
            </div>
          </div>
          <Button
            variant="secondary"
            onClick={() => seedMutation.mutate()}
            disabled={seedMutation.isPending}
            leadingIcon={
              seedMutation.isPending ? (
                <Loader2 className="h-4 w-4 animate-spin" strokeWidth={2} />
              ) : (
                <Sparkles className="h-4 w-4 text-[var(--color-accent-text)]" strokeWidth={1.75} />
              )
            }
          >
            {seedMutation.isPending
              ? "Seeding Real SORCE Data…"
              : "Load SORCE Demo Data (May–Nov 2025)"}
          </Button>
        </div>
      )}

      {/* Main 2-Column Layout — equal bottom height at 1440x900 */}
      <div className="grid grid-cols-1 lg:grid-cols-[364px_minmax(0,1fr)] xl:grid-cols-[384px_minmax(0,1fr)] gap-4 items-stretch">
        {/* LEFT COLUMN: equal height flex column */}
        <div className="flex flex-col lg:h-[calc(100vh-88px)] min-h-0 gap-3">
          {/* Card 1: Dive Session Setup */}
          <Card padding="md" className="space-y-3">
            <div className="flex items-center justify-between gap-2">
              <h1 className="text-base font-semibold tracking-[-0.015em] text-[var(--color-text-primary)]">
                Dive Session Setup
              </h1>
              {nurseries.length > 0 && (
                <button
                  type="button"
                  onClick={() => resetMutation.mutate()}
                  disabled={resetMutation.isPending}
                  title="Reset demo database (keeps Data/ and models/)"
                  className="tap-clean inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs text-[var(--color-text-muted)] hover:text-[var(--color-text-primary)] hover:bg-[var(--color-bg-hover)] transition-colors duration-150 cursor-pointer"
                >
                  <RotateCcw className="h-3.5 w-3.5" strokeWidth={1.75} />
                  <span>Reset</span>
                </button>
              )}
            </div>

            {/* Existing Nursery vs + New Nursery Segmented Switch */}
            <div className="grid grid-cols-2 gap-1 rounded-xl bg-[var(--color-bg-page)] p-1 border border-[var(--color-border-subtle)]">
              <button
                type="button"
                onClick={() => setNurseryMode("existing")}
                className={[
                  "tap-clean rounded-lg px-3 py-1.5 text-xs font-semibold cursor-pointer transition-[background-color,color] duration-150",
                  nurseryMode === "existing"
                    ? "bg-[var(--color-bg-hover)] text-[var(--color-text-primary)] shadow-[0_0_0_1px_oklch(1_0_0/0.08)]"
                    : "text-[var(--color-text-muted)] hover:text-[var(--color-text-secondary)]",
                ].join(" ")}
              >
                Existing Nursery
              </button>
              <button
                type="button"
                onClick={() => setNurseryMode("new")}
                className={[
                  "tap-clean inline-flex items-center justify-center gap-1 rounded-lg px-3 py-1.5 text-xs font-semibold cursor-pointer transition-[background-color,color] duration-150",
                  nurseryMode === "new"
                    ? "bg-[var(--color-bg-hover)] text-[var(--color-text-primary)] shadow-[0_0_0_1px_oklch(1_0_0/0.08)]"
                    : "text-[var(--color-text-muted)] hover:text-[var(--color-text-secondary)]",
                ].join(" ")}
              >
                <Plus className="h-3.5 w-3.5" strokeWidth={2} />
                <span>New Nursery</span>
              </button>
            </div>

            {nurseryMode === "existing" ? (
              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <label
                    htmlFor="nursery-select"
                    className="text-xs font-medium text-[var(--color-text-secondary)]"
                  >
                    Nursery
                  </label>
                  {activeNursery && (
                    <Badge
                      tone={activeNursery.reid_ready ? "success" : "neutral"}
                      icon={<CheckCircle2 className="h-3 w-3" strokeWidth={2} />}
                    >
                      {activeNursery.reid_ready ? "Re-ID Ready" : "Baseline Needed"}
                    </Badge>
                  )}
                </div>
                <Select
                  id="nursery-select"
                  value={activeNursery?.id ?? ""}
                  title={activeNursery?.name || "Select nursery"}
                  onChange={(e) => onSelectNursery(Number(e.target.value) || null)}
                  disabled={nurseries.length === 0}
                  className="rounded-xl px-3 py-2 text-base sm:text-sm font-medium"
                >
                  {nurseries.length === 0 ? (
                    <option value="">No nurseries yet — create or seed</option>
                  ) : (
                    nurseries.map((n) => (
                      <option key={n.id} value={n.id}>
                        {n.name}
                      </option>
                    ))
                  )}
                </Select>
                {activeNursery && (
                  <p className="text-xs text-[var(--color-text-secondary)] tabular-nums truncate" title={activeNursery.site}>
                    {activeNursery.site} · {activeNursery.enrolled_corals} corals · {activeNursery.sessions_count} sessions
                  </p>
                )}
              </div>
            ) : (
              <div className="space-y-2 rounded-xl bg-[var(--color-bg-page)]/70 border border-[var(--color-border-subtle)] p-3 animate-enter-soft">
                <label className="block space-y-1">
                  <span className="text-xs font-medium text-[var(--color-text-secondary)]">
                    Nursery Name
                  </span>
                  <input
                    type="text"
                    value={newNurseryName}
                    onChange={(e) => setNewNurseryName(e.target.value)}
                    placeholder="e.g. SORCE Sunken Dawa — Rope B"
                    className="field-input w-full rounded-lg px-3 py-1.5 text-base sm:text-sm"
                  />
                </label>
                <div className="grid grid-cols-2 gap-2">
                  <label className="block space-y-1">
                    <span className="text-xs font-medium text-[var(--color-text-secondary)]">
                      Site
                    </span>
                    <input
                      type="text"
                      value={newNurserySite}
                      onChange={(e) => setNewNurserySite(e.target.value)}
                      className="field-input w-full rounded-lg px-2.5 py-1.5 text-base sm:text-sm"
                    />
                  </label>
                  <label className="block space-y-1">
                    <span className="text-xs font-medium text-[var(--color-text-secondary)]">
                      Structure
                    </span>
                    <input
                      type="text"
                      value={newStructureName}
                      onChange={(e) => setNewStructureName(e.target.value)}
                      className="field-input w-full rounded-lg px-2.5 py-1.5 text-base sm:text-sm"
                    />
                  </label>
                </div>
                <label className="block space-y-1">
                  <span className="text-xs font-medium text-[var(--color-text-secondary)]">
                    Default Species
                  </span>
                  <input
                    type="text"
                    value={newDefaultSpecies}
                    onChange={(e) => setNewDefaultSpecies(e.target.value)}
                    className="field-input w-full rounded-lg px-2.5 py-1.5 text-base sm:text-sm"
                  />
                </label>
                <Button
                  size="sm"
                  variant="secondary"
                  className="w-full"
                  disabled={!newNurseryName.trim() || createNurseryMutation.isPending}
                  onClick={() =>
                    createNurseryMutation.mutate({
                      name: newNurseryName.trim(),
                      site: newNurserySite.trim() || "Lombok",
                      structure_name: newStructureName.trim() || "Rope A",
                      default_species: newDefaultSpecies.trim() || "Acropora sp.",
                    })
                  }
                  leadingIcon={
                    createNurseryMutation.isPending ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={2} />
                    ) : (
                      <Plus className="h-3.5 w-3.5" strokeWidth={2} />
                    )
                  }
                >
                  Create Nursery Now
                </Button>
              </div>
            )}

            {/* Strictly ISO YYYY-MM-DD Dive Date Picker (never locale-warped DD.MM.YYYY) */}
            <div className="space-y-2">
              <label
                htmlFor="dive-date-input"
                className="flex items-center justify-between text-xs font-medium text-[var(--color-text-secondary)]"
              >
                <span>Dive Date</span>
                <span className="text-xs tabular-nums text-[var(--color-text-muted)]">
                  ISO YYYY-MM-DD
                </span>
              </label>

              <div className="relative flex items-center">
                <input
                  id="dive-date-input"
                  type="text"
                  inputMode="numeric"
                  value={diveDate}
                  onChange={(e) => setDiveDate(e.target.value)}
                  placeholder="YYYY-MM-DD"
                  className="field-input w-full rounded-xl pl-3 pr-10 py-2 text-base sm:text-sm font-sans font-medium tabular-nums"
                />
                <input
                  ref={nativeDateRef}
                  type="date"
                  tabIndex={-1}
                  aria-hidden="true"
                  value={ISO_DATE_RE.test(diveDate) ? diveDate : todayIso()}
                  onChange={(e) => {
                    if (e.target.value) setDiveDate(e.target.value);
                  }}
                  className="sr-only"
                />
                <button
                  type="button"
                  aria-label="Open calendar date picker"
                  onClick={() => {
                    const el = nativeDateRef.current;
                    if (!el) return;
                    if (typeof el.showPicker === "function") {
                      el.showPicker();
                    } else {
                      el.focus();
                    }
                  }}
                  className="tap-clean absolute right-2 rounded-lg p-1.5 text-[var(--color-text-secondary)] hover:text-[var(--color-text-primary)] hover:bg-[var(--color-bg-hover)] transition-colors duration-150 cursor-pointer"
                >
                  <Calendar className="h-4 w-4" strokeWidth={1.75} />
                </button>
              </div>

              <div className="grid grid-cols-4 gap-1.5">
                {dateChips.map((chip) => {
                  const isActive = !chip.disabled && diveDate === chip.value;
                  return (
                    <button
                      key={chip.id}
                      type="button"
                      disabled={chip.disabled}
                      onClick={() => chip.value && setDiveDate(chip.value)}
                      className={[
                        "tap-clean inline-flex items-center justify-center gap-1 rounded-full px-2 py-1 text-xs font-medium border whitespace-nowrap cursor-pointer",
                        "transition-[background-color,border-color,color,transform] duration-150 active:scale-[0.96]",
                        "disabled:opacity-40 disabled:pointer-events-none",
                        isActive
                          ? "bg-[var(--color-accent-solid)]/16 border-[var(--color-accent-solid)]/60 text-[var(--color-accent-text)] font-semibold"
                          : "bg-[var(--color-bg-elevated)] border-[var(--color-border-subtle)] text-[var(--color-text-secondary)] hover:border-[var(--color-border-strong)] hover:text-[var(--color-text-primary)]",
                      ].join(" ")}
                    >
                      {isActive && <Check className="h-3 w-3 shrink-0" strokeWidth={2.25} />}
                      <span>{chip.label}</span>
                    </button>
                  );
                })}
              </div>

              {showExifDateHint && commonExifDate && (
                <div className="rounded-lg bg-amber-500/15 border border-amber-400/30 px-2.5 py-1.5 flex items-center justify-between gap-2 text-xs animate-enter-soft">
                  <span className="inline-flex items-center gap-1.5 text-amber-300 tabular-nums">
                    <AlertTriangle className="h-3.5 w-3.5 shrink-0" strokeWidth={1.75} />
                    <span>EXIF says {commonExifDate}</span>
                  </span>
                  <button
                    type="button"
                    onClick={() => setDiveDate(commonExifDate)}
                    className="tap-clean font-semibold text-amber-200 underline underline-offset-2 hover:text-white whitespace-nowrap cursor-pointer"
                  >
                    Use EXIF Date
                  </button>
                </div>
              )}
            </div>
          </Card>

          {/* Card 2: Offline Processing Pipeline */}
          <Card padding="md" className="space-y-3">
            <h2 className="text-base font-semibold tracking-[-0.01em] text-[var(--color-text-primary)]">
              Offline Processing Pipeline
            </h2>

            <div className="space-y-2.5">
              <div className="flex items-center justify-between gap-3">
                <label
                  htmlFor="seg-model-select"
                  className="text-xs font-medium text-[var(--color-text-secondary)] shrink-0"
                >
                  Segmentation
                </label>
                <Select
                  id="seg-model-select"
                  wrapperClassName="w-52"
                  value={segModel}
                  title="Segmentation model"
                  onChange={(e) => setSegModel(e.target.value as SegModel)}
                  className="rounded-lg px-2.5 py-1.5 text-base sm:text-xs font-medium"
                >
                  <option value="isnet">ISNet Fast CPU</option>
                  <option value="birefnet">BiRefNet High-Acc</option>
                </Select>
              </div>

              <div className="flex items-center justify-between gap-3">
                <label
                  htmlFor="reid-engine-select"
                  className="text-xs font-medium text-[var(--color-text-secondary)] shrink-0"
                >
                  Coral Re-ID
                </label>
                <Select
                  id="reid-engine-select"
                  wrapperClassName="w-52"
                  value={effectiveReid}
                  title="Coral Re-ID matching engine"
                  disabled={isBaselineMode}
                  onChange={(e) => setReidEngine(e.target.value as ReidEngine)}
                  className="rounded-lg px-2.5 py-1.5 text-base sm:text-xs font-medium disabled:opacity-60"
                >
                  <option value="winner_lite_89mb">Winner-Lite 89 MB</option>
                  <option value="dual_202mb">Dual-202MB High-Acc</option>
                  <option value="manual">Manual IDs</option>
                </Select>
              </div>

              <div className="flex items-center justify-between gap-3">
                <label
                  htmlFor="ruler-hint-select"
                  className="text-xs font-medium text-[var(--color-text-secondary)] shrink-0"
                >
                  Scale Ruler
                </label>
                <Select
                  id="ruler-hint-select"
                  wrapperClassName="w-52"
                  value={rulerHint}
                  title="Scale ruler detection mode"
                  onChange={(e) => setRulerHint(e.target.value as RulerType)}
                  className="rounded-lg px-2.5 py-1.5 text-base sm:text-xs font-medium"
                >
                  <option value="auto">Auto-Detect (All 3)</option>
                  <option value="grid_slate">15 cm Grid Slate</option>
                  <option value="blue_slate">Blue Slate</option>
                  <option value="tank_banger">Tank Banger</option>
                </Select>
              </div>

              <div className="flex items-center justify-between gap-3 pt-2 border-t border-[var(--color-border-subtle)]">
                <div>
                  <span className="block text-xs font-medium text-[var(--color-text-primary)]">
                    Opt-in Gemini 4 Carbon
                  </span>
                  <span className="block text-xs text-[var(--color-text-secondary)]">
                    ~87 KB/photo · OFF by default
                  </span>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <span className="text-xs font-semibold uppercase tracking-[0.04em] text-[var(--color-text-secondary)]">
                    {runGemini ? "ON" : "OFF"}
                  </span>
                  <Switch
                    checked={runGemini}
                    onChange={setRunGemini}
                    label="Opt-in Gemini 4 Carbon cloud assist"
                  />
                </div>
              </div>
            </div>

            {/* Compact 1-Line Preflight Summary directly above primary CTA */}
            {stagedFiles.length > 0 && (
              <p
                aria-live="polite"
                className="text-xs text-[var(--color-text-secondary)] tabular-nums text-center truncate"
              >
                {runnableCount} unique · {diveDate} ·{" "}
                {nurseryMode === "new"
                  ? newNurseryName.trim() || "New Nursery"
                  : activeNursery?.name.split("—").pop()?.trim() ||
                    activeNursery?.name ||
                    "Nursery"}{" "}
                · local only
              </p>
            )}

            {/* SINGLE Filled Primary Ocean Teal CTA on Import View */}
            <Button
              variant="primary"
              size="lg"
              className="w-full"
              disabled={
                stagedFiles.length === 0 ||
                runnableCount === 0 ||
                isJobRunning ||
                startBatchMutation.isPending
              }
              onClick={() => startBatchMutation.mutate()}
              leadingIcon={
                isJobRunning || startBatchMutation.isPending ? (
                  <Loader2 className="h-4 w-4 animate-spin" strokeWidth={2} />
                ) : (
                  <Play className="h-4 w-4" strokeWidth={2} />
                )
              }
            >
              {isJobRunning
                ? `Processing ${activeJob?.processed ?? 0}/${activeJob?.total ?? 0}…`
                : stagedFiles.length > 0
                  ? `Start Offline Batch (${runnableCount} Photo${runnableCount === 1 ? "" : "s"})`
                  : "Start Offline Batch"}
            </Button>

            {/* Live SSE Progress Card */}
            {activeJob && (
              <div className="rounded-xl bg-[var(--color-bg-page)]/85 border border-[var(--color-border-strong)] p-3 space-y-2 animate-enter-soft">
                <div className="flex items-center justify-between text-xs tabular-nums">
                  <span className="font-semibold text-[var(--color-accent-text)] capitalize">
                    {activeJob.stage.replace(/_/g, " ")}
                  </span>
                  <span className="font-semibold text-[var(--color-text-primary)]">
                    {activeJob.processed}/{activeJob.total} ({progressPct}%)
                  </span>
                </div>

                <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                  <div
                    className="h-full rounded-full bg-[var(--color-accent-solid)] transition-[width] duration-200 ease-out"
                    style={{ width: `${progressPct}%` }}
                  />
                </div>

                {activeJob.current_file && (
                  <p className="text-xs text-[var(--color-text-secondary)] truncate">
                    Current: <span className="text-[var(--color-text-primary)]">{activeJob.current_file}</span>
                  </p>
                )}

                {activeJob.timings_ms && Object.keys(activeJob.timings_ms).length > 0 && (
                  <div className="flex flex-wrap gap-x-3 gap-y-1 text-xs tabular-nums text-[var(--color-text-muted)] pt-1 border-t border-[var(--color-border-subtle)]">
                    {activeJob.timings_ms.avg_ruler != null && (
                      <span>Ruler: {formatMs(activeJob.timings_ms.avg_ruler)}</span>
                    )}
                    {activeJob.timings_ms.avg_seg != null && (
                      <span>Seg: {formatMs(activeJob.timings_ms.avg_seg)}</span>
                    )}
                    {activeJob.timings_ms.avg_reid != null && (
                      <span>Re-ID: {formatMs(activeJob.timings_ms.avg_reid)}</span>
                    )}
                    {activeJob.timings_ms.total_elapsed != null && (
                      <span>Elapsed: {formatMs(activeJob.timings_ms.total_elapsed)}</span>
                    )}
                  </div>
                )}

                {activeJob.error && (
                  <p className="text-xs text-[var(--color-status-danger)]">{activeJob.error}</p>
                )}
              </div>
            )}
          </Card>

          {/* Card 3: Active Nursery Baseline Summary — non-redundant baseline stat with uniform spacing */}
          {activeNursery && (
            <Card padding="md" className="flex-1 flex flex-col justify-between space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5">
                  <Layers className="h-4 w-4 text-[var(--color-accent-text)]" strokeWidth={1.75} />
                  <h2 className="text-sm font-semibold tracking-[-0.01em] text-[var(--color-text-primary)]">
                    Active Nursery Baseline
                  </h2>
                </div>
                <span className="text-xs tabular-nums text-[var(--color-text-secondary)]">
                  {activeNursery.sessions_count} dives
                </span>
              </div>

              <div className="grid grid-cols-2 gap-2 text-xs">
                <div className="rounded-lg bg-[var(--color-bg-elevated)]/70 border border-[var(--color-border-subtle)] px-2.5 py-2">
                  <span className="block text-[var(--color-text-muted)]">Last Dive</span>
                  <span className="font-sans font-semibold tabular-nums text-[var(--color-text-primary)]">
                    {lastDiveIso || "—"}
                  </span>
                </div>
                <div className="rounded-lg bg-[var(--color-bg-elevated)]/70 border border-[var(--color-border-subtle)] px-2.5 py-2">
                  <span className="block text-[var(--color-text-muted)]">Active Corals</span>
                  <span className="font-semibold tabular-nums text-[var(--color-text-primary)]">
                    {activeNursery.enrolled_corals} fragments
                  </span>
                </div>
              </div>

              <div className="flex items-center justify-between gap-2 rounded-lg bg-[var(--color-bg-page)]/70 border border-[var(--color-border-subtle)] px-2.5 py-2 text-xs">
                <span className="inline-flex items-center gap-1.5 text-[var(--color-text-muted)] shrink-0">
                  <ShieldCheck className="h-3.5 w-3.5 text-[var(--color-accent-text)]" strokeWidth={1.5} />
                  <span>Historical Hygiene</span>
                </span>
                <span className="font-medium tabular-nums text-[var(--color-text-primary)] whitespace-nowrap">
                  {activeNursery.sessions_count >= 4
                    ? "4 MD5 dups filtered (Nov 2025)"
                    : "MD5 dedup guard active"}
                </span>
              </div>
            </Card>
          )}
        </div>

        {/* RIGHT COLUMN: Fixed viewport height equal to left column */}
        <div className="flex flex-col lg:h-[calc(100vh-88px)] min-h-0 gap-3 min-w-0">
          {/* Unified Top Staging Card: Dropzone + Local Folder Scanner without stacked border dissonance */}
          <div className="surface-card shrink-0 rounded-2xl p-3.5 space-y-2.5">
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDropFiles}
              className={[
                "rounded-xl border border-dashed px-4 py-2.5 transition-[border-color,background-color] duration-150",
                isDragging
                  ? "border-[var(--color-accent-solid)] bg-[var(--color-accent-subtle)]/50"
                  : "border-white/15 bg-[#060F1D]/70 hover:border-[var(--color-accent-solid)]/50",
              ].join(" ")}
            >
              <input
                ref={fileInputRef}
                type="file"
                multiple
                accept="image/jpeg,image/png,image/webp"
                onChange={handleFilePicker}
                className="hidden"
              />

              <div className="flex items-center justify-between gap-4 flex-wrap">
                <div className="flex items-center gap-3 min-w-0">
                  <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[var(--color-bg-elevated)] text-[var(--color-accent-text)]">
                    {uploadMutation.isPending ? (
                      <Loader2 className="h-4.5 w-4.5 animate-spin" strokeWidth={1.75} />
                    ) : (
                      <Upload className="h-4.5 w-4.5" strokeWidth={1.75} />
                    )}
                  </div>
                  <div className="min-w-0">
                    <p className="text-sm font-medium text-[var(--color-text-primary)] truncate">
                      {stagedFiles.length > 0
                        ? `Staged ${stagedFiles.length} dive photo${stagedFiles.length === 1 ? "" : "s"} · Drop more to replace`
                        : "Drop Dive Photos Here or Browse Files"}
                    </p>
                    <p className="text-xs text-[var(--color-text-secondary)]">
                      JPEG / PNG · Automatic EXIF date &amp; MD5 duplicate check
                    </p>
                  </div>
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  <Button
                    size="sm"
                    variant="secondary"
                    className="h-9 min-h-9"
                    onClick={() => fileInputRef.current?.click()}
                    disabled={uploadMutation.isPending}
                    leadingIcon={<Upload className="h-3.5 w-3.5" strokeWidth={1.75} />}
                  >
                    Choose Photos
                  </Button>
                  {nurseries.length === 0 && (
                    <button
                      type="button"
                      onClick={() => seedMutation.mutate()}
                      disabled={seedMutation.isPending}
                      className="tap-clean text-xs font-medium text-[var(--color-accent-text)] underline underline-offset-4 hover:brightness-110 cursor-pointer px-1.5 py-1"
                    >
                      Load Demo Data
                    </button>
                  )}
                </div>
              </div>
            </div>

            {/* Local Folder Path Bar + Quiet Demo Quick-Fill Link */}
            <form
              onSubmit={(e) => {
                e.preventDefault();
                if (folderInput.trim()) scanMutation.mutate(folderInput.trim());
              }}
              className="space-y-1.5"
            >
              <div className="flex items-center gap-2">
                <div className="relative flex-1 min-w-0">
                  <FolderOpen
                    className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-[var(--color-text-muted)]"
                    strokeWidth={1.5}
                  />
                  <input
                    type="text"
                    value={folderInput}
                    onChange={(e) => setFolderInput(e.target.value)}
                    placeholder="Local folder path (e.g. Data/5. March 2026)"
                    aria-label="Local folder path to scan"
                    className="field-input h-9 w-full rounded-xl pl-9 pr-3 py-1.5 text-base sm:text-sm"
                  />
                </div>
                <Button
                  type="submit"
                  size="sm"
                  variant="secondary"
                  className="h-9 min-h-9 px-3.5"
                  disabled={!folderInput.trim() || scanMutation.isPending}
                  leadingIcon={
                    scanMutation.isPending ? (
                      <Loader2 className="h-4 w-4 animate-spin" strokeWidth={2} />
                    ) : (
                      <FolderOpen className="h-4 w-4" strokeWidth={1.75} />
                    )
                  }
                >
                  Scan Folder
                </Button>
              </div>
              <div className="flex items-center justify-between text-xs text-[var(--color-text-secondary)] px-0.5">
                <span>Local field folder stays on disk — zero upload required.</span>
                {folderInput.trim() !== DEMO_UNIMPORTED_FOLDER && (
                  <button
                    type="button"
                    onClick={() => {
                      setFolderInput(DEMO_UNIMPORTED_FOLDER);
                      scanMutation.mutate(DEMO_UNIMPORTED_FOLDER);
                    }}
                    disabled={scanMutation.isPending}
                    className="tap-clean text-[var(--color-accent-text)] hover:underline cursor-pointer shrink-0 ml-2"
                  >
                    Quick-fill: {DEMO_UNIMPORTED_FOLDER}
                  </button>
                )}
              </div>
            </form>
          </div>

          {/* Staging Table Card — true flex-col so 7 crisp full rows render cleanly with subtle h-5 edge fade */}
          <Card
            padding="none"
            className="flex-1 min-h-0 flex flex-col overflow-hidden rounded-2xl"
          >
            <div className="shrink-0 flex items-center justify-between gap-3 px-4 py-2.5 border-b border-[var(--color-border-subtle)] flex-wrap">
              <div className="flex items-center gap-2 flex-wrap">
                <h2 className="text-sm font-semibold text-[var(--color-text-primary)]">
                  Staged Dive Photos
                </h2>
                <span className="rounded-full bg-[var(--color-bg-elevated)] px-2 py-0.5 text-xs font-semibold tabular-nums text-[var(--color-text-secondary)]">
                  {stagedFiles.length}
                </span>
                {stagedFiles.length > 0 && (
                  <span className="inline-flex items-center gap-1.5 rounded-full bg-white/[0.04] border border-white/10 px-2.5 py-0.5 text-xs font-medium tabular-nums text-[var(--color-text-secondary)]">
                    <CheckCircle2 className="h-3 w-3 text-emerald-300 shrink-0" strokeWidth={2} />
                    <span>
                      {runnableCount} ready · {duplicateCount} duplicate{duplicateCount === 1 ? "" : "s"} in batch
                    </span>
                  </span>
                )}
              </div>

              {duplicateCount > 0 && (
                <div className="flex items-center gap-2 text-xs text-[var(--color-text-secondary)]">
                  <span>Skip duplicates</span>
                  <Switch
                    size="sm"
                    checked={skipDuplicates}
                    onChange={setSkipDuplicates}
                    label="Skip duplicate photos by MD5 hash"
                  />
                </div>
              )}
            </div>

            {stagedFiles.length === 0 ? (
              <div className="flex-1 flex flex-col items-center justify-center px-6 py-10 text-center">
                <ImageIcon
                  className="h-9 w-9 text-[var(--color-text-muted)]/60"
                  strokeWidth={1.25}
                />
                <p className="mt-3 text-sm font-medium text-[var(--color-text-secondary)]">
                  No photos staged yet
                </p>
                <p className="mt-1 text-xs text-[var(--color-text-muted)] max-w-md mx-auto">
                  Drop dive JPGs above or click{" "}
                  <strong className="text-[var(--color-text-secondary)]">Scan Folder</strong>{" "}
                  to preview thumbnails, inspect ISO EXIF dates, and flag MD5 duplicates before running offline segmentation.
                </p>
              </div>
            ) : (
              <div className="relative min-h-0 flex-1 overflow-hidden">
                <div
                  className="h-full overflow-y-auto overflow-x-auto overscroll-contain pb-9"
                  style={{
                    scrollbarGutter: "stable",
                    maskImage:
                      stagedFiles.length > 7
                        ? "linear-gradient(to bottom, #000 calc(100% - 36px), transparent 100%)"
                        : undefined,
                    WebkitMaskImage:
                      stagedFiles.length > 7
                        ? "linear-gradient(to bottom, #000 calc(100% - 36px), transparent 100%)"
                        : undefined,
                  }}
                >
                  <table className="w-full text-left border-collapse">
                    <thead className="sticky top-0 z-10 bg-[var(--color-bg-surface)] border-b border-[var(--color-border-subtle)] text-xs font-semibold uppercase tracking-[0.04em] text-[var(--color-text-muted)]">
                      <tr>
                        <th className="py-2 pl-4 pr-2 w-16">Preview</th>
                        <th className="py-2 px-3">Filename</th>
                        {(isBaselineMode || effectiveReid === "manual") && (
                          <th className="py-2 px-3 w-36">Coral ID</th>
                        )}
                        <th className="py-2 px-3 min-w-[132px] w-[20%]">EXIF Date</th>
                        <th className="py-2 px-3 text-right min-w-[96px] w-[14%]">Size</th>
                        <th className="py-2 pl-3 pr-4 text-right w-[16%]">Status</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--color-border-subtle)]/70 text-sm">
                      {stagedFiles.map((file, idx) => {
                        const thumbSrc =
                          file.localPreviewUrl ||
                          (file.thumbnail_url ? apiUrl(file.thumbnail_url) : null);
                        const effectiveFileRuler = file.ruler_hint || rulerHint;
                        const hasCustomRuler =
                          effectiveFileRuler && effectiveFileRuler !== "auto";

                        return (
                          <tr
                            key={`${file.source_path}-${idx}`}
                            className="hover:bg-[var(--color-bg-elevated)]/40 transition-colors duration-100"
                          >
                            <td className="py-2 pl-4 pr-2">
                              <StagedThumbnail src={thumbSrc} filename={file.filename} />
                            </td>

                            <td className="py-2 px-3">
                              <div className="flex items-center gap-2 min-w-0">
                                <span className="font-medium text-[var(--color-text-primary)] truncate max-w-[240px]">
                                  {file.filename}
                                </span>
                                {hasCustomRuler && (
                                  <span className="inline-flex items-center rounded-md bg-white/[0.05] border border-white/10 px-1.5 py-0.5 text-[11px] font-medium text-[var(--color-text-secondary)] whitespace-nowrap">
                                    {rulerTypeLabel(effectiveFileRuler)}
                                  </span>
                                )}
                              </div>
                              <div
                                className={
                                  file.is_duplicate
                                    ? "text-xs font-medium text-amber-300"
                                    : "text-xs text-[var(--color-text-secondary)]"
                                }
                              >
                                {file.is_duplicate
                                  ? `MD5 duplicate${file.duplicate_of ? ` · ${file.duplicate_of}` : ""}`
                                  : file.exif_date
                                    ? "EXIF verified · unique MD5"
                                    : "No EXIF · unique MD5"}
                              </div>
                            </td>

                            {(isBaselineMode || effectiveReid === "manual") && (
                              <td className="py-2 px-3">
                                <input
                                  type="text"
                                  value={file.editedCoralCode}
                                  onChange={(e) => {
                                    const val = e.target.value;
                                    setStagedFiles((prev) =>
                                      prev.map((item, i) =>
                                        i === idx ? { ...item, editedCoralCode: val } : item
                                      )
                                    );
                                  }}
                                  placeholder="e.g. B1"
                                  aria-label={`Coral ID for ${file.filename}`}
                                  className="field-input w-28 rounded-lg px-2.5 py-1 text-base sm:text-xs font-semibold"
                                />
                              </td>
                            )}

                            <td className="py-2 px-3 min-w-[132px] text-xs tabular-nums text-[var(--color-text-secondary)] whitespace-nowrap">
                              <div className="flex items-center gap-1.5">
                                <Calendar className="h-3.5 w-3.5 text-[var(--color-text-muted)] shrink-0" strokeWidth={1.5} />
                                <span className="font-sans tabular-nums">{file.exif_date || "No EXIF"}</span>
                              </div>
                            </td>

                            <td className="py-2 px-3 text-right min-w-[96px] text-xs tabular-nums text-[var(--color-text-muted)] whitespace-nowrap">
                              {formatBytes(file.file_size_bytes)}
                            </td>

                            <td className="py-2 pl-3 pr-4 text-right">
                              <div className="inline-flex flex-col items-end gap-1">
                                {file.is_duplicate ? (
                                  <>
                                    <Badge
                                      tone="warning"
                                      icon={<AlertTriangle className="h-3 w-3" strokeWidth={2} />}
                                    >
                                      MD5 Duplicate
                                    </Badge>
                                    {skipDuplicates && (
                                      <span className="text-xs text-[var(--color-text-muted)]">
                                        Will Skip
                                      </span>
                                    )}
                                  </>
                                ) : (
                                  <span className="inline-flex items-center gap-1.5 text-xs font-medium text-emerald-300">
                                    <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400 shrink-0" strokeWidth={2} />
                                    <span>Ready</span>
                                  </span>
                                )}
                              </div>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
                {stagedFiles.length > 7 && (
                  <div
                    aria-hidden="true"
                    className="pointer-events-none absolute inset-x-0 bottom-0 h-10 bg-gradient-to-t from-[#0A1424] via-[#0A1424]/85 to-transparent"
                  />
                )}
              </div>
            )}

            {/* Calm Idle Pipeline Footer (Ocean Teal reserved strictly for active batch run!) */}
            <div className="shrink-0 border-t border-white/10 bg-[var(--color-bg-page)]/85 px-4 py-2 flex items-center justify-between gap-3 text-xs flex-wrap">
              <div className="flex items-center gap-1.5 flex-wrap text-slate-400">
                <span className="font-semibold text-slate-300 mr-0.5">Pipeline:</span>
                <span className={isJobRunning && activeJob?.stage?.includes("ruler") ? "text-[var(--color-accent-text)] font-medium" : ""}>
                  Ruler Calibration
                </span>
                <ArrowRight className="h-3 w-3 text-slate-500" strokeWidth={1.5} />
                <span className={isJobRunning && activeJob?.stage?.includes("seg") ? "text-[var(--color-accent-text)] font-medium" : ""}>
                  {segModel === "birefnet" ? "BiRefNet Mask" : "ISNet Mask"}
                </span>
                <ArrowRight className="h-3 w-3 text-slate-500" strokeWidth={1.5} />
                <span>Planar Area cm²</span>
                <ArrowRight className="h-3 w-3 text-slate-500" strokeWidth={1.5} />
                <span className={isJobRunning && activeJob?.stage?.includes("reid") ? "text-[var(--color-accent-text)] font-medium" : ""}>
                  {effectiveReid === "manual"
                    ? "Baseline Enrollment"
                    : "Offline Re-ID Auto-Match"}
                </span>
              </div>

              {stagedFiles.length > 0 && (
                <span className="text-xs font-medium tabular-nums text-[var(--color-text-secondary)] whitespace-nowrap">
                  {stagedFiles.length > 7
                    ? `${stagedFiles.length} staged · scroll ↓`
                    : `${stagedFiles.length} photo${stagedFiles.length === 1 ? "" : "s"}`}
                </span>
              )}
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
}
