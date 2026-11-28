import { useEffect, useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  GitCompareArrows,
  Layers,
  Loader2,
  RefreshCw,
  Sparkles,
} from "lucide-react";
import type {
  MatchAssignmentPayload,
  MatchProposal,
  MeasurementSummary,
} from "../lib/types";
import {
  confirmSessionMatches,
  getSessionMatches,
  listMeasurements,
  listNurserySlots,
  runAutoMatch,
} from "../lib/api";
import { formatDateShort, formatEngineName, formatMs } from "../lib/format";
import {
  MatchCard,
  type LocalMatchResolution,
} from "../components/reid/MatchCard";
import { Button } from "../components/ui/Button";
import { Card } from "../components/ui/Card";
import { Select } from "../components/ui/Select";
import { Switch } from "../components/ui/Switch";
import type { ToastTone } from "../components/ui/Toast";

export interface MatchReviewViewProps {
  nurseryId: number | null;
  activeSessionId: number | null;
  onSelectSession: (sessionId: number) => void;
  onConfirmed: (sessionId: number) => void;
  onGoToImport: () => void;
  onToast: (tone: ToastTone, title: string, description?: string) => void;
}

type MatchFilter = "all" | "needs_check" | "possible_new" | "high";

export function MatchReviewView({
  nurseryId,
  activeSessionId,
  onSelectSession,
  onConfirmed,
  onGoToImport,
  onToast,
}: MatchReviewViewProps) {
  const queryClient = useQueryClient();
  const [filter, setFilter] = useState<MatchFilter>("all");
  const [maskedMode, setMaskedMode] = useState(true);
  const [resolutions, setResolutions] = useState<Record<number, LocalMatchResolution>>({});
  const [approvedIds, setApprovedIds] = useState<Set<number>>(new Set());

  // Discover available sessions from measurements
  const measurementsQuery = useQuery({
    queryKey: ["measurements", nurseryId],
    queryFn: () => listMeasurements({ nursery_id: nurseryId ?? undefined }),
  });

  const sessions = useMemo(() => {
    const map = new Map<number, { sessionId: number; diveDate: string; count: number }>();
    const list: MeasurementSummary[] = measurementsQuery.data ?? [];
    for (const m of list) {
      const existing = map.get(m.session_id);
      if (existing) {
        existing.count += 1;
      } else {
        map.set(m.session_id, {
          sessionId: m.session_id,
          diveDate: m.dive_date,
          count: 1,
        });
      }
    }
    return Array.from(map.values()).sort((a, b) => b.sessionId - a.sessionId);
  }, [measurementsQuery.data]);

  const effectiveSessionId = activeSessionId ?? sessions[0]?.sessionId ?? null;

  useEffect(() => {
    if (effectiveSessionId != null && activeSessionId !== effectiveSessionId) {
      onSelectSession(effectiveSessionId);
    }
  }, [effectiveSessionId, activeSessionId, onSelectSession]);

  const matchesQuery = useQuery({
    queryKey: ["session-matches", effectiveSessionId],
    queryFn: () => getSessionMatches(effectiveSessionId!),
    enabled: effectiveSessionId != null,
  });

  const effectiveNurseryId = matchesQuery.data?.nursery_id ?? nurseryId;

  const slotsQuery = useQuery({
    queryKey: ["nursery-slots", effectiveNurseryId],
    queryFn: () => listNurserySlots(effectiveNurseryId!),
    enabled: effectiveNurseryId != null,
  });

  // Initialize local resolutions from backend proposals
  useEffect(() => {
    const proposals = matchesQuery.data?.proposals;
    if (!proposals) return;
    const next: Record<number, LocalMatchResolution> = {};
    const initialApproved = new Set<number>();
    for (const p of proposals) {
      if (p.confirmed_slot_id != null && p.suggested_slot_code) {
        next[p.measurement_id] = {
          action: "match",
          slotId: p.confirmed_slot_id,
          slotCode: p.suggested_slot_code,
        };
        initialApproved.add(p.measurement_id);
      } else if (!p.is_possible_new && p.suggested_slot_id != null && p.suggested_slot_code) {
        next[p.measurement_id] = {
          action: "match",
          slotId: p.suggested_slot_id,
          slotCode: p.suggested_slot_code,
        };
      }
    }
    setResolutions(next);
    setApprovedIds(initialApproved);
  }, [matchesQuery.data]);

  const autoMatchMutation = useMutation({
    mutationFn: () => runAutoMatch(effectiveSessionId!, "winner_lite_89mb"),
    onSuccess: (res) => {
      queryClient.setQueryData(["session-matches", effectiveSessionId], res);
      onToast(
        "success",
        "Offline Re-ID Auto-Match complete",
        `${res.summary.high_confidence} high confidence · ${res.summary.needs_check} needs check · ${res.summary.possible_new} possible new.`
      );
    },
    onError: (err) => {
      onToast("danger", "Auto-match failed", err instanceof Error ? err.message : String(err));
    },
  });

  const confirmMutation = useMutation({
    mutationFn: async () => {
      if (effectiveSessionId == null || !matchesQuery.data) {
        throw new Error("No active session selected.");
      }
      const assignments: MatchAssignmentPayload[] = [];
      for (const p of matchesQuery.data.proposals) {
        const res = resolutions[p.measurement_id];
        if (!res) {
          if (p.suggested_slot_id != null) {
            assignments.push({
              measurement_id: p.measurement_id,
              action: "match",
              slot_id: p.suggested_slot_id,
            });
          }
          continue;
        }
        if (res.action === "match") {
          assignments.push({
            measurement_id: p.measurement_id,
            action: "match",
            slot_id: res.slotId,
          });
        } else if (res.action === "new_coral") {
          assignments.push({
            measurement_id: p.measurement_id,
            action: "new_coral",
            new_slot_code: res.newSlotCode,
            species: res.species,
          });
        } else if (res.action === "replant") {
          assignments.push({
            measurement_id: p.measurement_id,
            action: "replant",
            slot_id: res.slotId,
            species: res.species,
          });
        }
      }
      return confirmSessionMatches(effectiveSessionId, assignments, true);
    },
    onSuccess: (res) => {
      queryClient.invalidateQueries({ queryKey: ["nurseries"] });
      queryClient.invalidateQueries({ queryKey: ["nursery-slots"] });
      queryClient.invalidateQueries({ queryKey: ["measurements"] });
      queryClient.invalidateQueries({ queryKey: ["session-matches", effectiveSessionId] });
      onToast(
        "success",
        `Confirmed ${res.confirmed_count} coral match${res.confirmed_count === 1 ? "" : "es"}`,
        res.retrained
          ? `Per-nursery CosineMetricHead retrained offline in ${formatMs(res.retrain_ms)}.`
          : "Opening Review Workbench…"
      );
      if (effectiveSessionId != null) {
        onConfirmed(effectiveSessionId);
      }
    },
    onError: (err) => {
      onToast("danger", "Could not confirm matches", err instanceof Error ? err.message : String(err));
    },
  });

  const proposals: MatchProposal[] = matchesQuery.data?.proposals ?? [];
  const allSlots = slotsQuery.data ?? [];

  // Map slotId -> owner measurement for instant 1:1 conflict detection
  const slotOwnerMap = useMemo(() => {
    const map = new Map<number, { measurementId: number; filename: string; index: number }>();
    proposals.forEach((p, idx) => {
      const r = resolutions[p.measurement_id];
      if (r && (r.action === "match" || r.action === "replant")) {
        map.set(r.slotId, {
          measurementId: p.measurement_id,
          filename: p.filename,
          index: idx,
        });
      }
    });
    return map;
  }, [proposals, resolutions]);

  const counts = useMemo(() => {
    const high = proposals.filter((p) => !p.is_possible_new && p.confidence_tier === "high").length;
    const possibleNew = proposals.filter((p) => p.is_possible_new).length;
    const needsCheck = proposals.filter((p) => !p.is_possible_new && p.confidence_tier !== "high").length;
    return {
      all: proposals.length,
      high,
      needsCheck,
      possibleNew,
    };
  }, [proposals]);

  const filteredProposals = useMemo(() => {
    const sortRank = (p: MatchProposal) => {
      if (p.is_possible_new) return 2;
      if (p.confidence_tier === "high" || p.confidence >= 0.88) return 0;
      return 1;
    };
    const naturalSorted = [...proposals].sort((a, b) => {
      const ra = sortRank(a);
      const rb = sortRank(b);
      if (ra !== rb) return ra - rb;
      return b.confidence - a.confidence;
    });

    switch (filter) {
      case "high":
        return naturalSorted.filter((p) => !p.is_possible_new && p.confidence_tier === "high");
      case "possible_new":
        return naturalSorted.filter((p) => p.is_possible_new);
      case "needs_check":
        return naturalSorted.filter((p) => !p.is_possible_new && p.confidence_tier !== "high");
      case "all":
      default:
        return naturalSorted;
    }
  }, [proposals, filter]);

  const handleAcceptAllHighConfidence = () => {
    let accepted = 0;
    const newlyApproved: number[] = [];
    setResolutions((prev) => {
      const next = { ...prev };
      for (const p of proposals) {
        if (!p.is_possible_new && (p.confidence_tier === "high" || p.confidence >= 0.88) && p.suggested_slot_id != null && p.suggested_slot_code) {
          next[p.measurement_id] = {
            action: "match",
            slotId: p.suggested_slot_id,
            slotCode: p.suggested_slot_code,
          };
          newlyApproved.push(p.measurement_id);
          accepted += 1;
        }
      }
      return next;
    });
    setApprovedIds((prev) => {
      const next = new Set(prev);
      for (const id of newlyApproved) next.add(id);
      return next;
    });
    onToast(
      "success",
      `Verified ${accepted} high-confidence match${accepted === 1 ? "" : "es"}`,
      "Review any remaining items, then click Confirm & Retrain."
    );
  };

  const handleToggleApprove = (measurementId: number) => {
    setApprovedIds((prev) => {
      const next = new Set(prev);
      if (next.has(measurementId)) next.delete(measurementId);
      else next.add(measurementId);
      return next;
    });
  };

  const handleSwapWithOwner = (
    requesterMeasurementId: number,
    targetSlotId: number,
    targetSlotCode: string,
    ownerMeasurementId: number
  ) => {
    setResolutions((prev) => {
      const next = { ...prev };
      const requesterPrev = prev[requesterMeasurementId];
      next[requesterMeasurementId] = {
        action: "match",
        slotId: targetSlotId,
        slotCode: targetSlotCode,
      };
      if (requesterPrev && requesterPrev.action === "match") {
        next[ownerMeasurementId] = {
          action: "match",
          slotId: requesterPrev.slotId,
          slotCode: requesterPrev.slotCode,
        };
      } else {
        // Assign owner its next-best available candidate if requester had none
        const ownerProposal = proposals.find((p) => p.measurement_id === ownerMeasurementId);
        const fallback = ownerProposal?.candidates.find((c) => c.slot_id !== targetSlotId);
        if (fallback) {
          next[ownerMeasurementId] = {
            action: "match",
            slotId: fallback.slot_id,
            slotCode: fallback.slot_code,
          };
        } else {
          delete next[ownerMeasurementId];
        }
      }
      return next;
    });
    onToast("info", `Swapped ${targetSlotCode} 1:1`, "Both coral assignments updated cleanly.");
  };

  const resolvedCount = useMemo(
    () => Object.keys(resolutions).length,
    [resolutions]
  );

  if (effectiveSessionId == null) {
    return (
      <div className="mx-auto max-w-3xl px-4 py-16 text-center animate-enter-soft">
        <Card padding="lg" className="space-y-4">
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]">
            <GitCompareArrows className="h-6 w-6" strokeWidth={1.75} />
          </div>
          <h1 className="text-xl font-semibold text-[var(--color-text-primary)]">
            No Dive Sessions Ready for Re-ID Review
          </h1>
          <p className="text-sm text-[var(--color-text-secondary)] max-w-md mx-auto">
            Import a dive batch into an existing nursery to automatically match unlabeled coral photos offline using DINOv2 + Hungarian 1:1 matching.
          </p>
          <div className="pt-1">
            <Button variant="primary" onClick={onGoToImport}>
              Go to Batch Import
            </Button>
          </div>
        </Card>
      </div>
    );
  }

  return (
    <div className="h-[calc(100vh-64px)] flex flex-col overflow-hidden animate-enter-soft">
      {/* Compact 2-Row Header — shrink-0 outside scroll viewport */}
      <div className="shrink-0 mx-auto w-full max-w-[1560px] px-4 lg:px-6 pt-2.5">
        <Card padding="none" className="rounded-2xl px-3.5 py-2.5 flex flex-col gap-2">
          <div className="flex items-center justify-between gap-2.5 flex-wrap">
            <div className="flex items-center gap-2.5 flex-wrap min-w-0">
              <h1 className="text-base font-semibold tracking-[-0.015em] text-[var(--color-text-primary)] whitespace-nowrap">
                {matchesQuery.data
                  ? `${formatDateShort(matchesQuery.data.dive_date)} Dive`
                  : "Offline Coral Re-ID"}
              </h1>
              <span className="text-xs text-[var(--color-text-muted)] hidden md:inline whitespace-nowrap">
                {formatEngineName(matchesQuery.data?.reid_engine)} · Hungarian 1:1
              </span>

              {sessions.length > 0 && (
                <Select
                  aria-label="Select dive session"
                  value={effectiveSessionId}
                  onChange={(e) => onSelectSession(Number(e.target.value))}
                  wrapperClassName="min-w-[205px]"
                  className="rounded-lg px-2.5 py-1 text-base sm:text-xs font-medium tabular-nums"
                >
                  {sessions.map((s) => (
                    <option key={s.sessionId} value={s.sessionId}>
                      Session #{s.sessionId} · {s.diveDate} ({s.count} photos)
                    </option>
                  ))}
                </Select>
              )}
            </div>

            {/* Right Actions: Single Global Masked Toggle + Calm Neutral Accept All + SINGLE filled Ocean Teal Confirm & Retrain CTA */}
            <div className="flex items-center gap-2 flex-wrap">
              <div className="inline-flex items-center gap-1.5 rounded-lg bg-white/[0.03] border border-white/10 px-2.5 min-h-9">
                <span className="text-xs font-medium text-[var(--color-text-secondary)]">
                  Masked
                </span>
                <Switch
                  size="sm"
                  tone="calm"
                  checked={maskedMode}
                  onChange={setMaskedMode}
                  label="Show masked coral cutouts across all cards"
                />
                <span className="text-xs font-medium text-slate-300 w-5">
                  {maskedMode ? "On" : "Off"}
                </span>
              </div>

              <Button
                size="sm"
                variant="ghost"
                onClick={() => autoMatchMutation.mutate()}
                disabled={autoMatchMutation.isPending}
                leadingIcon={
                  autoMatchMutation.isPending ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={2} />
                  ) : (
                    <RefreshCw className="h-3.5 w-3.5" strokeWidth={1.75} />
                  )
                }
              >
                Re-run Match
              </Button>

              <Button
                size="sm"
                variant="secondary"
                disabled={counts.high === 0}
                onClick={handleAcceptAllHighConfidence}
                className="min-h-9 px-3.5 !border-white/15 !bg-white/[0.03] !text-slate-200 hover:!bg-white/[0.07]"
                leadingIcon={<CheckCircle2 className="h-4 w-4 text-emerald-400" strokeWidth={1.75} />}
              >
                Accept All High Confidence ({counts.high})
              </Button>

              <Button
                size="sm"
                variant="primary"
                disabled={proposals.length === 0 || confirmMutation.isPending}
                onClick={() => confirmMutation.mutate()}
                className="min-h-9 px-3.5"
                leadingIcon={
                  confirmMutation.isPending ? (
                    <Loader2 className="h-4 w-4 animate-spin" strokeWidth={2} />
                  ) : (
                    <Cpu className="h-4 w-4" strokeWidth={2} />
                  )
                }
              >
                {confirmMutation.isPending
                  ? "Confirming & Retraining…"
                  : "Confirm & Retrain (<3s CPU)"}
              </Button>
            </div>
          </div>

          {/* Row 2: Interactive Filter Pills ONLY on left + High-Contrast Verification Progress Meter on right */}
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <div className="flex items-center gap-1.5 flex-wrap">
              {[
                {
                  id: "all" as MatchFilter,
                  label: `All (${counts.all})`,
                  icon: <Layers className="h-3.5 w-3.5" strokeWidth={1.75} />,
                  activeClass:
                    "bg-[var(--color-bg-hover)] border-[var(--color-border-strong)] text-[var(--color-text-primary)]",
                },
                {
                  id: "needs_check" as MatchFilter,
                  label: `Needs Check (${counts.needsCheck})`,
                  icon: <AlertTriangle className="h-3.5 w-3.5 text-amber-300" strokeWidth={1.75} />,
                  activeClass:
                    "bg-amber-500/15 border-amber-400/35 text-amber-300",
                },
                {
                  id: "possible_new" as MatchFilter,
                  label: `Possible New Coral (${counts.possibleNew})`,
                  icon: <Sparkles className="h-3.5 w-3.5 text-rose-300" strokeWidth={1.75} />,
                  activeClass:
                    "bg-rose-500/15 border-rose-400/35 text-rose-300",
                },
                {
                  id: "high" as MatchFilter,
                  label: `High Confidence (${counts.high})`,
                  icon: <CheckCircle2 className="h-3.5 w-3.5 text-emerald-300" strokeWidth={1.75} />,
                  activeClass:
                    "bg-emerald-500/15 border-emerald-400/35 text-emerald-300",
                },
              ].map((pill) => {
                const active = filter === pill.id;
                return (
                  <button
                    key={pill.id}
                    type="button"
                    onClick={() => setFilter(pill.id)}
                    className={[
                      "tap-clean inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold tabular-nums border cursor-pointer",
                      "transition-[background-color,border-color,color,transform] duration-150 active:scale-[0.96]",
                      active
                        ? pill.activeClass
                        : "bg-[var(--color-bg-elevated)]/75 border-[var(--color-border-subtle)] text-[var(--color-text-secondary)] hover:border-[var(--color-border-strong)] hover:text-[var(--color-text-primary)]",
                    ].join(" ")}
                  >
                    {pill.icon}
                    <span>{pill.label}</span>
                  </button>
                );
              })}
            </div>

            <div className="inline-flex items-center gap-2 px-2.5 py-1 rounded-lg bg-white/5 border border-white/10 text-xs tabular-nums whitespace-nowrap">
              <span className="font-medium text-[var(--color-text-primary)]">
                {approvedIds.size}/{proposals.length} verified
              </span>
              <span
                aria-label="Verification progress"
                title={`${approvedIds.size} of ${proposals.length} matches verified`}
                className="w-12 h-2 rounded-full bg-slate-800 border border-white/15 overflow-hidden inline-flex"
              >
                <span
                  className="h-full rounded-full bg-emerald-400 transition-[width] duration-200"
                  style={{
                    width: `${proposals.length > 0 ? Math.round((approvedIds.size / proposals.length) * 100) : 0}%`,
                  }}
                />
              </span>
              <span className="text-[var(--color-text-muted)]">·</span>
              <span className="text-[var(--color-text-secondary)]">
                {resolvedCount}/{proposals.length} auto-assigned
              </span>
            </div>
          </div>
        </Card>
      </div>

      {/* Proposals 2-Column Bounded Scroll Area — cleanly separated from bottom status bar */}
      {matchesQuery.isLoading ? (
        <div className="flex-1 min-h-0 overflow-y-auto mx-auto w-full max-w-[1560px] px-4 lg:px-6 pt-3 pb-6">
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
            {[1, 2, 3, 4].map((i) => (
              <div
                key={i}
                className="surface-card h-80 rounded-2xl animate-pulse"
              />
            ))}
          </div>
        </div>
      ) : proposals.length === 0 ? (
        <div className="flex-1 min-h-0 overflow-y-auto mx-auto w-full max-w-[1560px] px-4 lg:px-6 pt-3 pb-6">
          <Card padding="lg" className="text-center space-y-3 py-12">
            <p className="text-sm font-medium text-[var(--color-text-primary)]">
              No Re-ID proposals computed for Session #{effectiveSessionId} yet.
            </p>
            <p className="text-xs text-[var(--color-text-muted)] max-w-md mx-auto">
              Click below to run Offline Winner-Lite 89 MB auto-matching against your nursery gallery.
            </p>
            <div>
              <Button
                variant="secondary"
                onClick={() => autoMatchMutation.mutate()}
                disabled={autoMatchMutation.isPending}
                leadingIcon={
                  autoMatchMutation.isPending ? (
                    <Loader2 className="h-4 w-4 animate-spin" strokeWidth={2} />
                  ) : (
                    <GitCompareArrows className="h-4 w-4 text-[var(--color-accent-text)]" strokeWidth={1.75} />
                  )
                }
              >
                Run Offline Auto-Match Now
              </Button>
            </div>
          </Card>
        </div>
      ) : (
        <>
          <div className="relative flex-1 min-h-0 overflow-hidden">
            <div
              className="h-full overflow-y-auto overscroll-contain"
              style={{
                maskImage: "linear-gradient(to bottom, #000 calc(100% - 36px), transparent 100%)",
                WebkitMaskImage:
                  "linear-gradient(to bottom, #000 calc(100% - 36px), transparent 100%)",
              }}
            >
              <div className="mx-auto w-full max-w-[1560px] px-4 lg:px-6 pt-2 pb-12">
                <div className="grid grid-cols-1 xl:grid-cols-2 gap-2.5">
                  {filteredProposals.map((proposal) => (
                    <MatchCard
                      key={proposal.measurement_id}
                      proposal={proposal}
                      diveDate={matchesQuery.data?.dive_date || ""}
                      maskedMode={maskedMode}
                      resolution={resolutions[proposal.measurement_id] || null}
                      isApproved={approvedIds.has(proposal.measurement_id)}
                      onToggleApprove={() => handleToggleApprove(proposal.measurement_id)}
                      allSlots={allSlots}
                      slotOwnerMap={slotOwnerMap}
                      onSelectCandidate={(slotId, slotCode) =>
                        setResolutions((prev) => ({
                          ...prev,
                          [proposal.measurement_id]: { action: "match", slotId, slotCode },
                        }))
                      }
                      onSwapWithOwner={(slotId, slotCode, ownerMeasurementId) =>
                        handleSwapWithOwner(
                          proposal.measurement_id,
                          slotId,
                          slotCode,
                          ownerMeasurementId
                        )
                      }
                      onSetNewCoral={(newSlotCode, species) =>
                        setResolutions((prev) => ({
                          ...prev,
                          [proposal.measurement_id]: {
                            action: "new_coral",
                            newSlotCode,
                            species,
                          },
                        }))
                      }
                      onSetReplant={(slotId, slotCode, species) =>
                        setResolutions((prev) => ({
                          ...prev,
                          [proposal.measurement_id]: {
                            action: "replant",
                            slotId,
                            slotCode,
                            species,
                          },
                        }))
                      }
                    />
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* Bottom Status Bar OUTSIDE scroll area — holds count, centered threshold legend, and interaction hint */}
          <div className="shrink-0 border-t border-white/10 bg-[var(--color-bg-surface)]/95">
            <div className="mx-auto max-w-[1560px] px-4 lg:px-6 py-2 flex items-center justify-between gap-3 text-xs text-[var(--color-text-secondary)]">
              <span className="tabular-nums whitespace-nowrap">
                Showing {filteredProposals.length} photo{filteredProposals.length === 1 ? "" : "s"} · {resolvedCount} auto-matched · {counts.possibleNew} open-set
              </span>

              <span
                aria-label="Confidence tier thresholds"
                className="hidden lg:inline-flex items-center gap-1.5 text-xs tabular-nums text-[var(--color-text-muted)] whitespace-nowrap"
              >
                <span className="text-[var(--color-accent-text)] font-medium">✓ High ≥88%</span>
                <span>·</span>
                <span className="text-amber-300 font-medium">⚠ Check 70–87%</span>
                <span>·</span>
                <span className="text-rose-300 font-medium">⊘ Low 50–69%</span>
                <span>·</span>
                <span className="text-slate-300 font-medium">✦ Open-Set &lt;50%</span>
              </span>

              <span className="text-[var(--color-text-muted)] hidden sm:inline whitespace-nowrap">
                Click any Top-3 candidate to assign or swap 1:1
              </span>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
