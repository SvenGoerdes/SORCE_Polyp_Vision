import { useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  Check,
  CheckCircle2,
  ChevronDown,
  OctagonAlert,
  Plus,
  RefreshCw,
  Sparkles,
  TrendingDown,
  TrendingUp,
} from "lucide-react";
import type { CoralSlot, MatchProposal } from "../../lib/types";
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
  formatPercent,
} from "../../lib/format";
import { Badge } from "../ui/Badge";
import { Button } from "../ui/Button";
import { Select } from "../ui/Select";

export type LocalMatchResolution =
  | { action: "match"; slotId: number; slotCode: string }
  | { action: "new_coral"; newSlotCode: string; species: string }
  | { action: "replant"; slotId: number; slotCode: string; species: string };

export interface MatchCardProps {
  proposal: MatchProposal;
  diveDate: string;
  maskedMode: boolean;
  resolution: LocalMatchResolution | null;
  isApproved: boolean;
  onToggleApprove: () => void;
  allSlots: CoralSlot[];
  /** Map of slotId -> conflicting measurementId, filename & index (excluding this proposal) */
  slotOwnerMap: Map<number, { measurementId: number; filename: string; index: number }>;
  onSelectCandidate: (slotId: number, slotCode: string) => void;
  onSwapWithOwner: (slotId: number, slotCode: string, ownerMeasurementId: number) => void;
  onSetNewCoral: (newSlotCode: string, species: string) => void;
  onSetReplant: (slotId: number, slotCode: string, species: string) => void;
}

export function MatchCard({
  proposal,
  diveDate,
  maskedMode,
  resolution,
  isApproved,
  onToggleApprove,
  allSlots,
  slotOwnerMap,
  onSelectCandidate,
  onSwapWithOwner,
  onSetNewCoral,
  onSetReplant,
}: MatchCardProps) {
  const [showNewForm, setShowNewForm] = useState(false);
  const [showReplantForm, setShowReplantForm] = useState(false);
  const [newCode, setNewCode] = useState(
    proposal.filename.replace(/\.[^.]+$/, "").split(/[\s_-]+/)[0]?.toUpperCase() || "NEW1"
  );
  const [newSpecies, setNewSpecies] = useState("Acropora sp.");
  const [replantSlotId, setReplantSlotId] = useState<number>(
    proposal.suggested_slot_id || allSlots[0]?.id || 0
  );
  const [replantSpecies, setReplantSpecies] = useState("Acropora sp.");

  // Sort Top-3 candidates strictly descending by confidence score
  const sortedCandidates = useMemo(
    () => [...proposal.candidates].sort((a, b) => b.score - a.score).slice(0, 3),
    [proposal.candidates]
  );

  const topThreeIds = useMemo(
    () => new Set(sortedCandidates.map((c) => c.slot_id)),
    [sortedCandidates]
  );

  const candidateScoreBySlotId = useMemo(() => {
    const map = new Map<number, number>();
    for (const c of proposal.candidates) {
      map.set(c.slot_id, c.score);
    }
    return map;
  }, [proposal.candidates]);

  const { availableOtherSlots, assignedOtherSlots } = useMemo(() => {
    const available: CoralSlot[] = [];
    const assigned: CoralSlot[] = [];
    const others = allSlots.filter((s) => !topThreeIds.has(s.id));
    others.sort((a, b) => {
      const scoreA = candidateScoreBySlotId.get(a.id) ?? -1;
      const scoreB = candidateScoreBySlotId.get(b.id) ?? -1;
      if (scoreA !== scoreB) return scoreB - scoreA;
      return a.slot_code.localeCompare(b.slot_code, undefined, { numeric: true });
    });
    for (const slot of others) {
      const owner = slotOwnerMap.get(slot.id);
      const isTakenByOther = Boolean(owner) && owner?.measurementId !== proposal.measurement_id;
      if (isTakenByOther) {
        assigned.push(slot);
      } else {
        available.push(slot);
      }
    }
    return { availableOtherSlots: available, assignedOtherSlots: assigned };
  }, [allSlots, topThreeIds, candidateScoreBySlotId, slotOwnerMap, proposal.measurement_id]);

  const remainingSlotCount = availableOtherSlots.length + assignedOtherSlots.length;

  const selectedSlotId =
    resolution?.action === "match"
      ? resolution.slotId
      : resolution?.action === "replant"
        ? resolution.slotId
        : null;

  const activeCandidate =
    selectedSlotId != null
      ? proposal.candidates.find((c) => c.slot_id === selectedSlotId) || null
      : null;

  const activeSlotObj =
    selectedSlotId != null ? allSlots.find((s) => s.id === selectedSlotId) || null : null;

  const isLowOpenSet = proposal.is_possible_new && resolution?.action !== "match" && resolution?.action !== "replant";

  const displayedSlotCode =
    resolution?.action === "new_coral"
      ? `${resolution.newSlotCode} (New)`
      : resolution?.action === "replant"
        ? `${resolution.slotCode} (Replant)`
        : resolution?.action === "match"
          ? resolution.slotCode
          : isLowOpenSet
            ? "Unassigned"
            : proposal.suggested_slot_code || "Unassigned";

  const refMeasurementId =
    isLowOpenSet || resolution?.action === "new_coral"
      ? null
      : activeCandidate?.reference_measurement_id ??
        (selectedSlotId === proposal.suggested_slot_id
          ? proposal.reference_measurement_id
          : activeSlotObj?.latest_measurement_id ?? null);

  const refAreaCm2 =
    isLowOpenSet || resolution?.action === "new_coral"
      ? null
      : activeCandidate?.reference_area_cm2 ??
        (selectedSlotId === proposal.suggested_slot_id
          ? proposal.reference_area_cm2
          : activeSlotObj?.latest_area_cm2 ?? null);

  const refDate =
    isLowOpenSet || resolution?.action === "new_coral"
      ? null
      : selectedSlotId === proposal.suggested_slot_id
        ? proposal.reference_date
        : activeSlotObj?.latest_date ?? proposal.reference_date;

  const computedGrowthPct =
    !isLowOpenSet &&
    resolution?.action !== "new_coral" &&
    proposal.new_area_cm2 != null &&
    refAreaCm2 != null &&
    refAreaCm2 > 0
      ? ((proposal.new_area_cm2 - refAreaCm2) / refAreaCm2) * 100
      : !isLowOpenSet && selectedSlotId === proposal.suggested_slot_id
        ? proposal.growth_pct
        : null;

  // Masked ON -> transparent RGBA PNG coral cutout; Masked OFF -> full underwater photo
  const newPhotoSrc = maskedMode
    ? transparentCropUrl(proposal.new_crop_url, proposal.measurement_id) ||
      measurementCropUrl(proposal.measurement_id)
    : apiUrl(proposal.new_image_url || measurementImageUrl(proposal.measurement_id, 640));

  const refPhotoSrc =
    isLowOpenSet || resolution?.action === "new_coral"
      ? null
      : refMeasurementId != null
        ? maskedMode
          ? transparentCropUrl(activeCandidate?.reference_crop_url, refMeasurementId)
          : measurementImageUrl(refMeasurementId, 640)
        : proposal.reference_crop_url && selectedSlotId === proposal.suggested_slot_id
          ? maskedMode
            ? transparentCropUrl(proposal.reference_crop_url)
            : apiUrl(proposal.reference_image_url || proposal.reference_crop_url)
          : null;

  const selectedOtherSlotId =
    resolution?.action === "match" && !topThreeIds.has(resolution.slotId)
      ? String(resolution.slotId)
      : "";

  const isManualOutsideCandidates =
    resolution?.action === "match" &&
    activeCandidate == null &&
    selectedSlotId !== proposal.suggested_slot_id;

  const badgeScore =
    activeCandidate != null ? activeCandidate.score : proposal.confidence;

  // 3-Tier Confidence Badges: >= 88% Ocean Teal (High), 70-87% Amber (Check), < 70% Rose (Low)
  const scorePct = badgeScore <= 1 ? badgeScore * 100 : badgeScore;
  const confTier =
    scorePct >= 88
      ? { tone: "accent" as const, label: "High", icon: <CheckCircle2 className="h-3.5 w-3.5" strokeWidth={2} /> }
      : scorePct >= 70
        ? { tone: "warning" as const, label: "Check", icon: <AlertTriangle className="h-3.5 w-3.5" strokeWidth={2} /> }
        : { tone: "danger" as const, label: "Low", icon: <OctagonAlert className="h-3.5 w-3.5" strokeWidth={2} /> };

  // Plausibility guard: > +100% growth OR > +50% with confidence < 70% gets amber Verify ID warning
  const isImplausibleGrowth =
    computedGrowthPct != null &&
    (computedGrowthPct > 100 || (computedGrowthPct > 50 && scorePct < 70));

  const handleCandidateClick = (slotId: number, slotCode: string) => {
    setShowNewForm(false);
    setShowReplantForm(false);
    const conflict = slotOwnerMap.get(slotId);
    if (conflict && conflict.measurementId !== proposal.measurement_id) {
      onSwapWithOwner(slotId, slotCode, conflict.measurementId);
      return;
    }
    onSelectCandidate(slotId, slotCode);
  };

  return (
    <article className="surface-card-interactive rounded-2xl p-2.5 flex flex-col gap-1.5">
      {/* Card Header: 3-tier Confidence Badge + Filename -> Assigned Coral Slot ID + Approve */}
      <div className="flex items-center justify-between gap-2 flex-wrap pr-0.5">
        <div className="flex items-center gap-2 min-w-0 flex-wrap">
          {resolution?.action === "new_coral" ? (
            <Badge tone="accent" icon={<Sparkles className="h-3.5 w-3.5" strokeWidth={2} />}>
              New Slot
            </Badge>
          ) : resolution?.action === "replant" ? (
            <Badge tone="warning" icon={<RefreshCw className="h-3.5 w-3.5" strokeWidth={2} />}>
              Replant
            </Badge>
          ) : isLowOpenSet ? (
            <Badge tone="danger" icon={<OctagonAlert className="h-3.5 w-3.5" strokeWidth={2} />}>
              {formatPercent(badgeScore, 0)} · Open-Set
            </Badge>
          ) : isManualOutsideCandidates ? (
            <Badge tone="accent" icon={<Check className="h-3.5 w-3.5" strokeWidth={2} />}>
              Manual
            </Badge>
          ) : (
            <Badge tone={confTier.tone} icon={confTier.icon}>
              {formatPercent(badgeScore, 0)} · {confTier.label}
            </Badge>
          )}

          <div className="inline-flex items-center gap-1.5 min-w-0 text-xs">
            <span
              className="text-[var(--color-text-secondary)] truncate max-w-[125px]"
              title={proposal.filename}
            >
              {proposal.filename}
            </span>
            <ArrowRight
              className="h-3.5 w-3.5 text-[var(--color-text-muted)] shrink-0"
              strokeWidth={1.75}
            />
            <span
              className={
                isLowOpenSet && resolution?.action !== "new_coral"
                  ? "font-semibold text-rose-300/90 whitespace-nowrap"
                  : "font-semibold text-[var(--color-accent-text)] whitespace-nowrap"
              }
            >
              {displayedSlotCode}
            </span>
          </div>
        </div>

        {/* Per-Card Explicit Approve Toggle (global Masked toggle lives in toolbar) */}
        <div className="flex items-center shrink-0">
          <button
            type="button"
            aria-pressed={isApproved}
            onClick={onToggleApprove}
            className={[
              "tap-clean inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-medium border cursor-pointer",
              "transition-[background-color,border-color,color,transform] duration-150 active:scale-[0.96]",
              isApproved
                ? "bg-emerald-500/15 border-emerald-400/45 text-emerald-200 font-semibold"
                : "border-white/15 bg-white/[0.04] hover:border-emerald-400/50 text-slate-200",
            ].join(" ")}
          >
            <Check className="h-3.5 w-3.5 shrink-0" strokeWidth={2} />
            <span>{isApproved ? "Approved" : "Approve"}</span>
          </button>
        </div>
      </div>

      {/* Side-by-Side Comparison Frame — crisp h-[112px] wells so Row 3 cleanly peeks through bottom fade */}
      <div className="grid grid-cols-2 gap-2.5">
        {/* Left: New Photo */}
        <div className="flex flex-col gap-0.5">
          <span className="text-xs font-medium text-[var(--color-text-secondary)] truncate">
            New Photo ({formatDateShort(diveDate)})
          </span>
          <div className="relative h-[112px] max-h-[112px] w-full overflow-hidden rounded-xl bg-[radial-gradient(circle_at_50%_48%,rgba(28,62,96,0.34)_0%,rgba(5,12,22,0.98)_78%)] ring-1 ring-inset ring-white/10 flex items-center justify-center">
            <img
              src={newPhotoSrc}
              alt={`New dive photo ${proposal.filename}`}
              loading="lazy"
              className={[
                "h-full w-full object-contain p-1",
                maskedMode ? "brightness-[1.08] contrast-[1.04]" : "",
              ].join(" ")}
            />
          </div>
        </div>

        {/* Right: Matched Reference OR Clean Open-Set Guidance Frame (single canonical New/Replant controls live in card footer) */}
        <div className="flex flex-col gap-0.5">
          <span className="text-xs font-medium text-[var(--color-text-secondary)] truncate">
            {resolution?.action === "new_coral"
              ? "New Fragment Slot"
              : isLowOpenSet || !refPhotoSrc
                ? "No Reference Match"
                : `Matched Reference${refDate ? ` (${formatDateShort(refDate)})` : ""}`}
          </span>
          {refPhotoSrc ? (
            <div className="relative h-[112px] max-h-[112px] w-full overflow-hidden rounded-xl bg-[radial-gradient(circle_at_50%_48%,rgba(28,62,96,0.34)_0%,rgba(5,12,22,0.98)_78%)] ring-1 ring-inset ring-white/10 flex items-center justify-center">
              <img
                src={refPhotoSrc}
                alt={`Reference coral ${displayedSlotCode}`}
                loading="lazy"
                className={[
                  "h-full w-full object-contain p-1",
                  maskedMode ? "brightness-[1.08] contrast-[1.04]" : "",
                ].join(" ")}
              />
            </div>
          ) : (
            <div className="flex h-[112px] max-h-[112px] w-full flex-col items-center justify-center rounded-xl border border-dashed border-[var(--color-border-strong)] bg-[#050C16] p-2.5 text-center gap-1">
              {resolution?.action === "new_coral" ? (
                <>
                  <Badge tone="accent" icon={<Sparkles className="h-3 w-3" strokeWidth={2} />}>
                    Creating Slot {resolution.newSlotCode}
                  </Badge>
                  <span className="text-xs text-[var(--color-text-secondary)]">
                    {resolution.species}
                  </span>
                </>
              ) : (
                <>
                  <span className="block text-xs font-semibold text-[var(--color-text-primary)]">
                    Possible New Coral or Replant
                  </span>
                  <span className="block text-xs text-[var(--color-text-muted)] max-w-[190px] leading-snug">
                    Select a Top-3 candidate below, or use <strong className="text-[var(--color-text-secondary)]">New Slot</strong> / <strong className="text-[var(--color-text-secondary)]">Replant</strong> in the footer.
                  </span>
                </>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Unambiguous 3-Part Stacked Metric Row + Plausibility Guard */}
      <div className="grid grid-cols-[1fr_auto_1fr] items-center gap-2 rounded-xl bg-[var(--color-bg-page)]/70 border border-[var(--color-border-subtle)] px-2.5 py-1">
        <div className="min-w-0 overflow-visible">
          <span className="block text-xs text-[var(--color-text-muted)] truncate">
            Current · {formatDateShort(diveDate)}
          </span>
          <span className="block text-sm font-semibold tabular-nums text-[var(--color-text-primary)] pr-1 overflow-visible">
            {formatAreaCm2(proposal.new_area_cm2, 2)}
          </span>
        </div>

        <div className="flex justify-center">
          {computedGrowthPct != null ? (
            isImplausibleGrowth ? (
              <Badge
                tone="warning"
                icon={<AlertTriangle className="h-3 w-3" strokeWidth={2} />}
                title="Large apparent area jump — verify coral identity or ruler scale"
              >
                {formatGrowthPct(computedGrowthPct)} · Verify ID
              </Badge>
            ) : (
              <Badge
                tone={computedGrowthPct >= 0 ? "success" : "warning"}
                icon={
                  computedGrowthPct >= 0 ? (
                    <TrendingUp className="h-3 w-3" strokeWidth={2} />
                  ) : (
                    <TrendingDown className="h-3 w-3" strokeWidth={2} />
                  )
                }
              >
                {formatGrowthPct(computedGrowthPct)}
              </Badge>
            )
          ) : (
            <Badge tone="neutral">
              {resolution?.action === "new_coral" ? "New Baseline" : "No Prior"}
            </Badge>
          )}
        </div>

        <div className="min-w-0 text-right overflow-visible pr-1">
          <span className="block text-xs text-[var(--color-text-muted)] truncate">
            {resolution?.action === "new_coral"
              ? "Prior · None"
              : isLowOpenSet || refAreaCm2 == null
                ? "Prior · Unmatched"
                : `Prior · ${formatDateShort(refDate)}`}
          </span>
          <span className="block text-sm font-semibold tabular-nums text-[var(--color-text-primary)] overflow-visible">
            {resolution?.action === "new_coral" || isLowOpenSet
              ? "—"
              : formatAreaCm2(refAreaCm2, 2)}
          </span>
        </div>
      </div>

      {/* Top-3 Visual Candidate Mini-Strip (sorted descending) + New/Replant Actions */}
      <div className="flex flex-col gap-2 pt-2 mt-0.5 border-t border-white/10">
        <div className="flex items-center justify-between gap-2 flex-wrap">
          <div className="flex items-center gap-1.5 flex-wrap">
            <span className="text-[0.6875rem] font-medium text-[var(--color-text-muted)]">
              {sortedCandidates.length > 0 ? "Top-3" : "Slot"}
            </span>
            {sortedCandidates.map((cand) => {
              const isSelected =
                resolution?.action === "match" && resolution.slotId === cand.slot_id;
              const conflict = slotOwnerMap.get(cand.slot_id);
              const isTakenByOther =
                Boolean(conflict) && conflict?.measurementId !== proposal.measurement_id;
              const thumbSrc = transparentCropUrl(
                cand.reference_crop_url,
                cand.reference_measurement_id
              );

              return (
                <button
                  key={cand.slot_id}
                  type="button"
                  aria-pressed={isSelected}
                  onClick={() => handleCandidateClick(cand.slot_id, cand.slot_code)}
                  title={
                    isTakenByOther
                      ? `${cand.slot_code} (${formatPercent(cand.score, 0)}) — currently assigned to ${conflict?.filename}; click to swap 1:1`
                      : `Assign ${cand.slot_code} (${formatPercent(cand.score, 0)})`
                  }
                  className={[
                    "tap-clean group relative flex items-center gap-1.5 rounded-lg p-1 pr-2 text-xs cursor-pointer",
                    "transition-[border-color,background-color,transform] duration-150 active:scale-[0.96]",
                    isSelected
                      ? "bg-[#0EB8C5]/12 border border-[#0EB8C5]/50 text-[var(--color-accent-text)] font-semibold"
                      : isTakenByOther
                        ? "bg-[var(--color-bg-elevated)] border border-[var(--color-status-warning)]/50 text-[var(--color-text-secondary)] hover:bg-[var(--color-bg-hover)]"
                        : "bg-[var(--color-bg-elevated)] border border-[var(--color-border-subtle)] text-[var(--color-text-secondary)] hover:border-[var(--color-border-strong)] hover:text-[var(--color-text-primary)]",
                  ].join(" ")}
                >
                  {thumbSrc && (
                    <img
                      src={thumbSrc}
                      alt={cand.slot_code}
                      className="coral-photo-frame h-7 w-7 rounded-md object-contain bg-[radial-gradient(circle_at_50%_48%,rgba(28,62,96,0.34)_0%,rgba(5,12,22,0.98)_78%)] p-0.5 brightness-[1.08] contrast-[1.04] shrink-0"
                    />
                  )}
                  <span className="inline-flex items-center gap-1 tabular-nums whitespace-nowrap">
                    {isSelected && (
                      <Check
                        className="h-3 w-3 text-[var(--color-accent-text)] shrink-0"
                        strokeWidth={2.25}
                        aria-hidden="true"
                      />
                    )}
                    <span>
                      {cand.slot_code}{" "}
                      <span className="opacity-80">{formatPercent(cand.score, 0)}</span>
                    </span>
                  </span>
                </button>
              );
            })}

            {remainingSlotCount > 0 && (
              <div className="relative">
                <select
                  aria-label="Select another coral slot"
                  value={selectedOtherSlotId}
                  onChange={(e) => {
                    const slotId = Number(e.target.value);
                    if (!slotId) return;
                    const slot = allSlots.find((s) => s.id === slotId);
                    if (!slot) return;
                    handleCandidateClick(slot.id, slot.slot_code);
                  }}
                  title="Assign one of the remaining coral slots"
                  className={[
                    "appearance-none h-[38px] max-w-[104px] rounded-lg pl-2.5 pr-6 text-xs cursor-pointer truncate",
                    "transition-[border-color,background-color,color] duration-150 focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--color-accent-solid)]/50",
                    selectedOtherSlotId
                      ? "bg-[#0EB8C5]/12 border border-[#0EB8C5]/50 text-[var(--color-accent-text)] font-semibold"
                      : "bg-[var(--color-bg-elevated)] border border-[var(--color-border-subtle)] text-[var(--color-text-secondary)] hover:border-[var(--color-border-strong)] hover:text-[var(--color-text-primary)]",
                  ].join(" ")}
                >
                  <option value="" disabled>
                    More ({remainingSlotCount})
                  </option>
                  {availableOtherSlots.length > 0 && (
                    <optgroup label="Available">
                      {availableOtherSlots.map((slot) => {
                        const score = candidateScoreBySlotId.get(slot.id);
                        return (
                          <option key={slot.id} value={String(slot.id)}>
                            {slot.slot_code}
                            {score != null ? ` (${formatPercent(score, 0)})` : ""}
                          </option>
                        );
                      })}
                    </optgroup>
                  )}
                  {assignedOtherSlots.length > 0 && (
                    <optgroup label="Assigned (Swap 1:1)">
                      {assignedOtherSlots.map((slot) => {
                        const score = candidateScoreBySlotId.get(slot.id);
                        const owner = slotOwnerMap.get(slot.id);
                        return (
                          <option key={slot.id} value={String(slot.id)}>
                            {slot.slot_code}
                            {score != null ? ` (${formatPercent(score, 0)})` : ""}
                            {owner ? ` · ⇄ ${owner.filename}` : ""}
                          </option>
                        );
                      })}
                    </optgroup>
                  )}
                </select>
                <ChevronDown
                  className={[
                    "pointer-events-none absolute right-2 top-1/2 -translate-y-1/2 h-3.5 w-3.5",
                    selectedOtherSlotId
                      ? "text-[var(--color-accent-text)]"
                      : "text-[var(--color-text-muted)]",
                  ].join(" ")}
                  strokeWidth={1.75}
                  aria-hidden="true"
                />
              </div>
            )}
          </div>

          <div className="flex items-center gap-1.5">
            <Button
              size="sm"
              variant="secondary"
              className="!bg-transparent !border-white/10 !text-[var(--color-text-secondary)] hover:!bg-white/5 hover:!text-[var(--color-text-primary)]"
              onClick={() => {
                setShowNewForm((v) => !v);
                setShowReplantForm(false);
              }}
              leadingIcon={<Plus className="h-3.5 w-3.5" strokeWidth={1.75} />}
            >
              New Slot
            </Button>
            <Button
              size="sm"
              variant="secondary"
              className="!bg-transparent !border-white/10 !text-[var(--color-text-secondary)] hover:!bg-white/5 hover:!text-[var(--color-text-primary)]"
              onClick={() => {
                setShowReplantForm((v) => !v);
                setShowNewForm(false);
              }}
              leadingIcon={<RefreshCw className="h-3.5 w-3.5" strokeWidth={1.75} />}
            >
              Replant
            </Button>
          </div>
        </div>

        {/* Inline + New Coral Slot Form */}
        {showNewForm && (
          <div className="rounded-xl bg-[var(--color-bg-elevated)]/75 border border-[var(--color-border-strong)] p-2.5 flex flex-wrap items-end gap-2 animate-enter-soft">
            <label className="flex flex-col gap-1 text-xs text-[var(--color-text-secondary)]">
              <span>Slot Code</span>
              <input
                type="text"
                value={newCode}
                onChange={(e) => setNewCode(e.target.value)}
                placeholder="e.g. G1"
                className="field-input rounded-lg px-2.5 py-1.5 text-base sm:text-sm w-24"
              />
            </label>
            <label className="flex flex-col gap-1 text-xs text-[var(--color-text-secondary)] flex-1 min-w-[130px]">
              <span>Species</span>
              <input
                type="text"
                value={newSpecies}
                onChange={(e) => setNewSpecies(e.target.value)}
                placeholder="Acropora sp."
                className="field-input rounded-lg px-2.5 py-1.5 text-base sm:text-sm w-full"
              />
            </label>
            <Button
              size="sm"
              variant="secondary"
              onClick={() => {
                const code = newCode.trim();
                if (!code) return;
                onSetNewCoral(code, newSpecies.trim() || "Acropora sp.");
                setShowNewForm(false);
              }}
            >
              Apply
            </Button>
          </div>
        )}

        {/* Inline Replant into Slot Form */}
        {showReplantForm && (
          <div className="rounded-xl bg-[var(--color-bg-elevated)]/75 border border-[var(--color-border-strong)] p-2.5 flex flex-wrap items-end gap-2 animate-enter-soft">
            <label className="flex flex-col gap-1 text-xs text-[var(--color-text-secondary)]">
              <span>Target Slot</span>
              <Select
                value={replantSlotId}
                onChange={(e) => setReplantSlotId(Number(e.target.value))}
                wrapperClassName="min-w-[130px]"
                className="rounded-lg px-2.5 py-1.5 text-base sm:text-sm"
              >
                {allSlots.map((slot) => (
                  <option key={slot.id} value={slot.id}>
                    {slot.slot_code} (Cycle {slot.replant_cycle})
                  </option>
                ))}
              </Select>
            </label>
            <label className="flex flex-col gap-1 text-xs text-[var(--color-text-secondary)] flex-1 min-w-[130px]">
              <span>New Fragment Species</span>
              <input
                type="text"
                value={replantSpecies}
                onChange={(e) => setReplantSpecies(e.target.value)}
                className="field-input rounded-lg px-2.5 py-1.5 text-base sm:text-sm w-full"
              />
            </label>
            <Button
              size="sm"
              variant="secondary"
              onClick={() => {
                const slot = allSlots.find((s) => s.id === replantSlotId);
                if (!slot) return;
                onSetReplant(slot.id, slot.slot_code, replantSpecies.trim() || "Acropora sp.");
                setShowReplantForm(false);
              }}
            >
              Mark Replant
            </Button>
          </div>
        )}
      </div>
    </article>
  );
}
