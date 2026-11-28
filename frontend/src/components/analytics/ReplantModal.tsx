import React, { useEffect, useMemo, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, ChevronDown, GitBranch, Loader2, Sprout, X } from "lucide-react";
import type { CoralSlot, SurvivalMatrixItem } from "../../lib/types";
import { replantSlot } from "../../lib/api";
import { todayIso } from "../../lib/format";
import { Button } from "../ui/Button";

export interface ReplantModalProps {
  open: boolean;
  onClose: () => void;
  slots: CoralSlot[];
  survivalMatrix: SurvivalMatrixItem[];
  preselectedSlotId?: number | null;
  onSuccess: (created: CoralSlot) => void;
  onError: (message: string) => void;
}

interface SlotOption {
  slotId: number;
  slotCode: string;
  structureName: string;
  replantCycle: number;
  species: string;
  status: string;
}

export function ReplantModal({
  open,
  onClose,
  slots,
  survivalMatrix,
  preselectedSlotId,
  onSuccess,
  onError,
}: ReplantModalProps) {
  const queryClient = useQueryClient();

  const slotOptions = useMemo<SlotOption[]>(() => {
    if (slots.length > 0) {
      return slots
        .filter((s) => s.status !== "replanted")
        .map((s) => ({
          slotId: s.id,
          slotCode: s.slot_code,
          structureName: s.structure_name,
          replantCycle: s.replant_cycle,
          species: s.species || "Acropora sp.",
          status: s.status,
        }))
        .sort((a, b) => a.slotCode.localeCompare(b.slotCode, undefined, { numeric: true }));
    }
    return survivalMatrix
      .filter((m) => m.status !== "replanted")
      .map((m) => ({
        slotId: m.slot_id,
        slotCode: m.slot_code,
        structureName: m.structure_name,
        replantCycle: m.replant_cycle,
        species: "Acropora sp.",
        status: m.status,
      }))
      .sort((a, b) => a.slotCode.localeCompare(b.slotCode, undefined, { numeric: true }));
  }, [slots, survivalMatrix]);

  const [selectedSlotId, setSelectedSlotId] = useState<number | "">("");
  const [species, setSpecies] = useState("Acropora sp.");
  const [replantDate, setReplantDate] = useState(todayIso());
  const [notes, setNotes] = useState("");

  useEffect(() => {
    if (!open) return;
    const initial =
      (preselectedSlotId != null && slotOptions.find((o) => o.slotId === preselectedSlotId)) ||
      slotOptions[0];
    if (initial) {
      setSelectedSlotId(initial.slotId);
      setSpecies(initial.species || "Acropora sp.");
    } else {
      setSelectedSlotId("");
    }
    setReplantDate(todayIso());
    setNotes("");
  }, [open, preselectedSlotId, slotOptions]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  const selectedOption = useMemo(
    () => slotOptions.find((o) => o.slotId === selectedSlotId) ?? null,
    [slotOptions, selectedSlotId]
  );

  const mutation = useMutation({
    mutationFn: () => {
      if (selectedSlotId === "") {
        throw new Error("Select a coral slot to replant.");
      }
      return replantSlot(selectedSlotId, {
        species: species.trim() || "Acropora sp.",
        replant_date: replantDate || undefined,
        notes: notes.trim() || undefined,
      });
    },
    onSuccess: (created) => {
      void queryClient.invalidateQueries({ queryKey: ["analytics-overview"] });
      void queryClient.invalidateQueries({ queryKey: ["dive-brief"] });
      void queryClient.invalidateQueries({ queryKey: ["nursery-slots"] });
      void queryClient.invalidateQueries({ queryKey: ["nurseries"] });
      void queryClient.invalidateQueries({ queryKey: ["measurements"] });
      void queryClient.invalidateQueries({ queryKey: ["export-preview"] });
      onSuccess(created);
      onClose();
    },
    onError: (err) => {
      onError(err instanceof Error ? err.message : String(err));
    },
  });

  if (!open) return null;

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    mutation.mutate();
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-[var(--color-bg-canvas)]/75 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-labelledby="replant-modal-title"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget && !mutation.isPending) {
          onClose();
        }
      }}
    >
      <div className="surface-popover animate-enter-soft w-full max-w-lg rounded-2xl overflow-hidden max-h-[90vh] flex flex-col overscroll-contain">
        {/* Header */}
        <div className="flex items-center justify-between gap-3 px-5 py-4 border-b border-[var(--color-border-subtle)]">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)] shrink-0">
              <Sprout className="h-4 w-4" strokeWidth={1.75} />
            </div>
            <div className="min-w-0">
              <h3
                id="replant-modal-title"
                className="text-base font-semibold text-[var(--color-text-primary)] leading-tight"
              >
                Record Coral Slot Replant
              </h3>
              <p className="text-xs text-[var(--color-text-muted)] mt-0.5">
                Start a new longitudinal cycle while preserving prior history
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            disabled={mutation.isPending}
            aria-label="Close modal"
            className="tap-clean rounded-lg p-2 text-[var(--color-text-muted)] hover:text-[var(--color-text-primary)] hover:bg-[var(--color-bg-hover)] transition-colors duration-150 cursor-pointer"
          >
            <X className="h-4 w-4" strokeWidth={1.75} />
          </button>
        </div>

        {/* Form Body */}
        <form onSubmit={handleSubmit} className="p-5 space-y-4 overflow-y-auto overscroll-contain">
          {/* Slot selector */}
          <div className="space-y-1.5">
            <label
              htmlFor="replant-slot-select"
              className="block text-xs font-semibold uppercase tracking-[0.05em] text-[var(--color-text-muted)]"
            >
              Nursery Slot
            </label>
            <div className="relative">
              <select
                id="replant-slot-select"
                value={selectedSlotId}
                onChange={(e) => {
                  const nextId = Number(e.target.value);
                  setSelectedSlotId(nextId);
                  const opt = slotOptions.find((o) => o.slotId === nextId);
                  if (opt?.species) setSpecies(opt.species);
                }}
                className="field-input appearance-none w-full rounded-lg pl-3 pr-9 py-2.5 text-base sm:text-sm min-h-10 tabular-nums cursor-pointer"
                required
              >
                {slotOptions.map((opt) => (
                  <option key={opt.slotId} value={opt.slotId}>
                    {opt.slotCode} ({opt.structureName}) — Cycle #{opt.replantCycle} → #{opt.replantCycle + 1}
                  </option>
                ))}
              </select>
              <ChevronDown
                strokeWidth={1.5}
                className="pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2 h-4 w-4 text-[var(--color-text-secondary)]"
              />
            </div>
          </div>

          {selectedOption && (
            <div className="surface-elevated rounded-xl p-3 flex items-start gap-2.5 text-xs text-[var(--color-text-secondary)]">
              <GitBranch
                className="h-4 w-4 text-[var(--color-accent-text)] shrink-0 mt-0.5"
                strokeWidth={1.75}
              />
              <p className="leading-relaxed tabular-nums">
                Slot <strong className="text-[var(--color-text-primary)]">{selectedOption.slotCode}#{selectedOption.replantCycle}</strong> will be archived as{" "}
                <strong className="text-[var(--color-text-primary)]">replanted</strong> with all historical measurements intact. New photos will track under{" "}
                <strong className="text-[var(--color-accent-text)]">{selectedOption.slotCode}#{selectedOption.replantCycle + 1}</strong>.
              </p>
            </div>
          )}

          {/* Species + Replant Date */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
            <div className="space-y-1.5">
              <label
                htmlFor="replant-species-input"
                className="block text-xs font-semibold uppercase tracking-[0.05em] text-[var(--color-text-muted)]"
              >
                New Fragment Species
              </label>
              <input
                id="replant-species-input"
                type="text"
                value={species}
                onChange={(e) => setSpecies(e.target.value)}
                placeholder="e.g., Acropora millepora"
                className="field-input w-full rounded-lg px-3 py-2 text-base sm:text-sm min-h-10"
                required
              />
            </div>

            <div className="space-y-1.5">
              <label
                htmlFor="replant-date-input"
                className="block text-xs font-semibold uppercase tracking-[0.05em] text-[var(--color-text-muted)]"
              >
                Replant Date
              </label>
              <input
                id="replant-date-input"
                type="date"
                value={replantDate}
                onChange={(e) => setReplantDate(e.target.value)}
                className="field-input w-full rounded-lg px-3 py-2 text-base sm:text-sm min-h-10 tabular-nums"
                required
              />
            </div>
          </div>

          {/* Notes */}
          <div className="space-y-1.5">
            <label
              htmlFor="replant-notes-input"
              className="block text-xs font-semibold uppercase tracking-[0.05em] text-[var(--color-text-muted)]"
            >
              Field Notes (Optional)
            </label>
            <textarea
              id="replant-notes-input"
              rows={3}
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="e.g., Outplanted previous fragment to reef crest; replanted fresh Acropora fragment."
              className="field-input w-full rounded-lg px-3 py-2 text-base sm:text-sm resize-none"
            />
          </div>

          {mutation.isError && (
            <div className="rounded-xl bg-[var(--color-status-danger-subtle)] border border-[var(--color-status-danger)]/40 px-3 py-2.5 flex items-start gap-2 text-xs text-[var(--color-status-danger)]">
              <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" strokeWidth={1.75} />
              <span>
                {mutation.error instanceof Error ? mutation.error.message : "Failed to record replant."}
              </span>
            </div>
          )}

          {/* Footer Buttons */}
          <div className="flex items-center justify-end gap-2.5 pt-2 border-t border-[var(--color-border-subtle)]">
            <Button
              variant="secondary"
              size="md"
              onClick={onClose}
              disabled={mutation.isPending}
            >
              Cancel
            </Button>
            <Button
              type="submit"
              variant="primary"
              size="md"
              disabled={mutation.isPending || selectedSlotId === ""}
              leadingIcon={
                mutation.isPending ? (
                  <Loader2 className="h-4 w-4 animate-spin" strokeWidth={1.75} />
                ) : (
                  <Sprout className="h-4 w-4" strokeWidth={1.75} />
                )
              }
            >
              {mutation.isPending ? "Recording Replant…" : "Confirm Replant"}
            </Button>
          </div>
        </form>
      </div>
    </div>
  );
}
