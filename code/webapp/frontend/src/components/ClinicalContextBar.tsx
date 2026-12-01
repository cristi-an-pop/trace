import React, { useState } from "react";
import {
  Activity,
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  HeartPulse,
  MessageSquarePlus,
  PanelLeftOpen,
  Pill,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import { ClinicalSnapshot, PatientListItem, PatientOverview } from "@/lib/api";
import { formatReadableDate, formatValueDisplay, humanizeClinicalLabel } from "@/lib/clinicalFormat";

export function ClinicalContextBar({
  sidebarOpen,
  onOpenSidebar,
  selectedPatientKey,
  patientMeta,
  overview,
  onInspectEntry,
  onPrefillQuestion,
}: {
  sidebarOpen: boolean;
  onOpenSidebar: () => void;
  selectedPatientKey: string;
  patientMeta?: PatientListItem | null;
  overview: PatientOverview | null;
  onInspectEntry: (patientId: string, entryIndex: number, pointer?: string) => void;
  onPrefillQuestion: (question: string) => void;
}) {
  const [railExpanded, setRailExpanded] = useState(false);

  const snapshot: ClinicalSnapshot | null = overview?.clinical_snapshot || null;
  const patientId = snapshot?.identity.patient_id || patientMeta?.patient_id || selectedPatientKey;
  const displayName = snapshot?.identity.name || patientMeta?.name || selectedPatientKey;
  const age = snapshot?.identity.age;
  const gender = snapshot?.identity.gender;
  const source = snapshot?.identity.source || patientMeta?.source || (patientMeta?.split === "uploaded" ? "Uploaded" : "Synthea");
  const totalResources = snapshot?.identity.total_resources ?? patientMeta?.resources ?? 0;

  const allergies = snapshot?.allergies;
  const allergyItems = allergies?.items || [];
  const rawAllergyCount =
    allergies?.total_count ?? overview?.safety_context.raw_allergy_count ?? patientMeta?.allergies ?? 0;
  const verifiedZeroAllergies = allergies ? allergies.verified_zero : rawAllergyCount === 0;

  const activeCondCount = snapshot?.active_conditions.active_count ?? 0;
  const activeMedCount = snapshot?.active_medications.active_count ?? 0;
  const latestLabsCount = snapshot?.latest_vitals_labs.items.length ?? 0;

  const sourceBadgeClass =
    source === "MIMIC-IV"
      ? "border-blue-500/30 bg-blue-500/10 text-[var(--accent-blue)]"
      : source === "Uploaded"
        ? "border-amber-500/30 bg-amber-500/10 text-[var(--accent-amber)]"
        : "border-[var(--border-subtle)] bg-black/[0.03] text-[var(--fg-secondary)] dark:bg-white/[0.05]";

  return (
    <header
      aria-label="Persistent patient clinical context bar"
      className="glass-bar sticky top-0 z-20 shrink-0 border-b border-[var(--border-subtle)]"
    >
      {/* Compact single-row sticky bar (<12% viewport height) */}
      <div className="flex min-h-12 flex-wrap items-center justify-between gap-2 px-3.5 py-2">
        {/* Left: Sidebar trigger + Identity */}
        <div className="flex min-w-0 items-center gap-2">
          {!sidebarOpen ? (
            <button
              type="button"
              onClick={onOpenSidebar}
              aria-label="Open sidebar"
              className="pressable inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg text-[var(--fg-secondary)] hover:bg-black/[0.05] hover:text-[var(--fg-primary)] dark:hover:bg-white/[0.07]"
            >
              <PanelLeftOpen className="h-4 w-4" aria-hidden="true" />
            </button>
          ) : null}

          <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-0.5">
            <button
              type="button"
              onClick={() => {
                if (snapshot?.identity.patient_entry_index !== null && snapshot?.identity.patient_entry_index !== undefined) {
                  onInspectEntry(
                    patientId,
                    snapshot.identity.patient_entry_index,
                    snapshot.identity.patient_pointer || `/entry/${snapshot.identity.patient_entry_index}`,
                  );
                }
              }}
              title={snapshot?.identity.patient_verbalized || "Inspect Patient resource"}
              className="truncate text-sm font-semibold text-[var(--fg-primary)] hover:text-[var(--accent-blue)]"
            >
              {displayName}
            </button>

            <span className="text-xs text-[var(--fg-secondary)] num-tabular">
              {[
                age !== null && age !== undefined ? `${age}y` : null,
                gender && gender !== "unknown" ? gender : null,
              ]
                .filter(Boolean)
                .join(" · ")}
            </span>

            <span className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[10px] font-medium ${sourceBadgeClass}`}>
              {source}
            </span>

            {totalResources > 0 ? (
              <span className="hidden md:inline text-[11px] text-[var(--fg-secondary)] num-tabular">
                {totalResources.toLocaleString()} resources
              </span>
            ) : null}
          </div>
        </div>

        {/* Center/Right: Always-Visible Allergy Safety Strip + Clinical Glance Expand Toggle */}
        <div className="flex flex-wrap items-center gap-1.5">
          {verifiedZeroAllergies ? (
            <span
              className="inline-flex items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 text-[11px] font-medium text-[var(--accent-green)]"
              title="0 AllergyIntolerance resources verified in patient FHIR bundle"
            >
              <ShieldCheck className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              No Recorded Allergies
            </span>
          ) : (
            <div className="flex flex-wrap items-center gap-1" aria-label="Recorded allergies">
              {allergyItems.slice(0, 2).map((a) => {
                const isHigh = a.criticality === "high";
                return (
                  <button
                    key={a.id}
                    type="button"
                    onClick={() => onInspectEntry(patientId, a.entry_index, a.pointer)}
                    title={`${a.verbalized} — click to inspect raw FHIR record`}
                    className={[
                      "pressable inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold",
                      isHigh
                        ? "border-rose-500/40 bg-rose-500/15 text-[var(--accent-red)]"
                        : "border-amber-500/40 bg-amber-500/15 text-[var(--accent-amber)]",
                    ].join(" ")}
                  >
                    <ShieldAlert className="h-3 w-3 shrink-0" aria-hidden="true" />
                    <span className="max-w-[140px] truncate">{a.label}</span>
                  </button>
                );
              })}
              {allergyItems.length > 2 ? (
                <button
                  type="button"
                  onClick={() => setRailExpanded(true)}
                  className="pressable inline-flex items-center rounded-full border border-rose-500/30 bg-rose-500/10 px-2 py-0.5 text-[11px] font-semibold text-[var(--accent-red)]"
                >
                  +{allergyItems.length - 2} more
                </button>
              ) : allergyItems.length === 0 && rawAllergyCount > 0 ? (
                <button
                  type="button"
                  onClick={() => setRailExpanded((v) => !v)}
                  className="pressable inline-flex items-center gap-1 rounded-full border border-rose-500/40 bg-rose-500/15 px-2.5 py-0.5 text-[11px] font-semibold text-[var(--accent-red)]"
                >
                  <ShieldAlert className="h-3 w-3 shrink-0" aria-hidden="true" />
                  {rawAllergyCount} Allerg{rawAllergyCount === 1 ? "y" : "ies"}
                </button>
              ) : null}
            </div>
          )}

          {snapshot ? (
            <button
              type="button"
              aria-expanded={railExpanded}
              onClick={() => setRailExpanded((v) => !v)}
              className="pressable inline-flex items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1 text-[11px] font-medium text-[var(--fg-secondary)] hover:text-[var(--fg-primary)] num-tabular"
            >
              <span className="hidden sm:inline">
                {activeCondCount} Cond · {activeMedCount} Med · {latestLabsCount} Labs
              </span>
              <span className="sm:hidden">Clinical Glance</span>
              {railExpanded ? (
                <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
              )}
            </button>
          ) : null}
        </div>
      </div>

      {/* Collapsible Clinical Glance Rail (Active Conditions, Active Medications, Allergies, Latest Vitals/Labs) */}
      {railExpanded && snapshot ? (
        <div
          aria-label="Pinned active clinical glance"
          className="border-t border-[var(--border-subtle)] bg-[var(--bg-surface)]/95 px-4 py-3"
        >
          <div className="mx-auto grid max-w-[1040px] grid-cols-1 gap-3 md:grid-cols-3">
            {/* Column 1: Active Conditions + Full Allergy List */}
            <section className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-[var(--fg-secondary)]">
                  <HeartPulse className="h-3.5 w-3.5" aria-hidden="true" />
                  Active Conditions ({snapshot.active_conditions.active_count}/{snapshot.active_conditions.total_count})
                </span>
                <button
                  type="button"
                  onClick={() => {
                    onPrefillQuestion("Summarize all active conditions, onset dates, and linked encounter episodes.");
                    setRailExpanded(false);
                  }}
                  className="inline-flex items-center gap-1 text-[11px] text-[var(--accent-blue)] hover:underline"
                >
                  <MessageSquarePlus className="h-3 w-3" aria-hidden="true" /> Ask
                </button>
              </div>
              {snapshot.active_conditions.items.length > 0 ? (
                <ul className="max-h-40 space-y-1 overflow-y-auto pr-1 text-xs">
                  {snapshot.active_conditions.items.slice(0, 6).map((c) => (
                    <li key={c.id} className="flex items-center justify-between gap-2 rounded-lg px-2 py-1 hover:bg-black/[0.03] dark:hover:bg-white/[0.04]">
                      <button
                        type="button"
                        onClick={() => onInspectEntry(patientId, c.entry_index, c.pointer)}
                        title={c.verbalized}
                        className="min-w-0 truncate text-left font-medium text-[var(--fg-primary)] hover:text-[var(--accent-blue)]"
                      >
                        {humanizeClinicalLabel(c.label) || c.label}
                      </button>
                      <span className="shrink-0 text-[10px] text-[var(--fg-secondary)] num-tabular" title={c.date}>
                        {c.status || (c.is_active ? "active" : "")} {c.date ? formatReadableDate(c.date) : ""}
                      </span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="text-xs text-[var(--fg-secondary)]">No active conditions recorded.</p>
              )}

              {allergyItems.length > 0 ? (
                <div className="border-t border-[var(--border-subtle)] pt-2">
                  <div className="mb-1 text-[11px] font-semibold uppercase tracking-wide text-[var(--accent-red)]">
                    Allergies ({allergyItems.length})
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {allergyItems.map((a) => (
                      <button
                        key={a.id}
                        type="button"
                        onClick={() => onInspectEntry(patientId, a.entry_index, a.pointer)}
                        title={a.verbalized}
                        className={[
                          "pressable rounded-lg border px-2 py-0.5 text-[11px] font-medium",
                          a.criticality === "high"
                            ? "border-rose-500/35 bg-rose-500/10 text-[var(--accent-red)]"
                            : "border-amber-500/35 bg-amber-500/10 text-[var(--accent-amber)]",
                        ].join(" ")}
                      >
                        {a.label}
                        {a.reaction ? ` · ${a.reaction}` : ""}
                      </button>
                    ))}
                  </div>
                </div>
              ) : null}
            </section>

            {/* Column 2: Active Medications */}
            <section className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-[var(--fg-secondary)]">
                  <Pill className="h-3.5 w-3.5" aria-hidden="true" />
                  Medications ({snapshot.active_medications.active_count}/{snapshot.active_medications.total_count})
                </span>
                <button
                  type="button"
                  onClick={() => {
                    onPrefillQuestion("Review all active medications, dosages, and potential allergy safety concerns.");
                    setRailExpanded(false);
                  }}
                  className="inline-flex items-center gap-1 text-[11px] text-[var(--accent-blue)] hover:underline"
                >
                  <MessageSquarePlus className="h-3 w-3" aria-hidden="true" /> Ask
                </button>
              </div>
              {snapshot.active_medications.items.length > 0 ? (
                <ul className="max-h-44 space-y-1 overflow-y-auto pr-1 text-xs">
                  {snapshot.active_medications.items.slice(0, 6).map((m) => (
                    <li key={m.id} className="flex items-center justify-between gap-2 rounded-lg px-2 py-1 hover:bg-black/[0.03] dark:hover:bg-white/[0.04]">
                      <button
                        type="button"
                        onClick={() => onInspectEntry(patientId, m.entry_index, m.pointer)}
                        title={m.verbalized}
                        className="min-w-0 truncate text-left font-medium text-[var(--fg-primary)] hover:text-[var(--accent-blue)]"
                      >
                        {m.label}
                      </button>
                      <span className="shrink-0 rounded bg-black/[0.04] px-1.5 py-0.5 text-[10px] text-[var(--fg-secondary)] dark:bg-white/[0.06]">
                        {m.status || "recorded"}
                      </span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="text-xs text-[var(--fg-secondary)]">No medication records in active snapshot.</p>
              )}
            </section>

            {/* Column 3: Latest Key Vitals & Labs */}
            <section className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-[var(--fg-secondary)]">
                  <Activity className="h-3.5 w-3.5" aria-hidden="true" />
                  Latest Vitals & Labs ({snapshot.latest_vitals_labs.total_series} series)
                </span>
              </div>
              {snapshot.latest_vitals_labs.items.length > 0 ? (
                <ul className="max-h-44 space-y-1 overflow-y-auto pr-1 text-xs">
                  {snapshot.latest_vitals_labs.items.slice(0, 6).map((v) => (
                    <li key={v.id} className="flex items-center justify-between gap-2 rounded-lg px-2 py-1 hover:bg-black/[0.03] dark:hover:bg-white/[0.04]">
                      <button
                        type="button"
                        onClick={() => onInspectEntry(patientId, v.entry_index, v.pointer)}
                        title={v.verbalized}
                        className="min-w-0 truncate text-left font-medium text-[var(--fg-primary)] hover:text-[var(--accent-blue)]"
                      >
                        {humanizeClinicalLabel(v.label) || v.label}
                      </button>
                      <div className="flex shrink-0 items-center gap-1.5 num-tabular">
                        {v.has_collision ? (
                          <AlertTriangle className="h-3 w-3 text-[var(--accent-amber)]" aria-label="Same-time collision" />
                        ) : null}
                        <span className="font-semibold text-[var(--fg-primary)]" title={v.value_display}>
                          {formatValueDisplay(v.value_display)}
                        </span>
                        <button
                          type="button"
                          onClick={() => {
                            const cleanName = humanizeClinicalLabel(v.label) || v.label;
                            const codePart = v.code ? ` (LOINC ${v.code})` : "";
                            onPrefillQuestion(
                              `What are the earliest and latest ${cleanName}${codePart} values, their exact difference, and any same-timestamp collisions?`,
                            );
                            setRailExpanded(false);
                          }}
                          title={`Ask for longitudinal ${humanizeClinicalLabel(v.label) || v.label} trend`}
                          className="rounded px-1 py-0.5 text-[10px] text-[var(--accent-blue)] hover:bg-blue-500/10"
                        >
                          Trend
                        </button>
                      </div>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="text-xs text-[var(--fg-secondary)]">No numeric observation series recorded.</p>
              )}
            </section>
          </div>
        </div>
      ) : null}
    </header>
  );
}
