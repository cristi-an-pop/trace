import React, { useEffect, useMemo, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import cytoscape from "cytoscape";
import {
  ArrowLeft,
  ArrowRight,
  Calendar,
  ChevronDown,
  ChevronRight,
  Eye,
  EyeOff,
  FileCode2,
  RotateCcw,
} from "lucide-react";
import {
  OntologyData,
  PatientOverview,
  PatientTimeline,
  ResourceRow,
  TimelineEncounter,
  api,
} from "@/lib/api";
import { useTheme } from "@/lib/theme";
import { useWorkspace } from "@/lib/workspace";
import { FluidSegmentedControl } from "@/components/FluidSegmentedControl";
import { GroundedEvidenceGraph } from "@/components/GroundedEvidenceGraph";
import { ResponsiveTable, TableColumn } from "@/components/ResponsiveTable";

type RecordTab = "overview" | "resources" | "graph" | "ontology";

const TAB_SUBTITLES: Record<RecordTab, string> = {
  overview: "Shows how the full FHIR chart compresses into compact verified evidence and breaks down records by clinical vs. billing type.",
  resources: "Browse and search every indexed clinical record (plus raw-only billing claims) — click any row to inspect unmodified source JSON.",
  graph: "Chronological visits grouped with their linked diagnoses, medications, procedures, and labs; click a visit to focus its map.",
  ontology: "Explores the 20 HL7 FHIR R4 resource types across this cohort and lets you jump straight to any type in this patient's chart.",
};

const GROUP_LABELS: Record<string, string> = {
  Condition: "Diagnoses & Conditions",
  MedicationRequest: "Medications",
  Procedure: "Procedures",
  DiagnosticReport: "Diagnostic Reports",
  Observation: "Labs & Vitals",
  Other: "Immunizations, Notes & Care Plans",
};

export default function PatientRecordPage() {
  const { id = "stanley" } = useParams();
  const { resolvedTheme } = useTheme();
  const { inspectCitation } = useWorkspace();

  const [tab, setTab] = useState<RecordTab>("overview");
  const [overview, setOverview] = useState<PatientOverview | null>(null);
  const [resType, setResType] = useState("all");
  const [resSearch, setResSearch] = useState("");
  const [resRows, setResRows] = useState<ResourceRow[]>([]);
  const [resTotal, setResTotal] = useState(0);

  const [timeline, setTimeline] = useState<PatientTimeline | null>(null);
  const [selectedEncId, setSelectedEncId] = useState<string | null>(null);

  const [ontology, setOntology] = useState<OntologyData | null>(null);
  const [hideBilling, setHideBilling] = useState(false);
  const [selectedOntId, setSelectedOntId] = useState("Patient");
  const ontContainerRef = useRef<HTMLDivElement | null>(null);
  const ontCyRef = useRef<cytoscape.Core | null>(null);

  useEffect(() => {
    document.title = `Patient Record · ${overview?.patient.name || id} | ICR`;
  }, [overview?.patient.name, id]);

  useEffect(() => {
    api.getPatientOverview(id).then(setOverview).catch(() => {});
  }, [id]);

  useEffect(() => {
    if (tab !== "resources") return;
    api
      .listPatientResources(id, resType, resSearch, 0, 120)
      .then((d) => {
        setResRows(d.items);
        setResTotal(d.total);
      })
      .catch(() => {});
  }, [id, tab, resType, resSearch]);

  useEffect(() => {
    if (tab !== "graph") return;
    api
      .getPatientTimeline(id)
      .then((d) => {
        setTimeline(d);
        setSelectedEncId((prev) =>
          prev && d.encounters.some((e) => e.id === prev) ? prev : d.encounters[0]?.id || null,
        );
      })
      .catch(() => {});
  }, [id, tab]);

  useEffect(() => {
    if (tab !== "ontology" || ontology) return;
    api.getOntology().then(setOntology).catch(() => {});
  }, [tab, ontology]);

  useEffect(() => {
    if (tab !== "ontology" || !ontology || !ontContainerRef.current) return;
    ontCyRef.current?.destroy();
    const visibleNodes = ontology.nodes.filter((n) => !(hideBilling && n.group === "unindexed_option_a"));
    const nodeIds = new Set(visibleNodes.map((n) => n.id));
    const visibleEdges = ontology.edges.filter((e) => nodeIds.has(e.source) && nodeIds.has(e.target));

    const ringFor = (n: OntologyData["nodes"][number]) => {
      if (n.id === "Patient") return 30;
      if (n.id === "Encounter" || n.group === "indexed_core_v1") return 20;
      return 10;
    };

    try {
      const cy = cytoscape({
        container: ontContainerRef.current,
        elements: [
          ...visibleNodes.map((n) => ({
            data: {
              ...n,
              ring: ringFor(n),
              color:
                n.group === "indexed_core_v1"
                  ? "#0969da"
                  : n.group === "indexed_clinical_v2"
                    ? "#0d9488"
                    : "#9333ea",
              size: n.id === "Patient" ? 36 : n.id === "Encounter" ? 30 : 24,
            },
          })),
          ...visibleEdges.map((e, idx) => ({
            data: { id: `ont-${idx}`, source: e.source, target: e.target, label: e.label },
          })),
        ],
        style: [
          {
            selector: "node",
            style: {
              "background-color": "data(color)",
              width: "data(size)",
              height: "data(size)",
              label: "data(label)",
              "font-size": 11,
              color: resolvedTheme === "dark" ? "#e5e5e5" : "#171717",
              "text-valign": "bottom",
              "text-margin-y": 6,
              "text-background-color": resolvedTheme === "dark" ? "#171717" : "#faf9f7",
              "text-background-opacity": 0.85,
              "text-background-padding": "2px",
              "border-width": 2,
              "border-color": resolvedTheme === "dark" ? "#212121" : "#ffffff",
            },
          },
          {
            selector: "node:selected, node.selected-ont",
            style: { "border-color": "#b45309", "border-width": 3.5 },
          },
          {
            selector: "edge",
            style: {
              width: 1.2,
              opacity: 0.35,
              "line-color": "#9ca3af",
              "target-arrow-color": "#9ca3af",
              "target-arrow-shape": "triangle",
              "curve-style": "bezier",
              label: "",
            },
          },
          {
            selector: "edge.active-edge",
            style: {
              width: 2.2,
              opacity: 1,
              "line-color": "#0969da",
              "target-arrow-color": "#0969da",
              label: "data(label)",
              "font-size": 9,
              color: resolvedTheme === "dark" ? "#93c5fd" : "#0969da",
              "text-background-color": resolvedTheme === "dark" ? "#171717" : "#faf9f7",
              "text-background-opacity": 0.9,
              "text-background-padding": "2px",
            },
          },
        ],
        layout: {
          name: "concentric",
          animate: false,
          padding: 36,
          minNodeSpacing: 52,
          concentric: (node: any) => node.data("ring") || 10,
          levelWidth: () => 5,
        } as any,
      });

      const syncSelection = (targetId: string) => {
        cy.elements().removeClass("active-edge selected-ont");
        const n = cy.$id(targetId);
        if (n.length) {
          n.addClass("selected-ont");
          n.connectedEdges().addClass("active-edge");
        }
      };

      syncSelection(selectedOntId);
      cy.on("tap", "node", (evt) => {
        const nextId = evt.target.id();
        setSelectedOntId(nextId);
        syncSelection(nextId);
      });
      ontCyRef.current = cy;
      return () => {
        cy.destroy();
        ontCyRef.current = null;
      };
    } catch {
      /* gracefully ignore headless JSDOM environments without canvas */
    }
  }, [tab, ontology, hideBilling, resolvedTheme]);

  useEffect(() => {
    const cy = ontCyRef.current;
    if (!cy) return;
    cy.elements().removeClass("active-edge selected-ont");
    const n = cy.$id(selectedOntId);
    if (n.length) {
      n.addClass("selected-ont");
      n.connectedEdges().addClass("active-edge");
    }
  }, [selectedOntId]);

  const columns: TableColumn<ResourceRow>[] = useMemo(
    () => [
      { key: "id", label: "Entry", render: (r) => <span className="font-mono text-[var(--accent-blue)]">{r.id}</span> },
      { key: "type", label: "FHIR Type", render: (r) => r.resource_type },
      { key: "summary", label: "Summary", render: (r) => <span className="font-medium text-[var(--fg-primary)]">{r.summary}</span> },
      { key: "value", label: "Value", render: (r) => r.value || "—" },
      { key: "date", label: "Date", align: "right", render: (r) => (r.date ? r.date.slice(0, 10) : "—") },
    ],
    [],
  );

  const selectedOnt = ontology?.nodes.find((n) => n.id === selectedOntId);
  const selectedOntPatientCount =
    selectedOnt && overview ? overview.coverage.raw_bundle_type_counts[selectedOnt.id] || 0 : 0;

  const selectedEncounter: TimelineEncounter | null = useMemo(
    () => timeline?.encounters.find((e) => e.id === selectedEncId) || timeline?.encounters[0] || null,
    [timeline, selectedEncId],
  );

  return (
    <div className="flex-1 overflow-y-auto">
      <div className="mx-auto max-w-5xl px-5 py-6 space-y-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <Link
              to={`/?patient=${encodeURIComponent(id)}`}
              className="inline-flex items-center gap-1.5 text-xs font-medium text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]"
            >
              <ArrowLeft className="h-3.5 w-3.5" /> Back to Chat
            </Link>
            <h1 className="type-display mt-1">{overview?.patient.name || id}</h1>
            <div className="mt-0.5 font-mono text-xs text-[var(--fg-secondary)]">{overview?.patient.patient_id}</div>
          </div>

          <div className="space-y-1.5 text-right">
            <FluidSegmentedControl<RecordTab>
              name="record-subtab"
              ariaLabel="Patient record sections"
              value={tab}
              onChange={setTab}
              options={[
                { value: "overview", label: "Overview" },
                { value: "resources", label: "Resources" },
                { value: "graph", label: "Digital Thread" },
                { value: "ontology", label: "FHIR Ontology" },
              ]}
            />
          </div>
        </div>

        <p className="text-xs text-[var(--fg-secondary)] border-b border-[var(--border-subtle)] pb-3">
          {TAB_SUBTITLES[tab]}
        </p>

        {tab === "overview" && overview ? (
          <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
            <section className="surface-card rounded-2xl p-5 space-y-3">
              <h2 className="type-title">Context Compression Tiers</h2>
              {[
                { label: "Raw JSON", val: overview.token_tiers.raw_tokens },
                { label: "Minified JSON", val: overview.token_tiers.minified_tokens },
                { label: "Compressed Clinical Index", val: overview.token_tiers.v2_compressed_est_tokens },
                { label: "Agent Pack Cap (4k)", val: 4096 },
              ].map((b) => {
                const w = Math.max(2, Math.min(100, (b.val / Math.max(overview.token_tiers.raw_tokens, 1)) * 100));
                return (
                  <div key={b.label} className="text-xs">
                    <div className="flex justify-between">
                      <span className="text-[var(--fg-secondary)]">{b.label}</span>
                      <span className="num-tabular font-medium">{b.val.toLocaleString()} tok</span>
                    </div>
                    <div className="mt-1 h-2 w-full rounded-full bg-black/[0.06] dark:bg-white/[0.08]">
                      <div className="h-full rounded-full bg-[var(--fg-primary)] opacity-75" style={{ width: `${w}%` }} />
                    </div>
                  </div>
                );
              })}
            </section>

            <section className="surface-card rounded-2xl p-5 space-y-3">
              <h2 className="type-title">
                Option A Resource Counts ({overview.coverage.indexed_total} indexed · {overview.coverage.excluded_total} raw-only)
              </h2>
              <div className="grid grid-cols-2 gap-2 text-xs">
                {Object.entries(overview.coverage.raw_bundle_type_counts)
                  .sort((a, b) => b[1] - a[1])
                  .map(([rt, n]) => (
                    <button
                      key={rt}
                      type="button"
                      onClick={() => {
                        setResType(rt);
                        setTab("resources");
                      }}
                      className="pressable flex items-center justify-between rounded-xl border border-[var(--border-subtle)] px-3 py-2 text-left hover:border-black/25 dark:hover:border-white/25"
                    >
                      <span className="truncate">{rt}</span>
                      <span className="num-tabular font-semibold">{n}</span>
                    </button>
                  ))}
              </div>
            </section>
          </div>
        ) : null}

        {tab === "resources" ? (
          <section className="surface-card rounded-2xl p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs">
                <select
                  aria-label="Filter resource type"
                  value={resType}
                  onChange={(e) => setResType(e.target.value)}
                  className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-1.5"
                >
                  <option value="all">All 17 Indexed Clinical Types</option>
                  {Object.keys(overview?.coverage.raw_bundle_type_counts || {})
                    .sort()
                    .map((rt) => (
                      <option key={rt} value={rt}>
                        {rt}
                      </option>
                    ))}
                </select>
                <span className="num-tabular text-[var(--fg-secondary)]">{resTotal} matching (click row to inspect)</span>
              </div>
              <input
                type="search"
                aria-label="Search resources"
                value={resSearch}
                onChange={(e) => setResSearch(e.target.value)}
                placeholder="Search resources…"
                className="w-full sm:w-64 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-1.5 text-xs"
              />
            </div>
            <ResponsiveTable
              caption="Patient FHIR R4 resources"
              columns={columns}
              rows={resRows}
              rowKey={(r) => r.id}
              onRowClick={(r) => inspectCitation(overview?.patient.patient_id || id, r.entry_index)}
            />
          </section>
        ) : null}

        {tab === "graph" ? (
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-[minmax(0,1fr)_380px]">
            <div className="space-y-2.5">
              <div className="flex items-center justify-between text-xs text-[var(--fg-secondary)]">
                <span className="num-tabular">
                  {timeline ? `${timeline.encounters_count} visits · newest first` : "Loading clinical timeline…"}
                </span>
              </div>

              {(timeline?.encounters || []).map((enc) => {
                const isOpen = selectedEncounter?.id === enc.id;
                const countsList = Object.entries(enc.counts_by_type || {}).slice(0, 4);
                return (
                  <div
                    key={enc.id}
                    className={[
                      "surface-card rounded-2xl transition-colors",
                      isOpen ? "ring-1 ring-[var(--fg-primary)]" : "",
                    ].join(" ")}
                  >
                    <div className="flex items-start justify-between gap-3 p-4">
                      <button
                        type="button"
                        aria-expanded={isOpen}
                        onClick={() => setSelectedEncId(enc.id)}
                        className="flex min-w-0 flex-1 items-start gap-2.5 text-left"
                      >
                        <span className="mt-0.5 text-[var(--fg-secondary)]">
                          {isOpen ? (
                            <ChevronDown className="h-4 w-4" aria-hidden="true" />
                          ) : (
                            <ChevronRight className="h-4 w-4" aria-hidden="true" />
                          )}
                        </span>
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="inline-flex items-center gap-1 font-mono text-xs font-medium text-[var(--fg-secondary)] num-tabular">
                              <Calendar className="h-3 w-3" aria-hidden="true" />
                              {enc.date ? enc.date.slice(0, 10) : "Undated"}
                            </span>
                            <span className="text-sm font-semibold text-[var(--fg-primary)]">{enc.summary}</span>
                            {enc.status ? (
                              <span className="rounded bg-black/[0.05] px-1.5 py-0.5 text-[10px] text-[var(--fg-secondary)] dark:bg-white/[0.08]">
                                {enc.status}
                              </span>
                            ) : null}
                          </div>
                          <div className="mt-1 flex flex-wrap gap-2 text-[11px] text-[var(--fg-secondary)] num-tabular">
                            {countsList.length > 0 ? (
                              countsList.map(([rt, n]) => (
                                <span key={rt}>
                                  <strong className="font-medium text-[var(--fg-primary)]">{n}</strong> {rt}
                                </span>
                              ))
                            ) : (
                              <span>No linked child records</span>
                            )}
                          </div>
                        </div>
                      </button>

                      <button
                        type="button"
                        title={`Inspect raw JSON for ${enc.id}`}
                        onClick={() => inspectCitation(timeline?.patient_id || id, enc.entry_index)}
                        className="pressable shrink-0 rounded-lg border border-[var(--border-subtle)] px-2 py-1 font-mono text-[11px] text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]"
                      >
                        {enc.id}
                      </button>
                    </div>

                    {isOpen ? (
                      <div className="border-t border-[var(--border-subtle)] px-4 pb-4 pt-3 space-y-3">
                        {Object.entries(enc.groups || {}).map(([gName, gItems]) => (
                          <div key={gName} className="space-y-1">
                            <div className="type-micro uppercase text-[var(--fg-secondary)]">
                              {GROUP_LABELS[gName] || gName} ({gItems.length})
                            </div>
                            <ul className="divide-y divide-[var(--border-subtle)] text-xs">
                              {gItems.map((it) => (
                                <li key={it.id} className="flex flex-wrap items-center justify-between gap-2 py-1.5">
                                  <button
                                    type="button"
                                    onClick={() => inspectCitation(timeline?.patient_id || id, it.entry_index)}
                                    className="inline-flex items-center gap-1.5 text-left font-medium hover:text-[var(--accent-blue)] hover:underline"
                                  >
                                    <FileCode2 className="h-3 w-3 shrink-0 opacity-60" aria-hidden="true" />
                                    <span>{it.summary}</span>
                                  </button>
                                  <span className="num-tabular text-[11px] text-[var(--fg-secondary)]">
                                    {it.value ? `${it.value} · ` : ""}
                                    {it.id}
                                  </span>
                                </li>
                              ))}
                            </ul>
                          </div>
                        ))}
                      </div>
                    ) : null}
                  </div>
                );
              })}

              {timeline && timeline.unlinked_count > 0 ? (
                <details className="surface-card rounded-2xl p-4 text-xs">
                  <summary className="cursor-pointer select-none font-medium text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]">
                    Longitudinal / non-encounter records ({timeline.unlinked_count})
                  </summary>
                  <ul className="mt-2 divide-y divide-[var(--border-subtle)]">
                    {timeline.unlinked.map((it) => (
                      <li key={it.id} className="flex flex-wrap items-center justify-between gap-2 py-1.5">
                        <button
                          type="button"
                          onClick={() => inspectCitation(timeline.patient_id, it.entry_index)}
                          className="text-left font-medium hover:text-[var(--accent-blue)] hover:underline"
                        >
                          {it.resource_type}: {it.summary}
                        </button>
                        <span className="num-tabular text-[11px] text-[var(--fg-secondary)]">
                          {it.date ? `${it.date} · ` : ""}
                          {it.id}
                        </span>
                      </li>
                    ))}
                  </ul>
                </details>
              ) : null}
            </div>

            {/* Focused Small Subgraph for Selected Encounter */}
            <div className="space-y-3 lg:sticky lg:top-4 lg:self-start">
              <div className="surface-card rounded-2xl p-4 space-y-2">
                <div className="text-xs font-semibold">Selected Visit Map</div>
                <p className="text-[11px] text-[var(--fg-secondary)]">
                  Focused view capped at 13 linked records for clear readability. Click any node to inspect raw JSON.
                </p>
              </div>
              {selectedEncounter?.subgraph?.nodes?.length ? (
                <GroundedEvidenceGraph
                  nodes={selectedEncounter.subgraph.nodes}
                  edges={selectedEncounter.subgraph.edges}
                  onSelectEntry={(entryIdx) => inspectCitation(timeline?.patient_id || id, entryIdx)}
                />
              ) : null}
            </div>
          </div>
        ) : null}

        {tab === "ontology" ? (
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,1fr)_320px]">
            <div className="surface-card rounded-2xl p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <div className="flex flex-wrap items-center gap-3 text-[11px] text-[var(--fg-secondary)]">
                  <span className="inline-flex items-center gap-1.5">
                    <span className="h-2.5 w-2.5 rounded-sm bg-[#0969da]" aria-hidden="true" />
                    Core Clinical Indexed
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="h-2.5 w-2.5 rounded-sm bg-[#0d9488]" aria-hidden="true" />
                    Extended Clinical Indexed
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="h-2.5 w-2.5 rounded-sm bg-[#9333ea]" aria-hidden="true" />
                    Billing &amp; Administrative
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => ontCyRef.current?.fit(undefined, 28)}
                    className="pressable inline-flex items-center gap-1 rounded-lg border border-[var(--border-subtle)] px-2.5 py-1"
                  >
                    <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" /> Fit
                  </button>
                  <button
                    type="button"
                    onClick={() => setHideBilling((v) => !v)}
                    className="pressable inline-flex items-center gap-1 rounded-lg border border-[var(--border-subtle)] px-2.5 py-1"
                  >
                    {hideBilling ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
                    {hideBilling ? "Show Billing" : "Hide Billing"}
                  </button>
                </div>
              </div>
              <div ref={ontContainerRef} className="h-[520px] w-full rounded-xl bg-black/[0.02] dark:bg-white/[0.02]" />
            </div>

            <aside className="surface-card rounded-2xl p-4 space-y-3 text-xs">
              <div className="type-micro uppercase text-[var(--fg-secondary)]">FHIR Resource Type</div>
              {selectedOnt ? (
                <>
                  <div className="text-base font-semibold">{selectedOnt.label}</div>
                  <div className="inline-block rounded-full border border-[var(--border-subtle)] px-2.5 py-0.5 text-[11px] text-[var(--fg-secondary)]">
                    {selectedOnt.indexed_by_default
                      ? "Indexed by default"
                      : "On-demand raw access (Option A)"}
                  </div>
                  <p className="leading-relaxed text-[var(--fg-secondary)]">{selectedOnt.description}</p>
                  <div className="space-y-1 border-t border-[var(--border-subtle)] pt-3 num-tabular">
                    <div>
                      This patient: <strong>{selectedOntPatientCount.toLocaleString()}</strong> record(s)
                    </div>
                    <div className="text-[var(--fg-secondary)]">
                      112-patient cohort: <strong>{selectedOnt.count.toLocaleString()}</strong> ({selectedOnt.token_share_pct}% tokens)
                    </div>
                  </div>
                  {selectedOntPatientCount > 0 ? (
                    <button
                      type="button"
                      onClick={() => {
                        setResType(selectedOnt.id);
                        setTab("resources");
                      }}
                      className="pressable inline-flex w-full items-center justify-center gap-1.5 rounded-xl bg-[var(--fg-primary)] px-3 py-2 font-medium text-[var(--bg-canvas)]"
                    >
                      <span>
                        View {selectedOntPatientCount} {selectedOnt.label} record(s)
                      </span>
                      <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  ) : null}
                </>
              ) : null}
            </aside>
          </div>
        ) : null}
      </div>
    </div>
  );
}
