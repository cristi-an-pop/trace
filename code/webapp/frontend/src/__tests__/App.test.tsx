import React from "react";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "@/App";
import { AssistantMessage } from "@/components/AssistantMessage";
import { FloatingComposer } from "@/components/FloatingComposer";
import { UploadBundleDialog } from "@/components/UploadBundleDialog";
import { WorkspaceShell, useWorkspace } from "@/lib/workspace";
import { AssistantResult } from "@/lib/api";

const mockFetch = vi.fn(async (input: RequestInfo | URL) => {
  const url = String(input);
  if (url.includes("/api/patients?")) {
    return new Response(
      JSON.stringify({
        patients: [
          {
            patient_id: "stanley-uuid",
            alias: "stanley",
            name: "Stanley Satterfield",
            filename: "Stanley.json",
            sha256: "abc",
            split: "development",
            resources: 587,
            raw_tokens: 641887,
            minified_tokens: 460000,
            decoded_note_tokens: 5000,
            encounter_days: 24,
            medication_requests: 7,
            allergies: 0,
            different_value_groups: 1,
            overflows_128k: true,
          },
        ],
      }),
      { status: 200 },
    );
  }
  if (url.includes("/overview")) {
    return new Response(
      JSON.stringify({
        patient: {
          patient_id: "stanley-uuid",
          alias: "stanley",
          name: "Stanley Satterfield",
          split: "development",
          resources: 587,
          raw_tokens: 641887,
          minified_tokens: 460000,
          overflows_128k: true,
        },
        safety_context: {
          demographics: "Patient: e0 (Stanley Satterfield, male)",
          allergy_count: 0,
          raw_allergy_count: 0,
          allergy_entries: [],
          banner_text: "[SAFETY CONTEXT]\nPatient: e0 (Stanley Satterfield, male)\nAllergies: 0/0 verified.",
        },
        coverage: {
          raw_bundle_type_counts: { Observation: 265, Encounter: 24, Claim: 31 },
          included_counts: { Observation: 265, Encounter: 24 },
          excluded_counts: { Claim: 31 },
          indexed_total: 524,
          excluded_total: 63,
        },
        token_tiers: {
          raw_tokens: 641887,
          minified_tokens: 460000,
          v2_compressed_est_tokens: 180000,
          overflows_128k_raw: true,
          overflows_128k_v2_est: true,
        },
        timeline: { earliest_date: "2016-12-25", latest_date: "2026-01-23" },
        clinical_snapshot: {
          schema: "clinical-snapshot-v1",
          identity: {
            patient_id: "stanley-uuid",
            alias: "stanley",
            name: "Stanley Satterfield",
            age: 62,
            gender: "male",
            birth_date: "1964-01-01",
            source: "Synthea",
            split: "development",
            total_resources: 587,
            indexed_resources: 524,
            excluded_resources: 63,
            raw_tokens: 641887,
            source_sha256: "abc",
            patient_entry_index: 0,
            patient_pointer: "/entry/0",
            patient_verbalized: "Patient [e0]: Stanley Satterfield (male, born 1964-01-01).",
          },
          allergies: { verified_zero: true, total_count: 0, high_criticality_count: 0, items: [] },
          active_conditions: {
            total_count: 3,
            active_count: 1,
            items: [
              {
                id: "e18",
                entry_index: 18,
                pointer: "/entry/18",
                label: "Essential hypertension",
                status: "active",
                is_active: true,
                date: "2021-05-10",
                code: "59621000",
                verbalized: "Condition [e18] (active): Essential hypertension on 2021-05-10.",
              },
            ],
          },
          active_medications: {
            total_count: 7,
            active_count: 1,
            items: [
              {
                id: "e214",
                entry_index: 214,
                pointer: "/entry/214",
                label: "Simvastatin 20 MG Oral Tablet",
                resource_type: "MedicationRequest",
                status: "active",
                is_active: true,
                dosage: "1 tablet daily",
                date: "2025-01-23",
                code: "312961",
                verbalized: "MedicationRequest [e214] (active): Simvastatin 20 MG Oral Tablet on 2025-01-23.",
              },
            ],
          },
          latest_vitals_labs: {
            total_series: 12,
            items: [
              {
                id: "e412",
                entry_index: 412,
                pointer: "/entry/412",
                label: "Creatinine [Mass/volume]",
                code: "38483-4",
                value: "1.82",
                unit: "mg/dL",
                value_display: "1.82 mg/dL",
                date: "2025-11-12",
                series_count: 6,
                has_collision: true,
                verbalized: "Observation [e412] (final): Creatinine — value 1.82 mg/dL on 2025-11-12.",
              },
            ],
          },
          recent_encounters: { total_count: 24, items: [] },
        },
        suggested_questions: [
          { family: "temporal_lab_trend", label: "Lab trend & collision", question: "Check creatinine 38483-4." },
        ],
      }),
      { status: 200 },
    );
  }
  if (url.includes("/resources?")) {
    return new Response(
      JSON.stringify({
        total: 1,
        offset: 0,
        limit: 120,
        items: [
          {
            entry_index: 42,
            id: "e42",
            resource_type: "Observation",
            summary: "Creatinine [Mass/volume]",
            value: "1.4 mg/dL",
            date: "2024-01-01",
            indexed: true,
          },
        ],
      }),
      { status: 200 },
    );
  }
  if (url.includes("/timeline")) {
    return new Response(
      JSON.stringify({
        patient_id: "stanley-uuid",
        patient_name: "Stanley Satterfield",
        encounters_count: 1,
        unlinked_count: 0,
        unlinked: [],
        encounters: [
          {
            id: "e12",
            entry_index: 12,
            resource_type: "Encounter",
            summary: "Outpatient follow-up visit",
            date: "2024-01-01T10:00:00Z",
            end_date: "2024-01-01T10:30:00Z",
            status: "finished",
            class_code: "AMB",
            total_linked: 1,
            counts_by_type: { Observation: 1 },
            groups: {
              Observation: [
                {
                  id: "e42",
                  entry_index: 42,
                  resource_type: "Observation",
                  summary: "Creatinine",
                  value: "1.4 mg/dL",
                  date: "2024-01-01",
                },
              ],
            },
            subgraph: {
              nodes: [
                { id: "e12", entry_index: 12, resource_type: "Encounter", label: "Outpatient visit", summary: "Outpatient visit", is_center: true },
                { id: "e42", entry_index: 42, resource_type: "Observation", label: "Creatinine", summary: "Creatinine", is_center: false },
              ],
              edges: [{ source: "e42", target: "e12", label: "encounter" }],
            },
          },
        ],
      }),
      { status: 200 },
    );
  }
  if (url.includes("/source?")) {
    return new Response(
      JSON.stringify({
        patient_id: "stanley-uuid",
        entry_index: 214,
        id: "e214",
        resource_type: "MedicationRequest",
        pointer: "/entry/214",
        requested_pointer: "/entry/214",
        verbalized: "MedicationRequest [e214] (active): Simvastatin 20 MG Oral Tablet on 2025-01-23.",
        decoded_attachments: [],
        source_sha256: "sha-214",
        entry: { resource: { resourceType: "MedicationRequest", id: "med-214" } },
      }),
      { status: 200 },
    );
  }
  if (url.includes("/api/ontology")) {
    return new Response(
      JSON.stringify({
        cohort_patients: 112,
        total_occurrences: 97504,
        total_standalone_tokens: 1000000,
        indexed_types_count: 17,
        unindexed_types_count: 3,
        nodes: [
          { id: "Patient", label: "Patient", group: "indexed_core_v1", indexed_by_default: true, count: 112, standalone_minified_tokens: 1000, token_share_pct: 1, description: "Core patient demographics" },
          { id: "Observation", label: "Observation", group: "indexed_core_v1", indexed_by_default: true, count: 35000, standalone_minified_tokens: 500000, token_share_pct: 50, description: "Labs and vitals" },
        ],
        edges: [{ source: "Observation", target: "Patient", label: "subject", description: "Links lab to patient" }],
      }),
      { status: 200 },
    );
  }
  return new Response(
    JSON.stringify({
      manifest: { runtime_version: "seminar6-runtime-v9" },
      cohort: { total_patients: 112 },
      arms: [],
      items: [],
      available_arms: ["arm2_agent_4k_v8"],
      total: 0,
    }),
    { status: 200 },
  );
});

describe("ICR Chat-First Clinical Workspace", () => {
  beforeEach(() => {
    localStorage.clear();
    if (typeof globalThis.ResizeObserver === "undefined") {
      globalThis.ResizeObserver = class ResizeObserver {
        observe() {}
        unobserve() {}
        disconnect() {}
      };
    }
    Element.prototype.scrollIntoView = vi.fn();
    vi.stubGlobal("fetch", mockFetch);
    window.history.pushState({}, "", "/");
  });

  it("renders calm chat-first workspace without 5-tab dashboard bloat or decorative dots", async () => {
    render(<App />);
    expect(screen.queryByRole("link", { name: /^Ontology$/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /^System$/i })).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Patient Record/i })).toHaveAttribute("href", "/record/stanley");
    expect(screen.getByRole("link", { name: /Eval Benchmarks/i })).toHaveAttribute("href", "/benchmarks");
    expect(screen.getByText(/^Verified$/)).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText(/What would you like to check in Stanley's chart\?/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/No Recorded Allergies/i)).toBeInTheDocument();
    expect(screen.getByText(/Synthea/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Lab trend & collision/i })).toBeInTheDocument();
  });

  it("sorts budget pills, shows plain-English descriptions, and blocks IME Enter", async () => {
    const user = userEvent.setup();
    const onSubmit = vi.fn();
    const onModeChange = vi.fn();
    const onBudgetChange = vi.fn();

    render(
      <FloatingComposer
        value="Check creatinine 38483-4"
        onChange={() => {}}
        onSubmit={onSubmit}
        streaming={false}
        mode="router_preview"
        onModeChange={onModeChange}
        budget="adaptive"
        onBudgetChange={onBudgetChange}
        onOpenUpload={() => {}}
        patientName="Stanley Satterfield"
      />,
    );

    const textarea = screen.getByRole("textbox");
    fireEvent.keyDown(textarea, { key: "Enter", keyCode: 229, isComposing: true });
    expect(onSubmit).not.toHaveBeenCalled();

    fireEvent.keyDown(textarea, { key: "Enter", keyCode: 13 });
    expect(onSubmit).toHaveBeenCalledTimes(1);

    await user.click(screen.getByRole("button", { name: /Preview \$0 · Adaptive/i }));
    const dialog = screen.getByRole("dialog", { name: /Query routing and budget settings/i });
    expect(within(dialog).getByText(/Full GraphOp routing/i)).toBeInTheDocument();
    expect(within(dialog).getByText(/Automatically expands budget/i)).toBeInTheDocument();

    const budgetOrder = within(dialog)
      .getAllByRole("button")
      .map((b) => b.textContent)
      .filter((t) => ["Adaptive", "1k", "2k", "4k", "8k"].includes(t || ""));
    expect(budgetOrder).toEqual(["Adaptive", "1k", "2k", "4k", "8k"]);

    await user.click(within(dialog).getByRole("button", { name: /Clinical Agent/i }));
    await user.click(within(dialog).getByRole("button", { name: "8k" }));
    expect(onModeChange).toHaveBeenCalledWith("agent");
    expect(onBudgetChange).toHaveBeenCalledWith("8192");
  });

  it("deduplicates citations, toggles plain-English audit & verification tooltip, and opens/tabs/closes ArtifactCanvas", async () => {
    const user = userEvent.setup();

    const agentResult: AssistantResult = {
      patient_id: "stanley-uuid",
      question: "Is the patient on simvastatin?",
      mode: "agent",
      turn_type: "chart_query",
      status: "passed_integrity",
      elapsed_seconds: 1.4,
      token_tiers: { raw_tokens: 641887, minified_tokens: 460000, packed_tokens: 2400, reduction_vs_raw: 0.996 },
      router: { query_family: "medication_allergy_check", family_confidence: 0.99 },
      audit_summary: {
        headline: "Identified medication & allergy query · Checked 75 records · Packed 26 into context (99.6% smaller than raw chart)",
        steps: ["Filtered 7 MedicationRequest records; 2 matched criteria."],
      },
      certificate: { certificate_text: "[COMPLETENESS CERTIFICATE]\nVerified raw counts" },
      tool_trace: [{ round: 1, tool: "filter_resources" }],
      answer: {
        claims: [
          {
            statement: "Simvastatin 20 MG was prescribed on 2025-01-23.",
            citations: [
              { id: "e214", pointer: "/entry/214/resource/medicationCodeableConcept/text" },
              { id: "e214", pointer: "/entry/214/resource/authoredOn" },
              { id: "e214", pointer: "/entry/214/resource/status" },
            ],
          },
        ],
        gaps: [],
      },
      ui_widgets: {
        med_safety: {
          scanned_meds: 7,
          scanned_med_requests: 7,
          total_matched: 3,
          packed_count: 1,
          unpacked_count: 2,
          matched_meds: 1,
          verified_true_negative: false,
          allergy_count: 0,
          raw_allergy_count: 0,
          matched_items: [
            { id: "e214", entry_index: 214, resource_type: "MedicationRequest", name: "Simvastatin 20 MG", status: "active", date: "2025-01-23" },
          ],
          omitted_items: [
            { id: "e180", entry_index: 180, resource_type: "MedicationRequest", name: "Older statin", status: "stopped", date: "2020-01-10" },
          ],
        },
        evidence_strip: { total_packed: 26, counts_by_type: { MedicationRequest: 1 } },
      },
      evidence_graph: {
        nodes: [
          { id: "e0", entry_index: 0, resource_type: "Patient", label: "Stanley", summary: "Stanley", date: null, value: null, is_center: true },
          { id: "e214", entry_index: 214, resource_type: "MedicationRequest", label: "Simvastatin", summary: "Simvastatin 20 MG", date: "2025-01-23", value: null, cited: true },
        ],
        edges: [{ source: "e214", target: "e0", label: "subject" }],
      },
    };

    function Harness() {
      const { inspectCitation, openEvidenceGraph } = useWorkspace();
      return (
        <AssistantMessage
          result={agentResult}
          onInspectCitation={inspectCitation}
          onOpenEvidenceGraph={openEvidenceGraph}
        />
      );
    }

    render(
      <MemoryRouter>
        <WorkspaceShell>
          <Harness />
        </WorkspaceShell>
      </MemoryRouter>,
    );

    // 1. Prose date humanized cleanly with exact raw ISO preserved in <time title>
    const proseTime = screen.getByText("Jan 23, 2025");
    expect(proseTime.tagName.toLowerCase()).toBe("time");
    expect(proseTime).toHaveAttribute("title", "2025-01-23");

    // 2. Citations collapsed behind single expandable "1 source" chip (not cluttering prose); expands to deduplicated single e214 chip
    expect(screen.queryByRole("button", { name: "e214" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /1 source/i }));
    expect(screen.getAllByRole("button", { name: "e214" })).toHaveLength(1);

    // 3. Medication widget shows accurate packed vs omitted split (no "8 of 7")
    expect(screen.getByText(/1 shown to model · 2 more in chart/i)).toBeInTheDocument();
    expect(screen.getByText(/Additional 2 matching record\(s\) in chart/i)).toBeInTheDocument();

    // 4. Single hairline footer with quiet Verified status & tooltip
    expect(screen.getByRole("button", { name: "How verification works" })).toHaveTextContent("Verified");
    expect(screen.queryByText(/Tier-1 & Tier-2 Verified/i)).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "How verification works" }));
    expect(screen.getByRole("tooltip")).toHaveTextContent(/Every claim links to an exact unmodified FHIR record/i);

    // 5. Collapsed Trace drawer expands cleanly; raw technical trace hidden behind toggle
    await user.click(screen.getByRole("button", { name: /Trace · 1\.4s/i }));
    const traceDrawer = screen.getByLabelText("Proof and routing trace");
    expect(within(traceDrawer).getByText(/Identified medication & allergy query/i)).toBeInTheDocument();
    expect(within(traceDrawer).getByText("99.6% smaller")).toBeInTheDocument();
    expect(within(traceDrawer).queryByText(/\[COMPLETENESS CERTIFICATE\]/)).not.toBeInTheDocument();
    await user.click(within(traceDrawer).getByRole("button", { name: /View raw technical trace/i }));
    expect(within(traceDrawer).getByText(/\[COMPLETENESS CERTIFICATE\]/)).toBeInTheDocument();

    // 6. Open ArtifactCanvas -> verbalize_node summary shown -> switch tabs -> close with X -> reopen -> close with Escape
    await user.click(screen.getByRole("button", { name: "e214" }));
    const panel = await screen.findByLabelText("Clinical Source and Evidence Artifact Panel");
    expect(panel).toBeInTheDocument();
    expect(await within(panel).findByText(/Deterministic Graph Verbalization/i)).toBeInTheDocument();
    const sourceTab = within(panel).getByRole("tab", { name: /Source Inspector/i });
    const graphTab = within(panel).getByRole("tab", { name: /Evidence Graph/i });
    expect(sourceTab).toHaveAttribute("aria-selected", "true");

    await user.click(graphTab);
    expect(graphTab).toHaveAttribute("aria-selected", "true");
    expect(within(panel).getByText(/Grounded Evidence Thread/i)).toBeInTheDocument();

    await user.click(sourceTab);
    expect(sourceTab).toHaveAttribute("aria-selected", "true");

    await user.click(within(panel).getByRole("button", { name: "Close artifact panel" }));
    expect(screen.queryByLabelText("Clinical Source and Evidence Artifact Panel")).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "e214" }));
    expect(screen.getByLabelText("Clinical Source and Evidence Artifact Panel")).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByLabelText("Clinical Source and Evidence Artifact Panel")).not.toBeInTheDocument();
  });

  it("renders direct_chat cleanly, separates chart_lookup_and_discuss commentary, and closes ArtifactCanvas on route change", async () => {
    const user = userEvent.setup();
    const convResult: AssistantResult = {
      patient_id: "stanley-uuid",
      question: "hello",
      mode: "agent",
      turn_type: "direct_chat",
      status: "conversational",
      answer: { claims: [{ text: "Hello! I have Stanley's chart open." }], gaps: [] },
    };

    render(
      <AssistantMessage
        result={convResult}
        onInspectCitation={() => {}}
        onOpenEvidenceGraph={() => {}}
      />,
    );
    expect(screen.getByText(/Hello! I have Stanley's chart open./i)).toBeInTheDocument();
    expect(screen.queryByText(/Limitations & Scope/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Scope Note/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Sources & numbers verified/i)).not.toBeInTheDocument();

    const discussResult: AssistantResult = {
      patient_id: "stanley-uuid",
      question: "why might creatinine change?",
      mode: "agent",
      turn_type: "chart_lookup_and_discuss",
      status: "passed_integrity",
      answer: {
        claims: [
          {
            statement: "Earliest blood creatinine is 1.27 mg/dL on 2016-12-25.",
            citations: [{ id: "e53", pointer: "/entry/53/resource/valueQuantity/value" }],
          },
        ],
        clinical_context: "Creatinine shifts can relate to hydration or renal perfusion (general medical context).",
        gaps: [],
      },
    };

    render(
      <AssistantMessage
        result={discussResult}
        onInspectCitation={() => {}}
        onOpenEvidenceGraph={() => {}}
      />,
    );
    expect(screen.getByText(/Chart Facts \(Verified\)/i)).toBeInTheDocument();
    expect(screen.getByText(/General medical reasoning — not a substitute for clinical judgment/i)).toBeInTheDocument();
    expect(screen.getByText(/Creatinine shifts can relate/i)).toBeInTheDocument();

    // Test route navigation closes ArtifactCanvas + PatientRecord tabs work cleanly
    const { default: PatientRecordPage } = await import("@/pages/PatientRecordPage");
    const { default: BenchmarksPage } = await import("@/pages/BenchmarksPage");
    const { Link } = await import("react-router-dom");

    function NavTest() {
      const { inspectCitation } = useWorkspace();
      return (
        <div>
          <Link to="/record/stanley">Go Record</Link>
          <Link to="/benchmarks">Go Benchmarks</Link>
          <Routes>
            <Route
              path="/"
              element={
                <button type="button" onClick={() => inspectCitation("stanley-uuid", 214)}>
                  Open Citation
                </button>
              }
            />
            <Route path="/record/:id" element={<PatientRecordPage />} />
            <Route path="/benchmarks" element={<BenchmarksPage />} />
          </Routes>
        </div>
      );
    }

    render(
      <MemoryRouter initialEntries={["/"]}>
        <WorkspaceShell>
          <NavTest />
        </WorkspaceShell>
      </MemoryRouter>,
    );

    await user.click(screen.getByRole("button", { name: "Open Citation" }));
    expect(screen.getByLabelText("Clinical Source and Evidence Artifact Panel")).toBeInTheDocument();

    // Navigate to Patient Record -> canvas MUST auto-close
    await user.click(screen.getByRole("link", { name: "Go Record" }));
    expect(screen.queryByLabelText("Clinical Source and Evidence Artifact Panel")).not.toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText(/Context Compression Tiers/i)).toBeInTheDocument();
    });

    await user.click(screen.getByRole("radio", { name: "Digital Thread" }));
    await waitFor(() => {
      expect(screen.getByText("Outpatient follow-up visit")).toBeInTheDocument();
    });

    await user.click(screen.getByRole("radio", { name: "FHIR Ontology" }));
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Hide Billing/i })).toBeInTheDocument();
    });

    await user.click(screen.getByRole("link", { name: "Go Benchmarks" }));
    expect(screen.queryByLabelText("Clinical Source and Evidence Artifact Panel")).not.toBeInTheDocument();
  });

  it("uses native <dialog> without redundant role=dialog or aria-modal", () => {
    HTMLDialogElement.prototype.showModal = vi.fn(function (this: HTMLDialogElement) {
      this.open = true;
    });
    HTMLDialogElement.prototype.close = vi.fn(function (this: HTMLDialogElement) {
      this.open = false;
    });
    render(<UploadBundleDialog open={true} onClose={() => {}} onUploaded={() => {}} />);
    const dlg = document.querySelector("dialog");
    expect(dlg).toBeTruthy();
    expect(dlg?.getAttribute("role")).toBeNull();
    expect(dlg?.getAttribute("aria-modal")).toBeNull();
  });

  it("renders persistent Clinical Rail, interactive dual-series chart tooltip, episode timeline, and #cert_N proof inspector", async () => {
    const user = userEvent.setup();

    // 1. Persistent Clinical Glance Rail expands from sticky bar and pre-fills composer / opens source drawer
    render(<App />);
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /1 Cond · 1 Med · 1 Labs/i })).toBeInTheDocument();
    });
    await user.click(screen.getByRole("button", { name: /1 Cond · 1 Med · 1 Labs/i }));
    expect(screen.getByLabelText("Pinned active clinical glance")).toBeInTheDocument();
    expect(screen.getByText("Essential hypertension")).toBeInTheDocument();
    expect(screen.getByText("1.82 mg/dL")).toBeInTheDocument();

    // Clicking "Trend" pre-fills composer cleanly with humanized label + LOINC code
    await user.click(screen.getByRole("button", { name: "Trend" }));
    expect(screen.getByRole("textbox")).toHaveValue(
      "What are the earliest and latest Creatinine (LOINC 38483-4) values, their exact difference, and any same-timestamp collisions?",
    );

    // 2. Declarative Generative UI Blocks (TEMPORAL_SERIES dual-series BP + tooltip, ACTIVE_SNAPSHOT, NEIGHBORHOOD, smart escalation)
    const v15Result: AssistantResult = {
      patient_id: "stanley-uuid",
      question: "Check BP trend, active summary, episode, and clozapine absence.",
      mode: "agent",
      turn_type: "chart_lookup",
      status: "passed_integrity",
      elapsed_seconds: 2.3,
      budget_resolved: 8192,
      token_tiers: { raw_tokens: 641887, packed_tokens: 4120, reduction_vs_raw: 0.994 },
      router: { query_family: "temporal_lab_trend", family_confidence: 0.96 },
      graph_ops: [
        { op: "TEMPORAL_SERIES", weight: 0.5 },
        { op: "CONCEPT_FILTER", weight: 0.5 },
      ],
      verification: {
        initial: { tier1_passed: false, tier2_passed: true, all_passed: false },
        final: { tier1_passed: true, tier2_passed: true, tier3_passed: true, all_passed: true },
        repair_attempts: 1,
      },
      certificate: {
        certificate_text: "[COMPLETENESS CERTIFICATE]\n#cert_2 VERIFIED_ABSENCE CONCEPT_FILTER: scanned=48, matched=0.",
      },
      answer: {
        claims: [
          {
            text: "Blood pressure rose from 122/78 on 2024-01-10T08:00:00Z to 134/84 mm[Hg] on 2025-06-15T09:30:00Z and no clozapine orders exist.",
            citations: [
              { id: "e412", pointer: "/entry/412/resource/component/0/valueQuantity/value" },
              { id: "#cert_2", pointer: "#cert_2/status" },
            ],
          },
        ],
        gaps: ["Routine scope note tucked into trace."],
      },
      citation_previews: {
        e412: {
          kind: "resource",
          id: "e412",
          entry_index: 412,
          pointer: "/entry/412",
          resource_type: "Observation",
          verbalized: "Observation [e412] (final): Blood Pressure — Systolic 134 mm[Hg], Diastolic 84 mm[Hg].",
          tier1_passed: true,
          tier2_passed: true,
          tier3_label: "entailment",
        },
        "#cert_2": {
          kind: "certificate",
          id: "#cert_2",
          status: "VERIFIED_ABSENCE",
          op: "CONCEPT_FILTER",
          verbalized: "0 matches for clozapine across 48 MedicationRequest",
          tier1_passed: true,
          tier2_passed: true,
        },
      },
      ui_blocks: [
        {
          type: "temporal_series_chart",
          id: "series-1",
          cert_id: "#cert_1",
          title: "Blood pressure panel with all children optional",
          unit: "mm[Hg]",
          is_multi_series: true,
          // Intentionally put Diastolic first to confirm clinical Systolic-before-Diastolic ordering
          series: [
            {
              code: "8462-4",
              display: "Diastolic Blood Pressure",
              unit: "mm[Hg]",
              count: 2,
              packed_point_count: 2,
              delta: "6",
              signed_delta: "-3",
              delta_status: "computed",
              direction: "down",
              collisions: [],
              earliest: {
                id: "e100",
                entry_index: 100,
                pointer: "/entry/100/resource/component/1/valueQuantity/value",
                resource_pointer: "/entry/100",
                time: "2024-01-10T08:00:00Z",
                value: "87",
                numeric_value: 87,
                unit: "mm[Hg]",
                code: "8462-4",
                display: "Diastolic Blood Pressure",
                role: "Earliest",
                delta_from_earliest: "0",
                is_collision: false,
                in_pack: true,
                verbalized: "Observation [e100]: Diastolic 87 mm[Hg].",
              },
              latest: {
                id: "e412",
                entry_index: 412,
                pointer: "/entry/412/resource/component/1/valueQuantity/value",
                resource_pointer: "/entry/412",
                time: "2025-06-15T09:30:00Z",
                value: "84",
                numeric_value: 84,
                unit: "mm[Hg]",
                code: "8462-4",
                display: "Diastolic Blood Pressure",
                role: "Latest",
                delta_from_earliest: "-3",
                is_collision: false,
                in_pack: true,
                verbalized: "Observation [e412]: Diastolic 84 mm[Hg].",
              },
              points: [
                {
                  id: "e100",
                  entry_index: 100,
                  pointer: "/entry/100/resource/component/1/valueQuantity/value",
                  resource_pointer: "/entry/100",
                  time: "2024-01-10T08:00:00Z",
                  value: "87",
                  numeric_value: 87,
                  unit: "mm[Hg]",
                  code: "8462-4",
                  display: "Diastolic Blood Pressure",
                  role: "Earliest",
                  delta_from_earliest: "0",
                  is_collision: false,
                  in_pack: true,
                  verbalized: "Observation [e100]: Diastolic 87 mm[Hg].",
                },
                {
                  id: "e412",
                  entry_index: 412,
                  pointer: "/entry/412/resource/component/1/valueQuantity/value",
                  resource_pointer: "/entry/412",
                  time: "2025-06-15T09:30:00Z",
                  value: "84",
                  numeric_value: 84,
                  unit: "mm[Hg]",
                  code: "8462-4",
                  display: "Diastolic Blood Pressure",
                  role: "Latest",
                  delta_from_earliest: "-3",
                  is_collision: false,
                  in_pack: true,
                  verbalized: "Observation [e412]: Diastolic 84 mm[Hg].",
                },
              ],
            },
            {
              code: "8480-6",
              display: "Systolic Blood Pressure",
              unit: "mm[Hg]",
              count: 2,
              packed_point_count: 2,
              delta: "12",
              signed_delta: "+12",
              delta_status: "computed",
              direction: "up",
              collisions: [],
              earliest: {
                id: "e100",
                entry_index: 100,
                pointer: "/entry/100/resource/component/0/valueQuantity/value",
                resource_pointer: "/entry/100",
                time: "2024-01-10T08:00:00Z",
                value: "122",
                numeric_value: 122,
                unit: "mm[Hg]",
                code: "8480-6",
                display: "Systolic Blood Pressure",
                role: "Earliest",
                delta_from_earliest: "0",
                is_collision: false,
                in_pack: true,
                verbalized: "Observation [e100]: Systolic 122 mm[Hg].",
              },
              latest: {
                id: "e412",
                entry_index: 412,
                pointer: "/entry/412/resource/component/0/valueQuantity/value",
                resource_pointer: "/entry/412",
                time: "2025-06-15T09:30:00Z",
                value: "134",
                numeric_value: 134,
                unit: "mm[Hg]",
                code: "8480-6",
                display: "Systolic Blood Pressure",
                role: "Latest",
                delta_from_earliest: "+12",
                is_collision: false,
                in_pack: true,
                verbalized: "Observation [e412]: Systolic 134 mm[Hg].",
              },
              points: [
                {
                  id: "e100",
                  entry_index: 100,
                  pointer: "/entry/100/resource/component/0/valueQuantity/value",
                  resource_pointer: "/entry/100",
                  time: "2024-01-10T08:00:00Z",
                  value: "122",
                  numeric_value: 122,
                  unit: "mm[Hg]",
                  code: "8480-6",
                  display: "Systolic Blood Pressure",
                  role: "Earliest",
                  delta_from_earliest: "0",
                  is_collision: false,
                  in_pack: true,
                  verbalized: "Observation [e100]: Systolic 122 mm[Hg].",
                },
                {
                  id: "e412",
                  entry_index: 412,
                  pointer: "/entry/412/resource/component/0/valueQuantity/value",
                  resource_pointer: "/entry/412",
                  time: "2025-06-15T09:30:00Z",
                  value: "134",
                  numeric_value: 134,
                  unit: "mm[Hg]",
                  code: "8480-6",
                  display: "Systolic Blood Pressure",
                  role: "Latest",
                  delta_from_earliest: "+12",
                  is_collision: false,
                  in_pack: true,
                  verbalized: "Observation [e412]: Systolic 134 mm[Hg].",
                },
              ],
            },
          ],
        },
        {
          type: "active_snapshot_card",
          id: "snapshot-1",
          title: "Active Clinical Snapshot",
          matched_count: 5,
          packed_count: 5,
          sections: {
            allergies: [],
            conditions: [
              {
                id: "e18",
                entry_index: 18,
                pointer: "/entry/18",
                resource_type: "Condition",
                label: "Essential hypertension",
                status: "active",
                is_active: true,
                date: "2021-05-10",
                in_pack: true,
                verbalized: "Condition [e18]: Essential hypertension.",
              },
            ],
            medications: [],
            labs_vitals: [],
            encounters: [],
            notes: [],
          },
        },
        {
          type: "episode_timeline",
          id: "episode-1",
          title: "2-Hop Clinical Episode Timeline",
          matched_count: 3,
          packed_count: 3,
          seeds: [
            {
              id: "e18",
              entry_index: 18,
              pointer: "/entry/18",
              resource_type: "Condition",
              label: "Essential hypertension",
              status: "active",
              date: "2021-05-10",
              in_pack: true,
              verbalized: "Condition [e18]: Essential hypertension.",
            },
          ],
          episodes: [
            {
              encounter: {
                id: "e12",
                entry_index: 12,
                pointer: "/entry/12",
                label: "Outpatient follow-up",
                status: "finished",
                class_code: "AMB",
                date: "2025-06-15",
                end_date: "2025-06-15",
                in_pack: true,
                verbalized: "Encounter [e12]: Outpatient follow-up.",
              },
              total_linked: 1,
              groups: {
                notes: [
                  {
                    id: "e300",
                    entry_index: 300,
                    pointer: "/entry/300",
                    resource_type: "DocumentReference",
                    label: "Progress Note",
                    status: "current",
                    date: "2025-06-15",
                    in_pack: true,
                    verbalized: "DocumentReference [e300]: Progress Note.",
                    preview: "Patient tolerating therapy well with home BP log reviewed.",
                  },
                ],
              },
            },
          ],
          related_records: [],
        },
        {
          type: "proof_certificates",
          id: "proof-certificates",
          certificates: [
            {
              cert_id: "#cert_1",
              op: "TEMPORAL_SERIES",
              status: "COMPLETE",
              scanned_count: 2,
              matched_count: 2,
              packed_count: 2,
              omitted_count: 0,
              scope_summary: "2/2 Blood Pressure series records",
              summary_line: "#cert_1 COMPLETE TEMPORAL_SERIES: matched=2, packed=2.",
            },
            {
              cert_id: "#cert_2",
              op: "CONCEPT_FILTER",
              status: "VERIFIED_ABSENCE",
              scanned_count: 48,
              matched_count: 0,
              packed_count: 0,
              omitted_count: 0,
              scope_summary: "0 matches for clozapine across 48 MedicationRequest",
              summary_line: "#cert_2 VERIFIED_ABSENCE CONCEPT_FILTER: scanned=48, matched=0.",
            },
            {
              cert_id: "#cert_3",
              op: "HYBRID_SEARCH",
              status: "TRUNCATED",
              scanned_count: 500,
              matched_count: 50,
              packed_count: 8,
              omitted_count: 42,
              scope_summary: "8/50 secondary hybrid hits",
              summary_line: "#cert_3 TRUNCATED HYBRID_SEARCH: matched=50, packed=8.",
            },
          ],
        },
      ],
    };

    function V15Harness() {
      const { inspectCitation, inspectCertificate, openEvidenceGraph } = useWorkspace();
      return (
        <AssistantMessage
          result={v15Result}
          onInspectCitation={inspectCitation}
          onInspectCertificate={inspectCertificate}
          onOpenEvidenceGraph={openEvidenceGraph}
        />
      );
    }

    render(
      <MemoryRouter>
        <WorkspaceShell>
          <V15Harness />
        </WorkspaceShell>
      </MemoryRouter>,
    );

    // 2a. Calm 2-line typographic Blood Pressure chart header (no pill soup, Systolic before Diastolic, humanized unit)
    const chartSection = screen.getByRole("region", { name: /Blood Pressure trend chart/i });
    expect(within(chartSection).getByText("Blood Pressure")).toBeInTheDocument();
    expect(within(chartSection).queryByText("Dual-component panel")).not.toBeInTheDocument();
    expect(within(chartSection).getByText("2 readings · Jan 2024 – Jun 2025")).toBeInTheDocument();
    expect(within(chartSection).getByText("134 / 84")).toBeInTheDocument();
    expect(within(chartSection).getByText("mmHg")).toBeInTheDocument();
    expect(within(chartSection).getByText("+12")).toBeInTheDocument();
    expect(within(chartSection).getByText("−3")).toBeInTheDocument();

    // 2b. Solid polylines (no dashed diastolic line) & paired vertical connector stems
    expect(within(chartSection).getAllByTestId("bp-connector-stem")).toHaveLength(2);
    const polylines = Array.from(chartSection.querySelectorAll("polyline"));
    expect(polylines).toHaveLength(2);
    expect(polylines.every((pl) => !pl.getAttribute("stroke-dasharray"))).toBe(true);

    // 2c. Focusing/hovering a data point renders lossless floating tooltip with raw LOINC & UCUM + click hint
    const latestPoint = within(chartSection).getByRole("button", {
      name: /Systolic Blood Pressure: 134 mmHg on Jun 15, 2025/i,
    });
    fireEvent.mouseEnter(latestPoint);
    const chartTooltip = screen.getByRole("tooltip");
    expect(chartTooltip).toHaveTextContent("134 mmHg");
    expect(chartTooltip).toHaveTextContent("LOINC 8480-6");
    expect(chartTooltip).toHaveTextContent("mm[Hg]");
    expect(chartTooltip).toHaveTextContent("Latest");
    expect(chartTooltip).toHaveTextContent("+12 mmHg");
    expect(chartTooltip).toHaveTextContent("Click point to inspect raw FHIR record");

    // 2d. Readable prose dates + humanized units with raw ISO preserved on hover title
    const firstProseDate = screen.getByText("Jan 10, 2024");
    expect(firstProseDate.tagName.toLowerCase()).toBe("time");
    expect(firstProseDate).toHaveAttribute("title", "2024-01-10T08:00:00Z");

    // 2e. Smart Escalation Only: VERIFIED_ABSENCE shown inline; routine COMPLETE, HYBRID_SEARCH TRUNCATED & Scope Notes hidden until Trace opens
    expect(screen.getByText(/0 matches for clozapine across 48 MedicationRequest/i)).toBeInTheDocument();
    expect(screen.queryByText(/2\/2 Blood Pressure series records/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/8\/50 secondary hybrid hits/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Routine scope note tucked into trace/i)).not.toBeInTheDocument();

    // 2f. Single hairline footer shows compact summary + expandable 2 sources tray
    expect(screen.getByText("2/2 BP records")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /2 sources/i }));
    const sourcesTray = screen.getByLabelText("Verified evidence sources");
    expect(within(sourcesTray).getByRole("button", { name: "e412" })).toBeInTheDocument();
    expect(within(sourcesTray).getByRole("button", { name: "#cert_2" })).toBeInTheDocument();

    // 2g. Expanding Trace reveals routine certificates, Scope Notes, and 1-shot repair details cleanly
    await user.click(screen.getByRole("button", { name: /Trace · 2\.3s/i }));
    const traceDrawer = screen.getByLabelText("Proof and routing trace");
    expect(within(traceDrawer).getByText(/2\/2 Blood Pressure series records/i)).toBeInTheDocument();
    expect(within(traceDrawer).getByText(/8\/50 secondary hybrid hits/i)).toBeInTheDocument();
    expect(within(traceDrawer).getByText(/Routine scope note tucked into trace/i)).toBeInTheDocument();
    expect(within(traceDrawer).getByText(/1-shot/i)).toBeInTheDocument();

    // 2h. Clicking escalated #cert_2 strip opens Certificate Proof view in ArtifactCanvas
    await user.click(screen.getByRole("button", { name: /Verified Absence.*#cert_2/i }));
    const panel = await screen.findByLabelText("Clinical Source and Evidence Artifact Panel");
    expect(within(panel).getByText(/#cert_2 · CONCEPT_FILTER/i)).toBeInTheDocument();
    expect(within(panel).getByText("VERIFIED_ABSENCE")).toBeInTheDocument();
  });
});
