export interface LabTrendPoint {
  id: string;
  entry_index: number;
  time: string;
  value: string;
  numeric_value: number;
  is_collision: boolean;
  in_pack?: boolean;
}

export interface LabTrendSeries {
  code?: string;
  display?: string;
  unit_code?: string;
  count: number;
  packed_point_count?: number;
  earliest?: { id: string; entry_index: number; value: string; unit_code: string; time: string };
  latest?: { id: string; entry_index: number; value: string; unit_code: string; time: string };
  delta?: string | null;
  delta_status?: string;
  collisions: Array<{
    kind: string;
    time: string;
    evidence_ids: string[];
    entries: number[];
    values: string[];
    unit_code: string;
  }>;
  points: LabTrendPoint[];
}

export interface MedSafetyItem {
  id: string;
  entry_index: number;
  resource_type: string;
  name: string;
  status: string;
  date: string;
  code?: string | null;
}

export interface MedSafetyWidget {
  scanned_meds: number;
  scanned_med_requests?: number;
  scanned_total_records?: number;
  total_matched?: number;
  packed_count?: number;
  unpacked_count?: number;
  matched_meds: number;
  verified_true_negative: boolean;
  allergy_count: number;
  raw_allergy_count: number;
  matched_items: MedSafetyItem[];
  omitted_items?: MedSafetyItem[];
}

export interface UiWidgets {
  lab_trends?: LabTrendSeries[];
  med_safety?: MedSafetyWidget | null;
  evidence_strip?: {
    total_packed: number;
    counts_by_type: Record<string, number>;
  };
}

export interface ClinicalAllergyItem {
  id: string;
  entry_index: number;
  pointer: string;
  label: string;
  criticality: string;
  clinical_status: string;
  verification_status: string;
  reaction?: string | null;
  date: string;
  verbalized: string;
}

export interface ClinicalConditionItem {
  id: string;
  entry_index: number;
  pointer: string;
  label: string;
  status: string;
  is_active: boolean;
  date: string;
  code?: string | null;
  verbalized: string;
}

export interface ClinicalMedicationItem {
  id: string;
  entry_index: number;
  pointer: string;
  label: string;
  resource_type: string;
  status: string;
  is_active: boolean;
  dosage?: string | null;
  date: string;
  code?: string | null;
  verbalized: string;
}

export interface ClinicalVitalLabItem {
  id: string;
  entry_index: number;
  pointer: string;
  label: string;
  code?: string | null;
  value: string;
  unit: string;
  value_display: string;
  date: string;
  series_count: number;
  has_collision: boolean;
  verbalized: string;
}

export interface ClinicalEncounterItem {
  id: string;
  entry_index: number;
  pointer: string;
  label: string;
  status: string;
  class_code: string;
  date: string;
  end_date: string;
  verbalized: string;
}

export interface ClinicalSnapshot {
  schema: string;
  identity: {
    patient_id: string;
    alias?: string | null;
    name: string;
    age?: number | null;
    gender: string;
    birth_date?: string | null;
    source: "Synthea" | "MIMIC-IV" | "Uploaded" | string;
    split: string;
    total_resources: number;
    indexed_resources: number;
    excluded_resources: number;
    raw_tokens: number;
    source_sha256: string;
    patient_entry_index?: number | null;
    patient_pointer?: string | null;
    patient_verbalized?: string | null;
  };
  allergies: {
    verified_zero: boolean;
    total_count: number;
    high_criticality_count: number;
    items: ClinicalAllergyItem[];
  };
  active_conditions: {
    total_count: number;
    active_count: number;
    items: ClinicalConditionItem[];
  };
  active_medications: {
    total_count: number;
    active_count: number;
    items: ClinicalMedicationItem[];
  };
  latest_vitals_labs: {
    total_series: number;
    items: ClinicalVitalLabItem[];
  };
  recent_encounters: {
    total_count: number;
    items: ClinicalEncounterItem[];
  };
}

export interface TemporalSeriesPoint {
  id: string;
  entry_index: number;
  pointer: string;
  resource_pointer: string;
  time: string;
  value: string;
  numeric_value: number;
  unit: string;
  code: string;
  display: string;
  role: "Earliest" | "Latest" | "Same-Time Collision" | "Intermediate";
  delta_from_earliest: string;
  is_collision: boolean;
  in_pack: boolean;
  verbalized: string;
}

export interface TemporalSeriesData {
  code: string;
  display: string;
  unit: string;
  count: number;
  packed_point_count: number;
  earliest: TemporalSeriesPoint;
  latest: TemporalSeriesPoint;
  delta?: string | null;
  signed_delta?: string | null;
  delta_status: string;
  direction: "up" | "down" | "flat" | "unavailable";
  collisions: Array<{
    time: string;
    entries: number[];
    evidence_ids: string[];
    values: string[];
    unit: string;
  }>;
  points: TemporalSeriesPoint[];
}

export interface TemporalSeriesChartBlock {
  type: "temporal_series_chart";
  id: string;
  cert_id?: string | null;
  title: string;
  unit: string;
  is_multi_series: boolean;
  series: TemporalSeriesData[];
}

export interface SnapshotSectionItem {
  id: string;
  entry_index: number;
  pointer: string;
  resource_type: string;
  label: string;
  status: string;
  is_active: boolean;
  value?: string | null;
  date: string;
  code?: string | null;
  in_pack: boolean;
  verbalized: string;
  criticality?: string;
  reaction?: string | null;
  dosage?: string | null;
  class_code?: string;
  preview?: string | null;
}

export interface ActiveSnapshotCardBlock {
  type: "active_snapshot_card";
  id: string;
  cert_id?: string | null;
  title: string;
  matched_count: number;
  packed_count: number;
  sections: {
    allergies: SnapshotSectionItem[];
    conditions: SnapshotSectionItem[];
    medications: SnapshotSectionItem[];
    labs_vitals: SnapshotSectionItem[];
    encounters: SnapshotSectionItem[];
    notes: SnapshotSectionItem[];
  };
}

export interface EpisodeChildItem {
  id: string;
  entry_index: number;
  pointer: string;
  resource_type: string;
  label: string;
  status: string;
  value?: string | null;
  date: string;
  in_pack: boolean;
  verbalized: string;
  preview?: string | null;
}

export interface EpisodeTimelineBlock {
  type: "episode_timeline";
  id: string;
  cert_id?: string | null;
  title: string;
  matched_count: number;
  packed_count: number;
  seeds: EpisodeChildItem[];
  episodes: Array<{
    encounter: {
      id: string;
      entry_index: number;
      pointer: string;
      label: string;
      status: string;
      class_code: string;
      date: string;
      end_date: string;
      in_pack: boolean;
      verbalized: string;
    };
    total_linked: number;
    groups: Record<string, EpisodeChildItem[]>;
  }>;
  related_records: EpisodeChildItem[];
}

export interface ProofCertificateItem {
  cert_id: string;
  op: string;
  status: "VERIFIED_ABSENCE" | "COMPLETE" | "TRUNCATED" | string;
  scanned_count?: number | null;
  matched_count: number;
  packed_count: number;
  omitted_count: number;
  omitted_by_type?: Record<string, number>;
  raw_counts_by_type?: Record<string, number> | null;
  params?: Record<string, any>;
  scope_summary: string;
  summary_line: string;
}

export interface ProofCertificatesBlock {
  type: "proof_certificates";
  id: string;
  certificates: ProofCertificateItem[];
}

export type DeclarativeUiBlock =
  | TemporalSeriesChartBlock
  | ActiveSnapshotCardBlock
  | EpisodeTimelineBlock
  | ProofCertificatesBlock;

export interface CitationPreview {
  kind: "resource" | "certificate";
  id: string;
  entry_index?: number;
  pointer?: string;
  resource_type?: string;
  date?: string;
  status?: string;
  op?: string;
  verbalized: string;
  summary_line?: string;
  tier1_passed: boolean;
  tier2_passed: boolean;
  tier3_label?: string | null;
  tier3_entailment?: number | null;
  tier3_contradiction?: number | null;
}

export interface PatientListItem {
  patient_id: string;
  alias: string | null;
  name: string;
  filename: string;
  sha256: string;
  split: "development" | "evaluation" | "uploaded" | "mimic" | "unknown";
  source?: "Synthea" | "MIMIC-IV" | "Uploaded" | string;
  resources: number;
  raw_tokens: number;
  minified_tokens: number;
  decoded_note_tokens: number;
  encounter_days: number;
  medication_requests: number;
  allergies: number;
  different_value_groups: number;
  overflows_128k: boolean;
}

export interface PatientOverview {
  patient: PatientListItem;
  safety_context: {
    demographics: string;
    allergy_count: number;
    raw_allergy_count: number;
    allergy_entries: number[];
    banner_text: string;
  };
  coverage: {
    raw_bundle_type_counts: Record<string, number>;
    included_counts: Record<string, number>;
    excluded_counts: Record<string, number>;
    indexed_total: number;
    excluded_total: number;
  };
  token_tiers: {
    raw_tokens: number;
    minified_tokens: number;
    v2_compressed_est_tokens: number;
    overflows_128k_raw: boolean;
    overflows_128k_v2_est: boolean;
  };
  timeline: {
    earliest_date: string | null;
    latest_date: string | null;
  };
  clinical_snapshot?: ClinicalSnapshot | null;
  suggested_questions: Array<{
    family: string;
    label: string;
    question: string;
  }>;
}

export interface ResourceRow {
  entry_index: number;
  id: string;
  resource_type: string;
  date: string | null;
  summary: string;
  value: string | null;
  code: string | null;
  indexed: boolean;
}

export interface SourceInspection {
  patient_id: string;
  entry_index: number;
  id: string;
  resource_type?: string | null;
  pointer: string;
  requested_pointer?: string | null;
  resolved_value?: unknown;
  verbalized?: string | null;
  decoded_attachments?: Array<{ pointer: string; content_type?: string; text: string }>;
  source_sha256: string;
  entry: {
    fullUrl?: string;
    resource: Record<string, unknown>;
  };
}

export interface GraphNode {
  id: string;
  entry_index: number;
  resource_type: string;
  label: string;
  summary: string;
  date: string | null;
  value: string | null;
  code?: string | null;
  indexed?: boolean;
  cited?: boolean;
  is_center?: boolean;
}

export interface GraphEdge {
  source: string;
  target: string;
  label: string;
}

export interface PatientGraph {
  patient_id: string;
  total_bundle_entries: number;
  shown_nodes: number;
  truncated: boolean;
  counts_by_type: Record<string, number>;
  nodes: GraphNode[];
  edges: GraphEdge[];
}

export interface OntologyData {
  cohort_patients: number;
  total_occurrences: number;
  total_standalone_tokens: number;
  indexed_types_count: number;
  unindexed_types_count: number;
  nodes: Array<{
    id: string;
    label: string;
    group: "indexed_core_v1" | "indexed_clinical_v2" | "unindexed_option_a";
    indexed_by_default: boolean;
    count: number;
    standalone_minified_tokens: number;
    token_share_pct: number;
    description: string;
  }>;
  edges: Array<{
    source: string;
    target: string;
    label: string;
    description: string;
  }>;
}

export interface TimelineItem {
  id: string;
  entry_index: number;
  resource_type: string;
  summary: string;
  value?: string | null;
  date: string;
  code?: string | null;
}

export interface TimelineEncounter {
  id: string;
  entry_index: number;
  resource_type: "Encounter";
  summary: string;
  date: string;
  end_date: string;
  status: string;
  class_code: string;
  total_linked: number;
  counts_by_type: Record<string, number>;
  groups: Record<string, TimelineItem[]>;
  subgraph: { nodes: GraphNode[]; edges: GraphEdge[] };
}

export interface PatientTimeline {
  patient_id: string;
  patient_name: string;
  encounters_count: number;
  encounters: TimelineEncounter[];
  unlinked_count: number;
  unlinked: TimelineItem[];
}

export interface CitationRef {
  id?: string;
  pointer?: string;
  value?: unknown;
  fields?: string[];
}

export interface AssistantResult {
  session_id?: string;
  thread_id?: string;
  task_id?: string;
  mode?: string;
  turn_type?:
    | "conversational"
    | "clinical_followup"
    | "chart_query"
    | "direct_chat"
    | "chart_lookup"
    | "chart_lookup_and_discuss";
  rewritten_question?: string | null;
  route_decision?: Record<string, any>;
  arm?: string;
  patient_id: string;
  patient_name?: string;
  question: string;
  budget_requested?: string;
  budget_resolved?: number;
  status: string;
  elapsed_seconds?: number;
  router?: Record<string, any>;
  plan?: Record<string, any>;
  graph_ops?: Array<{ op: string; params?: Record<string, any>; weight?: number; rationale?: string }>;
  tool_trace?: Array<Record<string, any>>;
  audit_summary?: { headline: string; steps: string[] };
  safety_context?: Record<string, any>;
  certificate?: {
    certificate_text?: string;
    operator_certificates?: ProofCertificateItem[];
    [k: string]: any;
  } | null;
  certificate_text?: string;
  verification?: Record<string, any>;
  token_tiers?: Record<string, any>;
  provider_cost_upper_estimate_usd?: number | null;
  answer?: {
    claims?: Array<{ text?: string; statement?: string; citations?: CitationRef[] }>;
    clinical_context?: string;
    clinical_context_unverified?: boolean;
    gaps?: string[];
  };
  ui_blocks?: DeclarativeUiBlock[] | null;
  citation_previews?: Record<string, CitationPreview> | null;
  ui_widgets?: UiWidgets | null;
  evidence_graph?: { nodes: GraphNode[]; edges: GraphEdge[] } | null;
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data?.error || `HTTP ${res.status}`);
  }
  return data as T;
}

export const api = {
  listPatients: (split = "all", q = "") =>
    fetchJson<{ patients: PatientListItem[] }>(
      `/api/patients?split=${encodeURIComponent(split)}&q=${encodeURIComponent(q)}`,
    ),

  getPatientOverview: (id: string) =>
    fetchJson<PatientOverview>(`/api/patients/${encodeURIComponent(id)}/overview`),

  getPatientSnapshot: (id: string) =>
    fetchJson<ClinicalSnapshot>(`/api/patients/${encodeURIComponent(id)}/snapshot`),

  listPatientResources: (id: string, type = "all", q = "", offset = 0, limit = 50) =>
    fetchJson<{ total: number; offset: number; limit: number; items: ResourceRow[] }>(
      `/api/patients/${encodeURIComponent(id)}/resources?type=${encodeURIComponent(type)}&q=${encodeURIComponent(q)}&offset=${offset}&limit=${limit}`,
    ),

  getSourceEntry: (id: string, entryIndex: number, pointer?: string) =>
    fetchJson<SourceInspection>(
      `/api/patients/${encodeURIComponent(id)}/source?entry=${entryIndex}${pointer ? `&pointer=${encodeURIComponent(pointer)}` : ""}`,
    ),

  getPatientGraph: (id: string, types?: string[], focus?: number) => {
    const qs = new URLSearchParams();
    if (types && types.length) qs.set("types", types.join(","));
    if (focus !== undefined) qs.set("focus", String(focus));
    return fetchJson<PatientGraph>(`/api/patients/${encodeURIComponent(id)}/graph?${qs.toString()}`);
  },

  getPatientTimeline: (id: string) =>
    fetchJson<PatientTimeline>(`/api/patients/${encodeURIComponent(id)}/timeline`),

  getOntology: () => fetchJson<OntologyData>("/api/ontology"),

  getBenchmarks: () => fetchJson<Record<string, any>>("/api/benchmarks"),

  getSavedRuns: (arm = "arm2_agent_4k_v8", subtype = "all", q = "", limit = 60) =>
    fetchJson<{ arm: string; available_arms: string[]; total: number; items: AssistantResult[] }>(
      `/api/runs?arm=${encodeURIComponent(arm)}&subtype=${encodeURIComponent(subtype)}&q=${encodeURIComponent(q)}&limit=${limit}`,
    ),

  getSystemStatus: () => fetchJson<Record<string, any>>("/api/system"),

  uploadBundle: (filename: string, content: string) =>
    fetchJson<{ patient: PatientListItem }>("/api/upload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename, content }),
    }),

  async streamQuery(
    payload: {
      patient_id: string;
      question: string;
      mode: string;
      budget: string;
      thread_id?: string;
      history?: Array<{ role: "user" | "assistant"; content: string }>;
    },
    onEvent: (eventName: string, data: any) => void,
    signal?: AbortSignal,
  ): Promise<void> {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
    if (!res.ok) {
      const errJson = await res.json().catch(() => ({}));
      throw new Error(errJson?.error || `Stream HTTP ${res.status}`);
    }
    if (!res.body) throw new Error("Response stream unavailable");

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() || "";
      for (const blk of blocks) {
        if (!blk.trim()) continue;
        let evName = "message";
        const dataLines: string[] = [];
        for (const line of blk.split("\n")) {
          if (line.startsWith("event:")) evName = line.slice(6).trim();
          else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
        }
        if (dataLines.length) {
          try {
            onEvent(evName, JSON.parse(dataLines.join("\n")));
          } catch {
            onEvent(evName, { raw: dataLines.join("\n") });
          }
        }
      }
    }
  },
};
