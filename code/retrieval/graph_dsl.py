from collections import Counter
from dataclasses import dataclass, field
import math
import re

import numpy as np

from data_eda.normalize import BILLING_ADMIN_TYPES
from retrieval.fhir_graph import PatientTemporalGraph, _extract_concept_label, _parse_iso_timestamp
from retrieval.fhir_tools import (
    _compile_word_boundary_patterns,
    _matches_word_boundary_values,
)
from retrieval.retrieval import BM25, rank_resources, reciprocal_rank_fusion


VALID_GRAPH_OPS = (
    "ACTIVE_SNAPSHOT",
    "TEMPORAL_SERIES",
    "NEIGHBORHOOD",
    "CONCEPT_FILTER",
    "HYBRID_SEARCH",
    "UNINDEXED_SCAN",
)

_CODE_TOKEN_RE = re.compile(r"\b\d{3,8}-\d\b")
_EXPLICIT_CODE_LABEL_RE = re.compile(r"\b(?:loinc|code)\s+([A-Za-z0-9][A-Za-z0-9._-]{2,15})\b", re.I)
_EXPLICIT_PASCAL_RTYPE_RE = re.compile(
    r"\b("
    r"AllergyIntolerance|CarePlan|CareTeam|DiagnosticReport|DocumentReference|"
    r"FamilyMemberHistory|ImagingStudy|Immunization|MedicationAdministration|"
    r"MedicationRequest|NutritionOrder|Observation|Procedure|ServiceRequest|"
    r"SupplyDelivery|Device"
    r")\b"
)
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]*")

# Generic query syntax/framing words excluded when extracting clinical entity terms (no clinical codes hardcoded).
_GENERIC_QUERY_STOPWORDS = frozenset({
    "a", "active", "administered", "administration", "all", "allergies", "allergy", "along", "an",
    "analyze", "and", "any", "are", "around", "across", "associated", "baseline", "been", "between",
    "both", "brief", "bundle", "by", "capturing", "care", "categories", "category", "change", "chart",
    "check", "chronic", "chronologically", "clinical", "code", "codes", "collisions", "complete",
    "compile", "compute", "concise", "condition", "conditions", "confirm", "conflicting", "connect",
    "covering", "current", "date", "dates", "deliver", "delta", "demographics", "details", "diagnoses",
    "diagnosis", "difference", "directly", "discrepancies", "dispensed", "documented", "does", "drug",
    "drugs", "earliest", "encounter", "encounters", "entries", "entry", "environmental", "episode",
    "ever", "exact", "exist", "explain", "fhir", "final", "first", "five", "for", "from", "gaps",
    "give", "handoff", "has", "have", "history", "how", "icu", "identical", "identifiers", "identify",
    "in", "including", "inpatient", "inpatient-to-outpatient", "inspect", "into", "is", "key", "labs",
    "last", "latest", "linked", "list", "loinc", "major", "many", "map", "measurements", "medical",
    "medication", "medications", "modalities", "modality", "most", "names", "net", "note", "notes",
    "numerical", "observations", "of", "on", "or", "ordered", "out", "outpatient", "overall", "overview",
    "patient", "patients", "periods", "pre", "pre-visit", "prescribed", "prescription", "prescriptions",
    "profile", "procedure", "procedures", "raw", "readings", "recent", "record", "recorded", "records",
    "report", "reports", "results", "review", "same", "share", "show", "status", "statuses", "structured",
    "studies", "study", "summarize", "summary", "takeaways", "that", "the", "their", "therapy", "there",
    "they", "this", "time", "timestamp", "timestamps", "to", "total", "trace", "trend", "ucum",
    "unindexed", "unit", "units", "vaccine", "vaccines", "value", "values", "visit", "visits", "was",
    "were", "what", "when", "whether", "which", "with",
})

# Narrower framing-only stopword list for episode seed matching so clinical terms like 'medication review' remain intact.
_EPISODE_SEED_STOPWORDS = frozenset({
    "a", "all", "along", "and", "around", "associated", "by", "clinical", "condition", "conditions",
    "connect", "diagnosis", "diagnostic", "directly", "documentreference", "encounters", "episode",
    "for", "in", "linked", "map", "medications", "notes", "of", "on", "or", "out", "prescriptions",
    "procedures", "reports", "that", "the", "this", "to", "trace", "visits", "what", "which", "with",
})

# Generic mapping from natural-language FHIR resource mentions to standard FHIR R4 resourceType names.
_RESOURCE_MENTION_PATTERNS = (
    ("AllergyIntolerance", re.compile(r"\b(allergyintolerance|allerg(?:y|ies))\b", re.I)),
    ("MedicationRequest", re.compile(r"\b(medicationrequest|medication|medications|prescription|prescriptions|drug|drugs|rx|ordered|prescribed)\b", re.I)),
    ("Condition", re.compile(r"\b(condition|conditions|diagnosis|diagnoses|disorder|problem|problems)\b", re.I)),
    ("Encounter", re.compile(r"\b(encounter|encounters|visit|visits|admission|hospitalization)\b", re.I)),
    ("Procedure", re.compile(r"\b(procedure|procedures|surgery|surgical)\b", re.I)),
    ("Observation", re.compile(r"\b(observation|observations|lab|labs|vital|vitals|ucum|loinc)\b", re.I)),
    ("DiagnosticReport", re.compile(r"\b(diagnosticreport|diagnostic\s+reports?)\b", re.I)),
    ("DocumentReference", re.compile(r"\b(documentreference|clinical\s+notes?|notes?|discharge\s+summar(?:y|ies))\b", re.I)),
    ("Immunization", re.compile(r"\b(immunizations?|vaccinations?|vaccines?)\b", re.I)),
    ("ImagingStudy", re.compile(r"\b(imagingstud(?:y|ies)|imaging|modalit(?:y|ies)|radiology)\b", re.I)),
    ("Device", re.compile(r"\b(devices?|implants?)\b", re.I)),
    ("CarePlan", re.compile(r"\b(careplans?|care\s+plans?)\b", re.I)),
    ("CareTeam", re.compile(r"\b(careteams?|care\s+teams?)\b", re.I)),
    ("SupplyDelivery", re.compile(r"\b(supplydeliver(?:y|ies)|supplies)\b", re.I)),
    ("ServiceRequest", re.compile(r"\b(servicerequests?|service\s+requests?)\b", re.I)),
    ("NutritionOrder", re.compile(r"\b(nutritionorders?|nutrition\s+orders?|diet)\b", re.I)),
    ("Claim", re.compile(r"\b(claims?|billing)\b", re.I)),
    ("ExplanationOfBenefit", re.compile(r"\b(explanationofbenefit|eobs?|benefit)\b", re.I)),
    ("Provenance", re.compile(r"\b(provenance)\b", re.I)),
    ("FamilyMemberHistory", re.compile(r"\b(familymemberhistory|family\s+history)\b", re.I)),
)

_EPISODE_TRACE_CUE_RE = re.compile(
    r"\b(episode|trace\s+linked|map\s+out|connect\s+directly|along\s+with\s+associated|around\b.*\bdiagnosis)\b",
    re.I,
)
_NARRATIVE_CUE_RE = re.compile(
    r"\b(note|notes|narrative|handoff|summary|summarize|overview|brief|why|explain|discuss|assessment|plan)\b",
    re.I,
)


@dataclass(slots=True)
class GraphOp:
    op: str
    params: dict = field(default_factory=dict)
    weight: float = 1.0
    rationale: str = ""

    def __post_init__(self):
        if self.op not in VALID_GRAPH_OPS:
            raise ValueError(f"Unsupported GraphOp: {self.op!r}. Expected one of {VALID_GRAPH_OPS}")
        if not isinstance(self.params, dict):
            raise ValueError("GraphOp.params must be a dict")
        self.weight = max(float(self.weight), 0.05)

    def to_dict(self) -> dict:
        return {
            "op": self.op,
            "params": dict(self.params),
            "weight": round(self.weight, 4),
            "rationale": self.rationale,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "GraphOp":
        if not isinstance(raw, dict):
            raise ValueError("GraphOp must be deserialized from a JSON object")
        return cls(
            op=str(raw.get("op") or "").strip(),
            params=dict(raw.get("params") or {}),
            weight=float(raw.get("weight", 1.0)),
            rationale=str(raw.get("rationale") or ""),
        )


@dataclass(slots=True)
class GraphOpResult:
    op_index: int
    cert_id: str
    op: str
    params: dict
    weight: float
    priority_entries: list[int]
    supporting_entries: list[int]
    matched_entries: list[int]
    scanned_count: int | None = None
    pillars: dict[str, list[int]] | None = None
    series_summaries: list[dict] = field(default_factory=list)
    used_dense: bool = False
    raw_counts_by_type: dict | None = None


def extract_query_terms(question: str) -> list[str]:
    """Extract content-bearing clinical/entity tokens from a question without hardcoded medical dictionaries."""
    out = []
    seen = set()
    for m in _WORD_RE.finditer(question or ""):
        raw = m.group(0).strip(".,;:()[]'\"")
        low = raw.lower()
        if len(low) < 3 and not any(ch.isdigit() for ch in low):
            continue
        if low in _GENERIC_QUERY_STOPWORDS:
            continue
        # Exclude bare FHIR resourceType names when extracting entity filter terms
        if low in {rt.lower() for rt, _ in _RESOURCE_MENTION_PATTERNS}:
            continue
        if low not in seen:
            seen.add(low)
            out.append(raw)
    return out


def detect_mentioned_resource_types(question: str, graph: PatientTemporalGraph | None = None) -> list[str]:
    """Detect FHIR R4 resource types explicitly referenced in the question (including unseen graph types)."""
    mentioned = []
    q = question or ""
    for rtype, pat in _RESOURCE_MENTION_PATTERNS:
        if pat.search(q):
            mentioned.append(rtype)
    if graph is not None:
        graph_types = {n.resource_type for n in graph.nodes.values()}
        for rt in sorted(graph_types):
            if rt not in mentioned and re.search(rf"\b{re.escape(rt)}s?\b", q, re.I):
                mentioned.append(rt)
    return mentioned


def compile_deterministic_plan(
    question: str,
    router_pred: dict | None,
    graph: PatientTemporalGraph,
) -> list[GraphOp]:
    """Deterministically compile a natural-language clinical question + QueryRouter hint into composable GraphOps ($0)."""
    rpred = router_pred or {}
    active_fams = list(rpred.get("predicted_families") or [])
    if not active_fams and rpred.get("query_family"):
        active_fams = [rpred["query_family"]]
    if not active_fams:
        active_fams = ["open_clinical_summary"]

    fam_set = set(active_fams)
    is_multi = bool(rpred.get("is_multi_intent")) or len(fam_set) > 1
    low_conf = bool(rpred.get("fallback_to_hybrid")) or float(rpred.get("family_confidence", 0.0)) < 0.65

    explicit_codes = sorted(
        set(_CODE_TOKEN_RE.findall(question or ""))
        | set(_EXPLICIT_CODE_LABEL_RE.findall(question or ""))
    )
    entity_terms = extract_query_terms(question)
    mentioned_types = detect_mentioned_resource_types(question, graph)
    pred_types = list(rpred.get("predicted_resource_types") or [])

    ops: list[GraphOp] = []
    added_hybrid = False

    # 1) Unindexed / Billing / Provenance intent
    billing_mentioned = [rt for rt in mentioned_types if rt in BILLING_ADMIN_TYPES or rt == "FamilyMemberHistory"]
    if "unindexed_option_a" in fam_set or billing_mentioned:
        scan_types = billing_mentioned or sorted(BILLING_ADMIN_TYPES)
        ops.append(
            GraphOp(
                op="UNINDEXED_SCAN",
                params={"resource_types": scan_types, "terms": None, "limit": 24},
                weight=0.55 if is_multi else 1.0,
                rationale="Scan unindexed/billing/raw bundle records with boundary preservation.",
            )
        )

    # 1b) Explicit single-resource-type clinical inventory/review (e.g. CarePlan, Device, ImagingStudy,
    #     DocumentReference, Immunization, ServiceRequest, or recent Observation listing without trend cues)
    q_low = (question or "").lower()
    has_trend_cue = bool(explicit_codes) or any(
        w in q_low for w in ("earliest", "delta", "difference", "numerical change", "overall change", "same-timestamp", "conflicting")
    )
    is_episode_cue = bool(_EPISODE_TRACE_CUE_RE.search(question or ""))
    explicit_pascal_types = list(dict.fromkeys(_EXPLICIT_PASCAL_RTYPE_RE.findall(question or "")))
    single_clinical_types = [
        rt for rt in mentioned_types
        if rt not in {"Condition", "Encounter", "Patient"} and rt not in BILLING_ADMIN_TYPES
    ]
    chosen_single_rt = None
    if len(explicit_pascal_types) == 1 and not is_episode_cue:
        cand_rt = explicit_pascal_types[0]
        if not (cand_rt == "Observation" and (has_trend_cue or entity_terms)):
            chosen_single_rt = cand_rt
    elif (
        len(mentioned_types) == 1
        and len(single_clinical_types) == 1
        and not is_episode_cue
        and not (single_clinical_types[0] == "Observation" and (has_trend_cue or entity_terms))
    ):
        chosen_single_rt = single_clinical_types[0]

    if not ops and chosen_single_rt is not None:
        r_scope = (
            ["MedicationRequest", "Medication", "MedicationAdministration"]
            if chosen_single_rt == "MedicationRequest"
            else [chosen_single_rt]
        )
        ops.append(
            GraphOp(
                op="CONCEPT_FILTER",
                params={"resource_types": r_scope, "terms": entity_terms or None, "limit": 20},
                weight=0.92,
                rationale=f"Scan {chosen_single_rt} records newest-first.",
            )
        )
        ops.append(
            GraphOp(
                op="HYBRID_SEARCH",
                params={"query": question, "resource_types": r_scope, "top_k": 15, "expand_hops": 0},
                weight=0.08,
                rationale=f"Semantic+BM25 ranking over verbalized {chosen_single_rt} records.",
            )
        )
        return ops

    # 2) Open Clinical Summary intent -> Quota-stratified Active Snapshot + Hybrid narrative search
    #    When broad chart summary is requested without specific entity/LOINC filters, ACTIVE_SNAPSHOT already
    #    covers demographics, allergies, active/recent medications, conditions, encounters, and notes.
    is_broad_summary = (
        "open_clinical_summary" in fam_set
        and not explicit_pascal_types
        and len(mentioned_types) != 1
        and not explicit_codes
        and not entity_terms
        and not billing_mentioned
    )
    if "open_clinical_summary" in fam_set:
        ops.append(
            GraphOp(
                op="ACTIVE_SNAPSHOT",
                params={"max_per_category": 6, "recent_encounters": 4, "max_latest_observations": 6},
                weight=0.95 if is_broad_summary else 0.70,
                rationale="Project active conditions, medications, allergies, recent encounters, and notes.",
            )
        )
        ops.append(
            GraphOp(
                op="HYBRID_SEARCH",
                params={"query": question, "resource_types": None, "top_k": 12, "expand_hops": 0},
                weight=0.05 if is_broad_summary else 0.25,
                rationale="Supplement active clinical snapshot with query-relevant semantic+BM25 hits.",
            )
        )
        added_hybrid = True
        if is_broad_summary:
            return ops

    # 3) Temporal Lab / Vital Series intent
    if "temporal_lab_trend" in fam_set:
        # Distinguish "recent Observation records" listing from longitudinal series trend
        recent_obs_only = (
            not explicit_codes
            and not entity_terms
            and mentioned_types == ["Observation"]
            and "earliest" not in (question or "").lower()
            and "delta" not in (question or "").lower()
        )
        if recent_obs_only:
            ops.append(
                GraphOp(
                    op="CONCEPT_FILTER",
                    params={"resource_types": ["Observation"], "terms": None, "limit": 20},
                    weight=0.90,
                    rationale="Scan recent Observation records newest-first.",
                )
            )
        else:
            ops.append(
                GraphOp(
                    op="TEMPORAL_SERIES",
                    params={
                        "codes": explicit_codes or None,
                        "query_terms": entity_terms or None,
                        "max_series": 4,
                        "include_all_readings": True,
                    },
                    weight=0.85 if not is_multi else 0.45,
                    rationale="Extract chronological numeric series, exact Decimal deltas, and same-timestamp collisions.",
                )
            )
        if not explicit_codes:
            ops.append(
                GraphOp(
                    op="HYBRID_SEARCH",
                    params={
                        "query": question,
                        "resource_types": ["Observation", "DiagnosticReport"],
                        "top_k": 12,
                        "expand_hops": 0,
                    },
                    weight=0.15,
                    rationale="Semantic+BM25 backup for lab/vital terminology matching.",
                )
            )
            added_hybrid = True

    # 4) Medication / Allergy / Immunization intent
    if "medication_allergy_check" in fam_set:
        only_imm = (
            ("Immunization" in mentioned_types or pred_types == ["Immunization"])
            and "MedicationRequest" not in mentioned_types
            and "AllergyIntolerance" not in mentioned_types
        )
        if only_imm:
            ops.append(
                GraphOp(
                    op="CONCEPT_FILTER",
                    params={"resource_types": ["Immunization"], "terms": entity_terms or None, "limit": 20},
                    weight=0.90,
                    rationale="Scan recorded Immunization entries newest-first.",
                )
            )
            ops.append(
                GraphOp(
                    op="HYBRID_SEARCH",
                    params={"query": question, "resource_types": ["Immunization"], "top_k": 15, "expand_hops": 0},
                    weight=0.10,
                    rationale="Semantic+BM25 Immunization fallback.",
                )
            )
            added_hybrid = True
        else:
            ops.append(
                GraphOp(
                    op="CONCEPT_FILTER",
                    params={"resource_types": ["AllergyIntolerance"], "terms": None, "limit": 20},
                    weight=0.22,
                    rationale="Exhaustive AllergyIntolerance check with verified absence certificate.",
                )
            )
            med_scope = [
                "MedicationRequest",
                "Medication",
                "MedicationAdministration",
                "MedicationDispense",
                "MedicationStatement",
            ]
            ops.append(
                GraphOp(
                    op="CONCEPT_FILTER",
                    params={"resource_types": med_scope, "terms": entity_terms or None, "limit": 24},
                    weight=0.43,
                    rationale="Lexical scan over medication orders/administrations with verified absence receipt.",
                )
            )
            ops.append(
                GraphOp(
                    op="HYBRID_SEARCH",
                    params={"query": question, "resource_types": med_scope + ["AllergyIntolerance"], "top_k": 14, "expand_hops": 0},
                    weight=0.35,
                    rationale="Dense+BM25 search over verbalized medication nodes for brand/INN synonym recall.",
                )
            )
            added_hybrid = True

    # 5) Condition Episode Join OR Targeted Clinical Type Review
    if "condition_episode_join" in fam_set:
        is_episode_trace = bool(_EPISODE_TRACE_CUE_RE.search(question or "")) or (
            "Condition" in mentioned_types and ("Encounter" in mentioned_types or len(mentioned_types) >= 2)
        )
        non_episode_single_types = [
            rt for rt in mentioned_types
            if rt not in {"Condition", "Encounter", "Patient"} and rt not in BILLING_ADMIN_TYPES
        ]
        if not is_episode_trace and len(non_episode_single_types) == 1 and "Condition" not in mentioned_types:
            target_rt = non_episode_single_types[0]
            ops.append(
                GraphOp(
                    op="CONCEPT_FILTER",
                    params={"resource_types": [target_rt], "terms": entity_terms or None, "limit": 20},
                    weight=0.90,
                    rationale=f"Scan {target_rt} records newest-first.",
                )
            )
            ops.append(
                GraphOp(
                    op="HYBRID_SEARCH",
                    params={"query": question, "resource_types": [target_rt], "top_k": 15, "expand_hops": 0},
                    weight=0.10,
                    rationale=f"Semantic+BM25 ranking over verbalized {target_rt} records.",
                )
            )
            added_hybrid = True
        elif not is_episode_trace and len(pred_types) == 1 and pred_types[0] not in {"Condition", "Encounter"}:
            target_rt = pred_types[0]
            ops.append(
                GraphOp(
                    op="CONCEPT_FILTER",
                    params={"resource_types": [target_rt], "terms": entity_terms or None, "limit": 20},
                    weight=0.90,
                    rationale=f"Scan {target_rt} records newest-first.",
                )
            )
            ops.append(
                GraphOp(
                    op="HYBRID_SEARCH",
                    params={"query": question, "resource_types": [target_rt], "top_k": 15, "expand_hops": 0},
                    weight=0.10,
                    rationale=f"Semantic+BM25 ranking over verbalized {target_rt} records.",
                )
            )
            added_hybrid = True
        else:
            # Exclude high-fanout vital Observations & directory metadata unless Observation was explicitly asked for;
            # softly prefer resource types mentioned in the question without excluding unmentioned clinical types.
            excl_ep = ["Practitioner", "Organization", "Location"]
            if "Observation" not in mentioned_types:
                excl_ep.append("Observation")
            pref_ep_list = [
                rt for rt in mentioned_types
                if rt not in BILLING_ADMIN_TYPES and rt not in {"Patient", "Condition"}
            ]
            if "MedicationRequest" in pref_ep_list:
                for m_rt in ("Medication", "MedicationAdministration", "MedicationDispense", "MedicationStatement"):
                    if m_rt not in pref_ep_list:
                        pref_ep_list.append(m_rt)
            pref_ep = pref_ep_list or None
            ops.append(
                GraphOp(
                    op="NEIGHBORHOOD",
                    params={
                        "seed_query": question,
                        "seed_types": ["Condition", "Encounter", "Procedure"],
                        "max_hops": 2,
                        "allowed_types": None,
                        "exclude_types": excl_ep,
                        "preferred_types": pref_ep,
                        "max_nodes": 64,
                    },
                    weight=0.92,
                    rationale="2-hop Encounter-star subgraph traversal around matched clinical episode seed.",
                )
            )
            ops.append(
                GraphOp(
                    op="HYBRID_SEARCH",
                    params={"query": question, "resource_types": None, "top_k": 10, "expand_hops": 0},
                    weight=0.08,
                    rationale="Hybrid search backup for episode narrative/synonym grounding.",
                )
            )
            added_hybrid = True

    # 6) Attach HYBRID_SEARCH on low confidence, clinical multi-intent, narrative cues, or empty plan (skip pure UNINDEXED_SCAN)
    pure_unindexed = bool(ops) and all(op.op == "UNINDEXED_SCAN" for op in ops)
    if not ops or (not pure_unindexed and (low_conf or is_multi or _NARRATIVE_CUE_RE.search(question or "")) and not added_hybrid):
        eff_types = [
            rt for rt in (rpred.get("effective_resource_types") or [])
            if rt not in BILLING_ADMIN_TYPES
        ] or None
        ops.append(
            GraphOp(
                op="HYBRID_SEARCH",
                params={
                    "query": question,
                    "resource_types": None if low_conf else eff_types,
                    "top_k": 20,
                    "expand_hops": 1,
                },
                weight=0.35 if ops else 1.0,
                rationale="First-class hybrid semantic+BM25 retrieval with 1-hop graph context expansion.",
            )
        )

    return ops


def adaptive_budget_for_graph_plan(router_pred: dict | None, ops: list[GraphOp]) -> int:
    """Assign adaptive token budget ceiling (4k / 8k / 16k) from composed GraphOp structure and router confidence."""
    op_names = [op.op for op in ops]
    op_set = set(op_names)
    if "UNINDEXED_SCAN" in op_set:
        return 16384
    non_hybrid = [op for op in ops if op.op != "HYBRID_SEARCH"]
    # True multi-domain plans combining >= 2 distinct clinical domains (excluding standard Allergy+Med pair)
    distinct_domains = {op.op for op in non_hybrid}
    if len(distinct_domains) > 1:
        return 12288
    if "ACTIVE_SNAPSHOT" in op_set or "NEIGHBORHOOD" in op_set or "TEMPORAL_SERIES" in op_set:
        return 8192
    if non_hybrid and all(
        op.op == "CONCEPT_FILTER"
        and set(op.params.get("resource_types") or []).issubset(
            {"AllergyIntolerance", "MedicationRequest", "Medication", "MedicationAdministration"}
        )
        for op in non_hybrid
    ):
        return 4096
    return 8192


def truncate_text_for_encoder(text: str, tokenizer, max_tokens: int = 512) -> str:
    """Losslessly clip long verbalized + attachment text to fit the dense encoder token cap without failing."""
    ids = tokenizer.encode(text, add_special_tokens=True, truncation=False, verbose=False)
    if len(ids) <= max_tokens:
        return text
    inner_ids = tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False)
    keep = max(max_tokens - 4, 16)
    return tokenizer.decode(inner_ids[:keep], skip_special_tokens=True)


def _ensure_verbalized_bm25(graph: PatientTemporalGraph):
    cached = getattr(graph, "_verbalized_search_cache", None)
    if cached is not None:
        return cached
    indices = []
    docs = []
    for idx, node in sorted(graph.nodes.items()):
        if node.is_billing_admin:
            continue
        verb = graph.verbalize_node(idx)
        att_txt = " ".join(a.get("text", "") for a in node.decoded_attachments)
        full_doc = f"{verb} {att_txt}".strip() if att_txt else verb
        indices.append(idx)
        docs.append(full_doc)
    bm25 = BM25(docs)
    cached = {"indices": indices, "docs": docs, "bm25": bm25}
    setattr(graph, "_verbalized_search_cache", cached)
    return cached


def build_verbalized_dense_corpus(graph: PatientTemporalGraph) -> tuple[list[int], list[str]]:
    """Build concept-deduplicated clinical dense corpus preserving 100% concept diversity without vital/dialysis floods."""
    v_cache = _ensure_verbalized_bm25(graph)
    doc_by_idx = dict(zip(v_cache["indices"], v_cache["docs"]))

    high_volume_types = {
        "Observation",
        "DiagnosticReport",
        "Procedure",
        "MedicationRequest",
        "MedicationAdministration",
        "Encounter",
        "DocumentReference",
        "SupplyDelivery",
    }

    kept = set()
    # 1) Keep 100% of compact/diagnostic/safety resource types (Condition, AllergyIntolerance, Immunization, Device, etc.)
    by_rtype: dict[str, list[int]] = {}
    for idx in v_cache["indices"]:
        rt = graph.nodes[idx].resource_type
        if rt not in high_volume_types:
            kept.add(idx)
        else:
            by_rtype.setdefault(rt, []).append(idx)

    # 2) Preserve numeric Observation series endpoints & collisions explicitly
    for s in graph.series_list:
        kept.add(s["earliest"]["entry_index"])
        kept.add(s["latest"]["entry_index"])
        for col in s.get("collisions") or []:
            kept.update(col.get("entries") or [])

    # 3) For high-volume longitudinal types, keep 20 most recent overall + up to K per distinct concept label
    for rt, idxs in by_rtype.items():
        sorted_recent = sorted(idxs, key=graph._node_recent_sort_key)
        kept.update(sorted_recent[:20])
        per_concept_cap = 8 if rt == "MedicationRequest" else 3
        by_concept: dict[str, list[int]] = {}
        for idx in sorted_recent:
            f = graph.nodes[idx].fields
            lbl = (
                _extract_concept_label(f.get("code"))
                or _extract_concept_label(f.get("medicationCodeableConcept"))
                or _extract_concept_label(f.get("type"))
                or ""
            ).strip().lower()
            by_concept.setdefault(lbl, []).append(idx)
        for grp in by_concept.values():
            if len(grp) <= per_concept_cap:
                kept.update(grp)
            else:
                kept.update(grp[: per_concept_cap - 1])
                kept.add(grp[-1])

    dense_indices = [idx for idx in v_cache["indices"] if idx in kept]
    dense_docs = []
    for idx in dense_indices:
        node = graph.nodes[idx]
        f = node.fields
        lbl = ""
        for k_lbl in ("code", "medicationCodeableConcept", "vaccineCode", "type"):
            if k_lbl in f:
                lbl = _extract_concept_label(f[k_lbl])
                if lbl:
                    break
        if not lbl:
            for edge in graph.outgoing.get(idx, ()):
                if edge.kind == "REFERENCE" and any(
                    tok in edge.path for tok in ("medicationReference", "itemReference", "additiveReference")
                ):
                    tgt_f = graph.nodes[edge.target].fields
                    lbl = _extract_concept_label(tgt_f.get("code")) or _extract_concept_label(tgt_f)
                    if lbl:
                        break
        if not lbl and "category" in f:
            lbl = _extract_concept_label(f["category"])
        if not lbl and node.resource_type == "Encounter" and isinstance(f.get("class"), dict):
            lbl = f["class"].get("display") or f["class"].get("code") or ""
        if not lbl:
            lbl = node.resource_type

        include_att_snippet = bool(node.decoded_attachments) and (
            node.resource_type == "DocumentReference"
            or "history and physical" not in lbl.lower()
        )
        if include_att_snippet:
            snip = " ".join(node.decoded_attachments[0].get("text", "").split())[:180]
            dense_docs.append(f"{node.resource_type}: {lbl} — {snip}")
        elif isinstance(f.get("conclusion"), str) and f["conclusion"].strip():
            snip = " ".join(f["conclusion"].split())[:160]
            dense_docs.append(f"{node.resource_type}: {lbl} — {snip}")
        else:
            dense_docs.append(f"{node.resource_type}: {lbl}")
    return dense_indices, dense_docs


def _match_node_codes(node, code_set: set[str]) -> bool:
    f = node.fields
    for key in ("code", "medicationCodeableConcept", "vaccineCode", "type"):
        obj = f.get(key)
        if isinstance(obj, dict):
            for c in obj.get("coding") or []:
                if isinstance(c, dict) and str(c.get("code") or "").strip() in code_set:
                    return True
        elif isinstance(obj, list):
            for item in obj:
                if isinstance(item, dict):
                    for c in item.get("coding") or []:
                        if isinstance(c, dict) and str(c.get("code") or "").strip() in code_set:
                            return True
    for comp in f.get("component") or []:
        if isinstance(comp, dict):
            for c in (comp.get("code") or {}).get("coding") or []:
                if isinstance(c, dict) and str(c.get("code") or "").strip() in code_set:
                    return True
    return False


def _select_episode_seeds(
    graph: PatientTemporalGraph,
    seed_query: str,
    seed_types: list[str] | None,
) -> list[int]:
    allowed_seed_types = set(seed_types) if seed_types else {"Condition", "Encounter", "Procedure"}
    candidates = [
        idx for idx, n in graph.nodes.items()
        if not n.is_billing_admin and not n.is_super_hub and n.resource_type in allowed_seed_types
    ]
    if not candidates:
        candidates = [idx for idx, n in graph.nodes.items() if not n.is_billing_admin and not n.is_super_hub]
    if not candidates:
        return list(graph.nodes.keys())[:1]

    terms = []
    seen_t = set()
    for m in _WORD_RE.finditer(seed_query or ""):
        raw = m.group(0).strip(".,;:()[]'\"")
        low = raw.lower()
        if len(low) < 3 and not any(ch.isdigit() for ch in low):
            continue
        if low in _EPISODE_SEED_STOPWORDS:
            continue
        if low not in seen_t:
            seen_t.add(low)
            terms.append(raw)
    if not terms:
        candidates.sort(key=graph._node_recent_sort_key)
        return candidates[:1]

    patterns = [(t.lower(), re.compile(rf"(?<!\w){re.escape(t.lower())}(?!\w)", re.I)) for t in terms]
    phrase_l = " ".join(t.lower() for t in terms)

    # IDF across candidate labels so rare disease words outweigh generic words like 'chronic' or 'acute'.
    doc_labels = {}
    df = Counter()
    for idx in candidates:
        lbl = (
            _extract_concept_label(graph.nodes[idx].fields.get("code"))
            or graph.verbalize_node(idx)
        ).lower()
        doc_labels[idx] = lbl
        for t_low, pat in patterns:
            if pat.search(lbl):
                df[t_low] += 1

    def _episode_richness(c_idx: int) -> int:
        nb2 = graph.neighborhood(
            [c_idx],
            max_hops=2,
            exclude_types={"Observation", "Practitioner", "Organization", "Location"},
            max_nodes=32,
            include_temporal=False,
        )
        has_enc = 100 if any(graph.nodes[x].resource_type == "Encounter" for x in nb2["entries"] if x != c_idx) else 0
        extras = sum(
            1 for x in nb2["entries"]
            if x != c_idx and graph.nodes[x].resource_type in {"Procedure", "DocumentReference", "MedicationRequest", "DiagnosticReport"}
        )
        return has_enc + min(extras, 12) * 5

    n_docs = max(len(candidates), 1)
    scored = []
    for idx in candidates:
        lbl = doc_labels[idx]
        exact_phrase = 1 if (phrase_l and len(terms) >= 2 and phrase_l in lbl) else 0
        idf_sum = 0.0
        matched_cnt = 0
        for t_low, pat in patterns:
            if pat.search(lbl):
                matched_cnt += 1
                idf_sum += math.log(1.0 + (n_docs - df[t_low] + 0.5) / (df[t_low] + 0.5))
        if matched_cnt > 0 or exact_phrase:
            is_cond = 1 if graph.nodes[idx].resource_type == "Condition" else 0
            richness = _episode_richness(idx)
            ts_val = graph.nodes[idx].timestamp or -1e18
            scored.append((exact_phrase, round(idf_sum, 4), matched_cnt, is_cond, richness, ts_val, idx))

    if scored:
        scored.sort(reverse=True)
        return [scored[0][-1]]

    # Fallback to BM25 over verbalized nodes restricted to allowed_seed_types
    v_idx = _ensure_verbalized_bm25(graph)
    bm25_scores = v_idx["bm25"].scores(seed_query)
    cand_set = set(candidates)
    ranked = [
        doc_i
        for doc_i, sc in sorted(zip(v_idx["indices"], bm25_scores), key=lambda x: (-x[1], x[0]))
        if doc_i in cand_set and sc > 0
    ]
    if ranked:
        return ranked[:1]

    candidates.sort(key=graph._node_recent_sort_key)
    return candidates[:1]


def execute_graph_plan(
    ops: list[GraphOp],
    graph: PatientTemporalGraph,
    patient_state: dict | None = None,
    query_vector: np.ndarray | None = None,
) -> list[GraphOpResult]:
    """Deterministically execute a composed list[GraphOp] against PatientTemporalGraph."""
    results: list[GraphOpResult] = []
    pstate = patient_state or {}

    for pos_idx, raw_op in enumerate(ops, start=1):
        op_obj = raw_op if isinstance(raw_op, GraphOp) else GraphOp.from_dict(raw_op)
        cert_id = f"#cert_{pos_idx}"
        name = op_obj.op
        p = op_obj.params

        if name == "ACTIVE_SNAPSHOT":
            act = graph.active_clinical_snapshot(
                max_per_category=int(p.get("max_per_category", 6)),
                recent_encounters=int(p.get("recent_encounters", 4)),
                max_latest_observations=int(p.get("max_latest_observations", 6)),
                include_resolved_history=bool(p.get("include_resolved_history", True)),
            )
            pillars = {
                "demographics_allergies": list(dict.fromkeys(act["patient_entries"] + act["allergies"])),
                "conditions": list(act["active_conditions"][:4]),
                "medications": list(act["active_medications"][:4]),
                "encounters": list(act["recent_encounters"][:3]),
                "notes_and_labs": list(
                    dict.fromkeys(
                        act["recent_notes"]
                        + act["active_conditions"][4:]
                        + act["active_medications"][4:]
                        + act["recent_encounters"][3:]
                        + act["latest_observations"]
                        + act["active_other_clinical"]
                    )
                ),
            }
            prio = list(dict.fromkeys(
                act["patient_entries"]
                + act["allergies"][:6]
                + act["active_conditions"][:4]
                + act["active_medications"][:4]
                + act["recent_encounters"][:3]
            ))
            supp = [i for i in act["entries"] if i not in set(prio)]
            results.append(
                GraphOpResult(
                    op_index=pos_idx,
                    cert_id=cert_id,
                    op=name,
                    params=p,
                    weight=op_obj.weight,
                    priority_entries=prio,
                    supporting_entries=supp,
                    matched_entries=list(act["entries"]),
                    scanned_count=sum(1 for n in graph.nodes.values() if not n.is_billing_admin),
                    pillars=pillars,
                )
            )

        elif name == "TEMPORAL_SERIES":
            codes_in = p.get("codes") or []
            code_set = {str(c).strip() for c in codes_in if str(c).strip()}
            q_terms = [str(t).strip() for t in (p.get("query_terms") or []) if str(t).strip()]
            max_series = max(1, int(p.get("max_series", 4)))
            obs_scanned = sum(1 for n in graph.nodes.values() if n.resource_type == "Observation")

            matched_series = []
            if code_set:
                matched_series = [s for s in graph.series_list if s["code"] in code_set]
                # If code matched a parent panel Observation (e.g. BP 85354-9), include component series sharing its entries!
                if not matched_series:
                    panel_entries = {
                        idx
                        for idx, n in graph.nodes.items()
                        if n.resource_type == "Observation" and _match_node_codes(n, code_set)
                    }
                    if panel_entries:
                        matched_series = [
                            s for s in graph.series_list if set(s["entries"]) & panel_entries
                        ]

            if not matched_series and q_terms:
                pats = [(t.lower(), re.compile(rf"(?<!\w){re.escape(t.lower())}(?!\w)", re.I)) for t in q_terms]
                df = Counter()
                for s in graph.series_list:
                    txt = f"{s['display']} {s['code']}".lower()
                    for tl, pat in pats:
                        if pat.search(txt):
                            df[tl] += 1
                n_ser = max(len(graph.series_list), 1)
                scored_s = []
                for s in graph.series_list:
                    txt = f"{s['display']} {s['code']}".lower()
                    score = 0.0
                    hits = 0
                    for tl, pat in pats:
                        if pat.search(txt):
                            hits += 1
                            score += math.log(1.0 + (n_ser - df[tl] + 0.5) / (df[tl] + 0.5))
                    if hits > 0:
                        scored_s.append((round(score, 4), hits, s["count"], s))
                if scored_s:
                    scored_s.sort(key=lambda x: (-x[0], -x[1], -x[2]))
                    best_sc = scored_s[0][0]
                    top_s = [item[3] for item in scored_s if item[0] >= best_sc * 0.80][:max_series]
                    # Include co-panel component series if they share exact entry indices (e.g. Systolic + Diastolic BP)
                    seed_e = set().union(*(set(s["entries"]) for s in top_s))
                    co_panel = [
                        s for s in graph.series_list
                        if s not in top_s and set(s["entries"]).issubset(seed_e)
                    ]
                    matched_series = (top_s + co_panel)[: max_series + 2]

            if not matched_series and not code_set and not q_terms:
                matched_series = list(graph.series_list[:max_series])

            prio = []
            supp = []
            for s in matched_series:
                e_first = s["earliest"]["entry_index"]
                e_last = s["latest"]["entry_index"]
                for ep in (e_first, e_last):
                    if ep not in prio:
                        prio.append(ep)
                for col in s.get("collisions") or []:
                    for ce in col.get("entries") or []:
                        if ce not in prio:
                            prio.append(ce)
            prio_set = set(prio)
            if p.get("include_all_readings", True):
                for s in matched_series:
                    # Order intermediate readings newest-first so most recent trajectory packs first
                    for idx in reversed(s["entries"]):
                        if idx not in prio_set and idx not in supp:
                            supp.append(idx)

            # Fallback for non-numeric Observation endpoint queries when series_list had no match
            if not prio and not code_set and not q_terms:
                obs_idxs = sorted(
                    [i for i, n in graph.nodes.items() if n.resource_type == "Observation"],
                    key=lambda i: (graph.nodes[i].timestamp or 0.0, i),
                )
                if obs_idxs:
                    prio = list(dict.fromkeys([obs_idxs[0], obs_idxs[-1]]))
                    supp = [i for i in reversed(obs_idxs) if i not in set(prio)][:16]

            results.append(
                GraphOpResult(
                    op_index=pos_idx,
                    cert_id=cert_id,
                    op=name,
                    params=p,
                    weight=op_obj.weight,
                    priority_entries=prio,
                    supporting_entries=supp,
                    matched_entries=prio + supp,
                    scanned_count=obs_scanned,
                    series_summaries=matched_series,
                )
            )

        elif name == "NEIGHBORHOOD":
            raw_seeds = p.get("seed_pointers")
            if raw_seeds:
                seeds = []
                for s in raw_seeds:
                    try:
                        seeds.append(graph.resolve_index(s))
                    except KeyError:
                        continue
            else:
                seeds = _select_episode_seeds(
                    graph,
                    str(p.get("seed_query") or ""),
                    p.get("seed_types"),
                )
            nb = graph.neighborhood(
                seeds,
                max_hops=int(p.get("max_hops", 2)),
                allowed_types=p.get("allowed_types"),
                exclude_types=p.get("exclude_types"),
                preferred_types=p.get("preferred_types"),
                max_nodes=int(p.get("max_nodes", 64)),
                include_temporal=bool(p.get("include_temporal", True)),
            )
            hop0 = list(nb["by_hop"].get("0", []))
            hop1_enc = [
                i for i in nb["by_hop"].get("1", [])
                if i in graph.nodes and graph.nodes[i].resource_type == "Encounter"
            ]
            prio = list(dict.fromkeys(hop0 + hop1_enc))
            prio_set = set(prio)
            supp = [i for i in nb["entries"] if i not in prio_set]
            results.append(
                GraphOpResult(
                    op_index=pos_idx,
                    cert_id=cert_id,
                    op=name,
                    params={**p, "resolved_seeds": [graph.nodes[s].id for s in seeds if s in graph.nodes]},
                    weight=op_obj.weight,
                    priority_entries=prio,
                    supporting_entries=supp,
                    matched_entries=list(nb["entries"]),
                    scanned_count=nb["total_discovered"],
                )
            )

        elif name == "CONCEPT_FILTER":
            rtypes = set(p["resource_types"]) if p.get("resource_types") else None
            codes_in = {str(c).strip() for c in (p.get("codes") or []) if str(c).strip()}
            status_in = str(p["status"]).strip().lower() if p.get("status") else None
            terms_in = [str(t).strip() for t in (p.get("terms") or []) if str(t).strip()]
            term_pats = _compile_word_boundary_patterns(terms_in)
            tw = p.get("time_window") if isinstance(p.get("time_window"), dict) else None
            tw_start = _parse_iso_timestamp(tw.get("start"))[0] if (tw and _parse_iso_timestamp(tw.get("start"))) else None
            tw_end = _parse_iso_timestamp(tw.get("end"))[0] if (tw and _parse_iso_timestamp(tw.get("end"))) else None
            limit = max(1, int(p.get("limit", 40)))

            scanned = 0
            matched_scored = []
            for idx, node in graph.nodes.items():
                if rtypes is not None:
                    if node.resource_type not in rtypes:
                        continue
                elif node.is_billing_admin:
                    continue
                scanned += 1

                if status_in and node.status != status_in:
                    continue
                if codes_in and not _match_node_codes(node, codes_in):
                    continue
                if tw_start is not None and (node.timestamp is None or node.timestamp < tw_start):
                    continue
                if tw_end is not None and (node.timestamp is None or node.timestamp > tw_end):
                    continue

                term_hits = 0
                if term_pats:
                    unit_dict = node.to_unit()
                    ref_med_units = []
                    if node.resource_type in {
                        "MedicationRequest",
                        "MedicationAdministration",
                        "MedicationDispense",
                        "MedicationStatement",
                    }:
                        for edge in graph.outgoing.get(idx, ()):
                            if edge.kind == "REFERENCE" and graph.nodes[edge.target].resource_type == "Medication":
                                ref_med_units.append(graph.nodes[edge.target].to_unit())
                    for pat in term_pats:
                        if _matches_word_boundary_values(unit_dict, [pat]) or any(
                            _matches_word_boundary_values(mu, [pat]) for mu in ref_med_units
                        ):
                            term_hits += 1
                    if term_hits == 0:
                        continue
                matched_scored.append((term_hits, idx))

            matched_scored.sort(key=lambda item: (-item[0], *graph._node_recent_sort_key(item[1])))
            matched_all = [idx for _, idx in matched_scored]

            # Attach 1-hop referenced Medication definitions for matched medication orders/administrations/dispenses
            with_med_defs = []
            for idx in matched_all:
                if idx not in with_med_defs:
                    with_med_defs.append(idx)
                if graph.nodes[idx].resource_type in {
                    "MedicationRequest",
                    "MedicationAdministration",
                    "MedicationDispense",
                    "MedicationStatement",
                }:
                    for edge in graph.outgoing.get(idx, ()):
                        if edge.kind == "REFERENCE" and graph.nodes[edge.target].resource_type == "Medication":
                            if edge.target not in with_med_defs:
                                with_med_defs.append(edge.target)

            capped = with_med_defs[:limit]
            prio = capped[: min(5, len(capped))]
            supp = capped[len(prio) :]
            results.append(
                GraphOpResult(
                    op_index=pos_idx,
                    cert_id=cert_id,
                    op=name,
                    params=p,
                    weight=op_obj.weight,
                    priority_entries=prio,
                    supporting_entries=supp,
                    matched_entries=with_med_defs,
                    scanned_count=scanned,
                )
            )

        elif name == "HYBRID_SEARCH":
            q_str = str(p.get("query") or "").strip()
            rtypes = set(p["resource_types"]) if p.get("resource_types") else None
            top_k = max(1, int(p.get("top_k", 20)))
            expand_hops = max(0, int(p.get("expand_hops", 0)))

            v_cache = _ensure_verbalized_bm25(graph)
            v_indices = v_cache["indices"]
            bm25_scores = v_cache["bm25"].scores(q_str)
            bm25_frags = [{"entry_index": i} for i in v_indices]
            bm25_order = rank_resources(bm25_frags, bm25_scores)

            used_dense = False
            if query_vector is not None:
                verb_vecs = pstate.get("verbalized_vectors")
                verb_frags = pstate.get("verbalized_fragments")
                vecs_v2 = pstate.get("vectors_v2")
                frags_v2 = pstate.get("fragments_v2")
                if verb_vecs is not None and verb_frags is not None and len(verb_vecs) == len(verb_frags):
                    d_scores = verb_vecs @ query_vector
                    dense_sub = rank_resources(verb_frags, d_scores)
                    dense_set = set(dense_sub)
                    dense_order = dense_sub + [idx for idx in bm25_order if idx not in dense_set]
                    fused_order = reciprocal_rank_fusion(dense_order, bm25_order)
                    used_dense = True
                elif verb_vecs is not None and len(verb_vecs) == len(v_indices):
                    d_scores = verb_vecs @ query_vector
                    dense_order = rank_resources(bm25_frags, d_scores)
                    fused_order = reciprocal_rank_fusion(dense_order, bm25_order)
                    used_dense = True
                elif vecs_v2 is not None and frags_v2 is not None and len(vecs_v2) == len(frags_v2):
                    d_scores = vecs_v2 @ query_vector
                    dense_order = rank_resources(frags_v2, d_scores)
                    fused_order = reciprocal_rank_fusion(dense_order, bm25_order)
                    used_dense = True
                elif pstate.get("vectors") is not None and pstate.get("fragments") is not None:
                    vecs_v1 = pstate["vectors"]
                    frags_v1 = pstate["fragments"]
                    if len(vecs_v1) == len(frags_v1):
                        d_scores = vecs_v1 @ query_vector
                        dense_order = rank_resources(frags_v1, d_scores)
                        fused_order = reciprocal_rank_fusion(dense_order, bm25_order)
                        used_dense = True
                    else:
                        fused_order = bm25_order
                else:
                    fused_order = bm25_order
            else:
                fused_order = bm25_order

            if rtypes is not None:
                filtered_order = [
                    i for i in fused_order
                    if i in graph.nodes and graph.nodes[i].resource_type in rtypes
                ]
            else:
                filtered_order = [
                    i for i in fused_order
                    if i in graph.nodes and not graph.nodes[i].is_billing_admin
                ]

            top_hits = filtered_order[:top_k]
            # When searching medications (e.g. brand/INN synonym hit), attach 1-hop Medication definitions
            # and same-RxNorm-code order history for the top matched medication concept.
            med_expanded = list(top_hits)
            if rtypes and "MedicationRequest" in rtypes and top_hits:
                top_med_codes = set()
                for h_idx in top_hits[:2]:
                    h_node = graph.nodes[h_idx]
                    if h_node.resource_type in {"MedicationRequest", "Medication", "MedicationAdministration"}:
                        for key_c in ("medicationCodeableConcept", "code"):
                            for c in (h_node.fields.get(key_c) or {}).get("coding") or []:
                                if isinstance(c, dict) and c.get("code"):
                                    top_med_codes.add(str(c["code"]).strip())
                if top_med_codes:
                    for idx_m, m_node in sorted(graph.nodes.items(), key=lambda kv: graph._node_recent_sort_key(kv[0])):
                        if m_node.resource_type in {"MedicationRequest", "Medication", "MedicationAdministration"}:
                            if _match_node_codes(m_node, top_med_codes) and idx_m not in med_expanded:
                                med_expanded.append(idx_m)
                for idx_m in list(med_expanded):
                    if graph.nodes[idx_m].resource_type in {"MedicationRequest", "MedicationAdministration"}:
                        for edge in graph.outgoing.get(idx_m, ()):
                            if edge.kind == "REFERENCE" and graph.nodes[edge.target].resource_type == "Medication":
                                if edge.target not in med_expanded:
                                    med_expanded.append(edge.target)

            if expand_hops >= 1 and med_expanded:
                # Restrict 1-hop expansion to rtypes + Encounter/Medication when rtypes was specified
                exp_allowed = sorted(set(rtypes) | {"Encounter", "Medication"}) if rtypes else None
                nb = graph.neighborhood(
                    med_expanded[: min(6, len(med_expanded))],
                    max_hops=expand_hops,
                    allowed_types=exp_allowed,
                    max_nodes=max(top_k + 10, len(med_expanded) + 4),
                    include_temporal=True,
                )
                merged = list(dict.fromkeys(med_expanded + nb["entries"]))
            else:
                merged = med_expanded

            # Only mark HYBRID_SEARCH hits as protected priority when HYBRID_SEARCH is a primary/co-equal operator
            prio = merged[: min(4, len(merged))] if op_obj.weight >= 0.30 else []
            supp = merged[len(prio) :]
            results.append(
                GraphOpResult(
                    op_index=pos_idx,
                    cert_id=cert_id,
                    op=name,
                    params=p,
                    weight=op_obj.weight,
                    priority_entries=prio,
                    supporting_entries=supp,
                    matched_entries=merged,
                    scanned_count=len(v_indices),
                    used_dense=used_dense,
                )
            )

        elif name == "UNINDEXED_SCAN":
            req_types = list(p.get("resource_types") or sorted(BILLING_ADMIN_TYPES))
            req_set = set(req_types)
            terms_in = [str(t).strip() for t in (p.get("terms") or []) if str(t).strip()]
            term_pats = _compile_word_boundary_patterns(terms_in)
            limit = max(2, int(p.get("limit", 24)))

            raw_counts = Counter(n.resource_type for n in graph.nodes.values())
            counts_for_req = {rt: int(raw_counts.get(rt, 0)) for rt in req_types}

            scanned = 0
            matched_nodes = []
            for idx, node in graph.nodes.items():
                if node.resource_type not in req_set:
                    continue
                scanned += 1
                if term_pats and not _matches_word_boundary_values(node.to_unit(), term_pats):
                    continue
                matched_nodes.append(idx)

            matched_nodes.sort(key=graph._node_recent_sort_key)
            if len(matched_nodes) >= 2:
                # Preserve BOTH newest and oldest boundary entries even when matched_count > limit!
                prio = [matched_nodes[0], matched_nodes[-1]]
            else:
                prio = list(matched_nodes)
            prio_set = set(prio)
            supp = [i for i in matched_nodes[:limit] if i not in prio_set]

            results.append(
                GraphOpResult(
                    op_index=pos_idx,
                    cert_id=cert_id,
                    op=name,
                    params=p,
                    weight=op_obj.weight,
                    priority_entries=prio,
                    supporting_entries=supp,
                    matched_entries=matched_nodes,
                    scanned_count=scanned,
                    raw_counts_by_type=counts_for_req,
                )
            )

    return results
