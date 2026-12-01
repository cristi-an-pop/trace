import csv
import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np

from answer_demo.agent import ContextRouterAgent
from answer_demo.generation import check_answer, read_json, request_for, verified_evidence
from answer_demo.generation_gateway import (
    MODEL,
    call_llm,
    resolve_provider_config,
    validate_llm_response,
)
from answer_demo.mvp import RUNTIME, ensure_demo_manifest
from answer_demo.planner import build_planner_request
from answer_demo.verifier import verify_answer
from data_eda.evidence import Snapshot, pointer_get
from data_eda.normalize import (
    BILLING_ADMIN_TYPES,
    MAX_DECODED_ATTACHMENT_BYTES,
    SUPPORTED_V1,
    SUPPORTED_V2,
    project,
    render_compressed,
    render_units,
)
from data_eda.splits import load_patient_splits
from retrieval.embeddings import EmbeddingModel, embed
from retrieval.fhir_graph import PatientTemporalGraph
from retrieval.fhir_tools import hybrid_search, safety_context
from retrieval.retrieval import BM25, pack_resources, rank_resources, token_count
from retrieval.router import QueryRouter
from webapp.chat_graph import build_chat_graph
from webapp.ui_blocks import (
    build_citation_previews,
    build_clinical_snapshot_payload,
    build_ui_blocks,
)


DEFAULT_UPLOADS_DIR = Path("outputs/webapp-uploads")
DEFAULT_SESSIONS_DIR = Path("outputs/webapp-sessions")
DEFAULT_VECTORS_CACHE_DIR = Path("outputs/webapp-vectors")
DEFAULT_ROUTER_PATH = Path("data/router/system1_router.joblib")
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_UPLOAD_ENTRIES = 15000
MAX_UPLOADS_TOTAL_BYTES = 250 * 1024 * 1024
MAX_SESSIONS_KEEP = 200
DEFAULT_LAZY_INDEX_WAIT_SECONDS = 1.5
DEFAULT_TURN_DEADLINE_SECONDS = 120.0
logger = logging.getLogger(__name__)

FHIR_RESOURCE_DESCRIPTIONS = {
    "Patient": "Core demographics, birth date, gender, address, and patient identifiers.",
    "Encounter": "Clinical visits, hospitalizations, encounter window periods, and service locations.",
    "Observation": "Laboratory results, vital signs, social history, and survey findings with LOINC codes.",
    "Condition": "Active or resolved clinical diagnoses, problems, and onset/abatement timestamps.",
    "MedicationRequest": "Prescribed medications, dosage instructions, requester, and authoring timestamps.",
    "Medication": "Standalone referenced medication definitions and RxNorm coded ingredients.",
    "AllergyIntolerance": "Recorded clinical allergies, criticality, reactions, and verification status.",
    "Procedure": "Surgical, diagnostic, or therapeutic procedures linked to encounters and intervals.",
    "DiagnosticReport": "Lab panels and diagnostic narratives referencing individual result observations.",
    "MedicationAdministration": "Administered inpatient/outpatient doses and timing records.",
    "Immunization": "Vaccination administration history with CVX codes and encounter links.",
    "CarePlan": "Longitudinal care plans, clinical goals, and scheduled activities.",
    "DocumentReference": "Clinical encounter notes (with Base64 plain-text attachment decoding in v2).",
    "ImagingStudy": "Radiology and modality studies tied to clinical encounters.",
    "Device": "Implanted or assistive medical devices linked to patient care.",
    "CareTeam": "Assigned care providers, roles, and care coordination team structures.",
    "SupplyDelivery": "Medical supply dispensations associated with patient treatment.",
    "ExplanationOfBenefit": "Insurance adjudication and line-item billing claims (Option A on-demand raw access).",
    "Claim": "Healthcare billing claims and itemized charges (Option A on-demand raw access).",
    "Provenance": "Bundle-level record provenance metadata (Option A on-demand raw access).",
}

FHIR_ONTOLOGY_EDGES = [
    ("Encounter", "Patient", "subject", "Associates each clinical visit with the patient."),
    ("Observation", "Patient", "subject", "Links vital signs and laboratory observations to the patient."),
    ("Observation", "Encounter", "encounter", "Places observations inside a specific clinical encounter."),
    ("Condition", "Patient", "subject", "Tracks diagnoses and clinical problems for the patient."),
    ("Condition", "Encounter", "encounter", "Captures the encounter where a condition was asserted."),
    ("MedicationRequest", "Patient", "subject", "Connects medication prescriptions to the patient."),
    ("MedicationRequest", "Encounter", "encounter", "Records the visit in which a prescription was ordered."),
    ("MedicationRequest", "Medication", "medicationReference", "Resolves coded medication details when not inline."),
    ("MedicationRequest", "Condition", "reasonReference", "Links therapy orders back to their causal clinical diagnosis."),
    ("AllergyIntolerance", "Patient", "patient", "Attaches allergies directly to the patient safety record."),
    ("Procedure", "Patient", "subject", "Connects procedures to the patient record."),
    ("Procedure", "Encounter", "encounter", "Associates procedures with the originating encounter."),
    ("DiagnosticReport", "Patient", "subject", "Attaches pathology/lab reports to the patient."),
    ("DiagnosticReport", "Encounter", "encounter", "Links diagnostic reports to an encounter."),
    ("DiagnosticReport", "Observation", "result", "Aggregates individual lab observations into a panel report."),
    ("MedicationAdministration", "Patient", "subject", "Links drug administration events to the patient."),
    ("MedicationAdministration", "Encounter", "context", "Associates administration with the care episode."),
    ("Immunization", "Patient", "patient", "Tracks vaccine administration on the patient chart."),
    ("Immunization", "Encounter", "encounter", "Records the encounter where immunization occurred."),
    ("CarePlan", "Patient", "subject", "Links longitudinal goals and activities to the patient."),
    ("CarePlan", "Condition", "addresses", "Connects care plans to the active conditions they manage."),
    ("CarePlan", "CareTeam", "careTeam", "References the multidisciplinary team executing the plan."),
    ("DocumentReference", "Patient", "subject", "Links clinical narrative notes to the patient."),
    ("DocumentReference", "Encounter", "context.encounter", "Ties decoded clinical notes to their visit."),
    ("ImagingStudy", "Patient", "subject", "Links diagnostic imaging series to the patient."),
    ("ImagingStudy", "Encounter", "encounter", "Associates imaging studies with an encounter."),
    ("Device", "Patient", "patient", "Tracks patient medical devices."),
    ("CareTeam", "Patient", "subject", "Defines the patient's coordinated care team."),
    ("SupplyDelivery", "Patient", "patient", "Records medical supply deliveries to the patient."),
    ("Claim", "Patient", "patient", "Ties financial claims to the patient (Option A unindexed)."),
    ("ExplanationOfBenefit", "Patient", "patient", "Links payer benefit statements to the patient (Option A unindexed)."),
    ("ExplanationOfBenefit", "Claim", "claim", "Adjudicates a submitted billing claim (Option A unindexed)."),
    ("Provenance", "Patient", "target", "Captures record-level provenance metadata (Option A unindexed)."),
]

_QUERY_FAMILY_LABELS = {
    "temporal_lab_trend": "lab trend & timeline",
    "medication_allergy_check": "medication & allergy",
    "condition_episode_join": "condition & visit",
    "open_clinical_summary": "clinical summary",
    "unindexed_option_a": "billing & claims",
}


STUDIO_BUDGETS = (1024, 2048, 4096, 8192, 16384)


def _validate_studio_budget(budget):
    if type(budget) is not int or budget not in STUDIO_BUDGETS:
        raise ValueError("Choose 1024, 2048, 4096, 8192 or 16384 reference tokens")
    return budget


def _family_adaptive_budget(family):
    if family in {"open_clinical_summary", "unindexed_option_a"}:
        return 16384
    if family in {"temporal_lab_trend", "condition_episode_join"}:
        return 8192
    if family == "medication_allergy_check":
        return 4096
    return 8192


def _resolve_adaptive_budget(router_pred, question, tool_trace=None):
    """Match System One query-adaptive budget policy (4k/8k/16k) across multi-intent families."""
    tools = [step.get("tool") for step in (tool_trace or [])]
    ql = (question or "").lower()
    if "query_unindexed_resources" in tools or any(
        k in ql for k in ("claim", "billing", "explanationofbenefit", "eob", "provenance")
    ):
        return 16384
    if (router_pred or {}).get("fallback_to_hybrid"):
        return 16384
    pred_fams = list((router_pred or {}).get("predicted_families") or [])
    if pred_fams:
        return max(_family_adaptive_budget(f) for f in pred_fams)
    return _family_adaptive_budget((router_pred or {}).get("query_family"))


def _clean_synthea_name(filename_or_stem):
    stem = Path(filename_or_stem).stem
    parts = stem.split("_")
    # Remove trailing UUID segment if present
    if len(parts) >= 2 and "-" in parts[-1]:
        parts = parts[:-1]
    cleaned = [re.sub(r"\d+$", "", p).strip() for p in parts if p.strip()]
    cleaned = [p for p in cleaned if p]
    return " ".join(cleaned) or stem


def _normalize_fhir_summary(unit, raw_resource=None):
    fields = unit.get("fields", {}) if unit else (raw_resource or {})
    rtype = fields.get("resourceType", "")
    # Primary coded display
    for key in ("code", "medicationCodeableConcept", "vaccineCode", "type", "valueCodeableConcept"):
        val = fields.get(key)
        if isinstance(val, dict):
            if val.get("text"):
                return str(val["text"])
            for c in val.get("coding", []) or []:
                if isinstance(c, dict) and c.get("display"):
                    return str(c["display"])
                if isinstance(c, dict) and c.get("code"):
                    return str(c["code"])
    if rtype == "Patient":
        names = fields.get("name", []) or []
        if names and isinstance(names[0], dict):
            given = " ".join(names[0].get("given", []) or [])
            fam = names[0].get("family", "")
            return f"{given} {fam}".strip() or f"Patient ({fields.get('gender', 'unknown')})"
    if rtype == "Encounter":
        types = fields.get("type", []) or []
        if types and isinstance(types[0], dict):
            return types[0].get("text") or (types[0].get("coding") or [{}])[0].get("display") or "Encounter"
        cls = fields.get("class", {})
        if isinstance(cls, dict) and cls.get("code"):
            return f"Encounter ({cls['code']})"
    if rtype == "AllergyIntolerance":
        cat = ", ".join(fields.get("category", []) or [])
        return f"Allergy ({cat})" if cat else "AllergyIntolerance"
    if rtype == "DocumentReference":
        atts = unit.get("decoded_attachments", []) if unit else []
        if atts:
            snippet = atts[0].get("text", "").strip().replace("\n", " ")
            return (snippet[:96] + "…") if len(snippet) > 96 else snippet
    if rtype in {"Claim", "ExplanationOfBenefit"}:
        total = (fields.get("total") or fields.get("payment") or {}).get("value")
        status = fields.get("status", "")
        return f"{rtype} ({status or 'active'}" + (f", total={total})" if total is not None else ")")
    if rtype == "Provenance":
        return f"Provenance recorded {fields.get('recorded', '')}".strip()
    return f"{rtype} {fields.get('id', '')}".strip()


def _extract_primary_code(fields):
    for key in ("code", "medicationCodeableConcept", "vaccineCode"):
        val = fields.get(key)
        if isinstance(val, dict):
            for c in val.get("coding", []) or []:
                if isinstance(c, dict) and c.get("code"):
                    return str(c["code"])
    return None


def _extract_primary_date(fields):
    for key in (
        "effectiveDateTime",
        "authoredOn",
        "onsetDateTime",
        "occurrenceDateTime",
        "issued",
        "recorded",
        "created",
        "date",
    ):
        val = fields.get(key)
        if isinstance(val, str) and val:
            return val
    for key in ("period", "effectivePeriod", "performedPeriod", "billablePeriod"):
        val = fields.get(key)
        if isinstance(val, dict) and val.get("start"):
            return str(val["start"])
    return None


def _extract_value_text(fields):
    vq = fields.get("valueQuantity")
    if isinstance(vq, dict) and vq.get("value") is not None:
        return f"{vq['value']} {vq.get('unit') or vq.get('code') or ''}".strip()
    if fields.get("valueString"):
        return str(fields["valueString"])
    vc = fields.get("valueCodeableConcept")
    if isinstance(vc, dict):
        return vc.get("text") or (vc.get("coding") or [{}])[0].get("display")
    comp = fields.get("component")
    if isinstance(comp, list) and comp:
        parts = []
        for item in comp[:2]:
            cv = (item.get("valueQuantity") or {}).get("value")
            if cv is not None:
                parts.append(str(cv))
        if parts:
            return " / ".join(parts)
    return None


def _iter_refs_in_obj(obj, parent_key=""):
    if isinstance(obj, dict):
        ref = obj.get("reference")
        if isinstance(ref, str) and ref:
            yield (parent_key or "reference", ref)
        for k, v in obj.items():
            if k != "reference":
                yield from _iter_refs_in_obj(v, parent_key or k)
    elif isinstance(obj, list):
        for item in obj:
            yield from _iter_refs_in_obj(item, parent_key)


class ClinicalEngine:
    """Multi-patient Clinical Digital-Thread engine backed by verified Seminar 6 v10 runtime.

    Lock acquisition invariant (zero-deadlock ordering):
    Always acquire `self._infer_lock` BEFORE `self._lock` when both are needed,
    and never acquire `self._infer_lock` while holding `self._lock`.
    - `self._infer_lock` serializes shared PyTorch/MPS embedding forward passes.
    - `self._lock` protects LRU caches (`_query_vec_cache`, `_patient_cache`),
      per-patient `unit_tokens` snapshots/merges, and ledger writes.
    """

    def __init__(
        self,
        uploads_dir=DEFAULT_UPLOADS_DIR,
        sessions_dir=DEFAULT_SESSIONS_DIR,
        vectors_cache_dir=DEFAULT_VECTORS_CACHE_DIR,
        router_path=DEFAULT_ROUTER_PATH,
        preload_encoder=False,
        llm_caller=None,
        max_query_vec_cache=512,
        max_chat_threads=256,
        chat_thread_ttl_seconds=3600.0,
        lazy_index_wait_seconds=DEFAULT_LAZY_INDEX_WAIT_SECONDS,
        turn_deadline_seconds=DEFAULT_TURN_DEADLINE_SECONDS,
        clock=None,
    ):
        self._infer_lock = threading.Lock()
        self._lock = threading.RLock()
        self.uploads_dir = Path(uploads_dir)
        self.sessions_dir = Path(sessions_dir)
        self.vectors_cache_dir = Path(vectors_cache_dir)
        self.router_path = Path(router_path)
        self.llm_caller = llm_caller or call_llm
        self.models_config = read_json("retrieval/config/models.json")
        self.retrieval_config = read_json("retrieval/config/retrieval.json")
        self.generation_config = read_json("answer_demo/config/generation.json")
        self.runtime_manifest = read_json(RUNTIME) if RUNTIME.exists() else {}
        self.router = QueryRouter.load(self.router_path) if self.router_path.exists() else None

        self._tokenizers = None
        self._encoder_model = None
        self._query_vec_cache = OrderedDict()
        self._max_query_vec_cache = max(int(max_query_vec_cache), 1)
        self._patient_cache = OrderedDict()
        self._max_cached_patients = 12
        self._indexing_tasks = {}
        self._upload_locks = {}
        self._fallback_thread_locks = {}
        self._lazy_index_wait_seconds = max(float(lazy_index_wait_seconds), 0.0)
        self._turn_deadline_seconds = max(float(turn_deadline_seconds), 1.0)
        self._catalog = self._load_catalog()
        self._checkpointer = None
        self._chat_graph = build_chat_graph(
            self,
            max_threads=max_chat_threads,
            ttl_seconds=chat_thread_ttl_seconds,
            clock=clock,
        )

        if preload_encoder:
            self._ensure_encoder()

    def _load_catalog(self):
        splits = load_patient_splits()
        split_map = {p["patient_id"]: p for p in splits.get("patients", [])}
        mvp_by_sha = {}
        for alias, spec in (self.runtime_manifest.get("patients") or {}).items():
            case = read_json(spec["case"]) if Path(spec["case"]).exists() else {}
            if case.get("source_sha256"):
                mvp_by_sha[case["source_sha256"]] = (alias, spec, case)

        items = []
        patients_csv = Path("data_eda/results/patients.csv")
        if patients_csv.exists():
            with patients_csv.open(encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    pid = row["patient_id"]
                    sp = split_map.get(pid, {})
                    alias_info = mvp_by_sha.get(row["sha256"])
                    raw_tok = int(row.get("raw_tokens") or 0)
                    min_tok = int(row.get("minified_tokens") or 0)
                    items.append(
                        {
                            "patient_id": pid,
                            "alias": alias_info[0] if alias_info else None,
                            "name": _clean_synthea_name(row["path"]),
                            "filename": Path(row["path"]).name,
                            "path": row["path"],
                            "sha256": row["sha256"],
                            "split": sp.get("split", "unknown"),
                            "source": "Synthea",
                            "resources": int(row.get("resources") or 0),
                            "raw_tokens": raw_tok,
                            "minified_tokens": min_tok,
                            "decoded_note_tokens": int(row.get("decoded_note_tokens") or 0),
                            "encounter_days": int(row.get("encounter_days") or 0),
                            "medication_requests": int(row.get("medication_requests") or 0),
                            "allergies": int(row.get("allergies") or 0),
                            "different_value_groups": int(row.get("different_value_groups") or 0),
                            "overflows_128k": min_tok > 131072,
                            "mvp_spec": alias_info[1] if alias_info else None,
                            "mvp_case": alias_info[2] if alias_info else None,
                        }
                    )

        # Load real-world MIMIC-IV-on-FHIR Demo bundles if present locally (read-only manifest)
        mimic_manifest = Path("data/mimic-iv-fhir-demo/bundles/manifest.json")
        if mimic_manifest.exists():
            try:
                m_doc = json.loads(mimic_manifest.read_text(encoding="utf-8"))
                for mp in m_doc.get("patients") or []:
                    mp_path = Path(mp["path"])
                    if not mp_path.exists():
                        continue
                    rtc = mp.get("resource_type_counts") or {}
                    fsize = mp_path.stat().st_size
                    raw_est = max(1, int(fsize / 3.2))
                    min_est = max(1, int(fsize / 3.4))
                    mpid = str(mp["patient_id"])
                    items.append(
                        {
                            "patient_id": mpid,
                            "alias": None,
                            "name": f"MIMIC ICU {mpid[:8]}",
                            "filename": mp_path.name,
                            "path": str(mp_path),
                            "sha256": mp["sha256"],
                            "split": "mimic",
                            "source": "MIMIC-IV",
                            "resources": int(mp.get("entry_count") or 0),
                            "raw_tokens": raw_est,
                            "minified_tokens": min_est,
                            "decoded_note_tokens": 0,
                            "encounter_days": int(rtc.get("Encounter") or 0),
                            "medication_requests": int(rtc.get("MedicationRequest") or 0),
                            "allergies": int(rtc.get("AllergyIntolerance") or 0),
                            "different_value_groups": 0,
                            "overflows_128k": min_est > 131072,
                            "mvp_spec": None,
                            "mvp_case": None,
                        }
                    )
            except Exception:
                pass

        # Load uploaded bundles
        if self.uploads_dir.exists():
            for meta_file in sorted(self.uploads_dir.glob("*.meta.json")):
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    if Path(meta["path"]).exists():
                        meta.setdefault("source", "Uploaded")
                        items.append(meta)
                except Exception:
                    continue

        items.sort(
            key=lambda x: (
                0 if x.get("alias") else 1,
                0 if x.get("split") == "uploaded" else (2 if x.get("split") == "mimic" else 1),
                x["name"],
            )
        )
        return items

    def list_patients(self, split=None, q=None):
        with self._lock:
            out = list(self._catalog)
        if split and split != "all":
            out = [p for p in out if p.get("split") == split]
        if q:
            ql = q.strip().lower()
            out = [
                p
                for p in out
                if ql in p["name"].lower()
                or ql in p["patient_id"].lower()
                or (p.get("alias") and ql in p["alias"].lower())
                or ql in p["filename"].lower()
            ]
        return [
            {k: v for k, v in p.items() if k not in {"mvp_spec", "mvp_case", "path"}}
            for p in out
        ]

    def resolve_patient_entry(self, patient_id):
        key = str(patient_id).strip()
        with self._lock:
            for item in self._catalog:
                if item["patient_id"] == key or item.get("alias") == key:
                    return item
        raise KeyError(f"Unknown patient: {patient_id}")

    def _ensure_tokenizers(self):
        with self._lock:
            if self._tokenizers is None:
                from transformers import AutoTokenizer

                specs = {
                    "qwen": self.models_config["dense_retriever"],
                    "budget": self.models_config["primary_generation_target"],
                }
                self._tokenizers = {
                    name: AutoTokenizer.from_pretrained(s["repo_id"], revision=s["revision"], trust_remote_code=False)
                    for name, s in specs.items()
                }
            return self._tokenizers

    def _ensure_encoder(self):
        toks = self._ensure_tokenizers()
        with self._lock:
            if self._encoder_model is None:
                self._encoder_model = EmbeddingModel(
                    self.models_config["dense_retriever"],
                    toks["qwen"],
                    "qwen",
                    self.retrieval_config,
                )
            return self._encoder_model, toks

    def _encode_query_fast(self, question, sha256_hex):
        key = (question, sha256_hex)
        with self._lock:
            if key in self._query_vec_cache:
                self._query_vec_cache.move_to_end(key)
                return self._query_vec_cache[key], {"cache_hit": True}
        try:
            # Lock order: _infer_lock -> _lock inside _ensure_encoder() and LRU writeback.
            with self._infer_lock:
                with self._lock:
                    if key in self._query_vec_cache:
                        self._query_vec_cache.move_to_end(key)
                        return self._query_vec_cache[key], {"cache_hit": True}
                enc, toks = self._ensure_encoder()
                spec = self.models_config["dense_retriever"]
                text = spec["query_format"].format(instruction=spec["query_instruction"], question=question)
                vecs, receipt = embed(
                    [text],
                    spec,
                    toks["qwen"],
                    "qwen",
                    self.retrieval_config,
                    sha256_hex,
                    None,
                    model=enc,
                )
            vec = vecs[0]
            with self._lock:
                self._query_vec_cache[key] = vec
                self._query_vec_cache.move_to_end(key)
                while len(self._query_vec_cache) > self._max_query_vec_cache:
                    self._query_vec_cache.popitem(last=False)
            return vec, receipt
        except Exception as err:
            logger.warning(
                "query_encode_failed fallback_zero_vec=True reason=%s",
                err,
            )
            dim = getattr(self.router, "embedding_dim_", None) or 1024
            return np.zeros(dim, dtype=np.float32), {"cache_hit": False, "fallback_zero_vec": True, "reason": str(err)}

    def _snapshot_unit_tokens(self, state):
        with self._lock:
            return dict(state.get("unit_tokens") or {})

    def _merge_unit_tokens(self, state, local_tokens):
        if not local_tokens:
            return
        with self._lock:
            ut = state.setdefault("unit_tokens", {})
            ut.update(local_tokens)

    def _predict_router_safe(self, question, qvec, vec_receipt):
        if (vec_receipt or {}).get("fallback_zero_vec"):
            logger.warning(
                "encoder_fallback_bm25_only reason=%s",
                (vec_receipt or {}).get("reason", "unknown"),
            )
            return {
                "query_family": "open_clinical_summary",
                "predicted_families": ["open_clinical_summary"],
                "is_multi_intent": False,
                "family_confidence": 0.0,
                "predicted_resource_types": [],
                "effective_resource_types": sorted(SUPPORTED_V2),
                "fallback_to_hybrid": True,
                "fallback_reason": "encoder_fallback_bm25_only",
                "inference_ms": 0.0,
            }
        if self.router is None:
            return {
                "query_family": "open_clinical_summary",
                "predicted_families": ["open_clinical_summary"],
                "is_multi_intent": False,
                "family_confidence": 0.0,
                "predicted_resource_types": [],
                "effective_resource_types": sorted(SUPPORTED_V2),
                "fallback_to_hybrid": True,
                "fallback_reason": "router_unavailable",
                "inference_ms": 0.0,
            }
        return self.router.predict(question, qvec)

    def _truncate_for_encoder(self, text, tokenizer, max_tokens):
        try:
            if token_count(tokenizer, text) <= max_tokens:
                return text
            if hasattr(tokenizer, "encode") and hasattr(tokenizer, "decode"):
                ids = tokenizer.encode(text, add_special_tokens=False)
                limit = max(int(max_tokens) - 4, 16)
                while limit > 8:
                    candidate = tokenizer.decode(ids[:limit], skip_special_tokens=True)
                    if token_count(tokenizer, candidate) <= max_tokens:
                        return candidate
                    limit = int(limit * 0.85)
        except Exception:
            pass
        return text[: max(int(max_tokens) * 3, 256)]

    def _vectors_v2_cache_paths(self, sha256_hex):
        return (
            self.vectors_cache_dir / f"qwen-v2-{sha256_hex}.npz",
            self.vectors_cache_dir / f"qwen-v2-{sha256_hex}.json",
        )

    def _load_vectors_v2_from_disk(self, sha256_hex, unit_count):
        spec = self.models_config["dense_retriever"]
        npz_path, meta_path = self._vectors_v2_cache_paths(sha256_hex)
        if not npz_path.exists() or not meta_path.exists():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("source_sha256") != sha256_hex
                or meta.get("schema") != "v2"
                or int(meta.get("unit_count", -1)) != int(unit_count)
                or meta.get("repo_id") != spec["repo_id"]
                or meta.get("revision") != spec["revision"]
                or meta.get("array_sha256") != hashlib.sha256(npz_path.read_bytes()).hexdigest()
            ):
                return None
            arr = np.load(npz_path, allow_pickle=False)["vectors"]
            if arr.ndim != 2 or arr.shape[0] != int(unit_count) or not np.isfinite(arr).all():
                return None
            return arr
        except Exception:
            return None

    def _persist_vectors_v2_atomic(self, sha, pid, unit_count, arr, spec):
        self.vectors_cache_dir.mkdir(parents=True, exist_ok=True)
        npz_path, meta_path = self._vectors_v2_cache_paths(sha)
        tmp_npz = npz_path.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
        tmp_meta = meta_path.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
        try:
            with tmp_npz.open("wb") as handle:
                np.savez_compressed(handle, vectors=arr)
            arr_sha = hashlib.sha256(tmp_npz.read_bytes()).hexdigest()
            meta = {
                "schema": "v2",
                "source_sha256": sha,
                "patient_id": pid,
                "unit_count": unit_count,
                "dimensions": int(arr.shape[1]) if arr.ndim == 2 else int(spec["dimensions"]),
                "repo_id": spec["repo_id"],
                "revision": spec["revision"],
                "array_sha256": arr_sha,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_npz, npz_path)
            os.replace(tmp_meta, meta_path)
        finally:
            for leftover in (tmp_npz, tmp_meta):
                if leftover.exists():
                    leftover.unlink(missing_ok=True)

    def _start_background_vectors_v2(self, state):
        sha = state["snapshot"].sha256
        v2_units = state["projection_v2"]["units"]
        pid = state["meta"]["patient_id"]
        with self._lock:
            existing_task = self._indexing_tasks.get(sha)
            if existing_task is not None:
                return existing_task
            task = {"event": threading.Event(), "status": "running", "vectors": None, "error": None}
            self._indexing_tasks[sha] = task

        # Render & truncate completely outside self._infer_lock so interactive queries never block on CPU tokenization.
        def _worker():
            try:
                toks = self._ensure_tokenizers()
                spec = self.models_config["dense_retriever"]
                max_toks = int((self.retrieval_config.get("encoder_max_tokens") or {}).get("qwen", 512))
                texts = [
                    self._truncate_for_encoder(render_units([u]), toks["qwen"], max_toks)
                    for u in v2_units
                ]
                micro_cfg = {**self.retrieval_config, "batch_size": 32}
                dim = int(spec.get("dimensions", 1024))
                chunks = []
                for start in range(0, len(texts), 32):
                    batch = texts[start : start + 32]
                    # Acquire _infer_lock only per micro-batch so interactive _encode_query_fast() preempts between batches.
                    with self._infer_lock:
                        enc, enc_toks = self._ensure_encoder()
                        vecs, _receipt = embed(
                            batch,
                            spec,
                            enc_toks["qwen"],
                            "qwen",
                            micro_cfg,
                            None,
                            None,
                            model=enc,
                        )
                    chunks.append(np.asarray(vecs, dtype=np.float32))
                arr = np.vstack(chunks) if chunks else np.zeros((0, dim), dtype=np.float32)
                self._persist_vectors_v2_atomic(sha, pid, len(v2_units), arr, spec)
                with self._lock:
                    state["vectors_v2"] = arr
                    state["vectors_v2_source"] = "computed"
                    task["vectors"] = arr
                    task["status"] = "computed"
            except Exception as err:
                logger.warning("lazy_vectors_v2_failed patient=%s sha256=%s reason=%s", pid, sha, err)
                task["error"] = str(err)
                task["status"] = "failed"
            finally:
                with self._lock:
                    self._indexing_tasks.pop(sha, None)
                task["event"].set()

        t = threading.Thread(target=_worker, name=f"vec-v2-{sha[:8]}", daemon=True)
        t.start()
        return task

    def _ensure_patient_vectors_v2(self, state, wait_timeout=None):
        v2_units = state["projection_v2"]["units"]
        sha = state["snapshot"].sha256
        with self._lock:
            existing = state.get("vectors_v2")
            if existing is not None:
                return existing, state.get("vectors_v2_source", "cached_memory"), False

        cached = self._load_vectors_v2_from_disk(sha, len(v2_units))
        if cached is not None:
            with self._lock:
                state["vectors_v2"] = cached
                state["vectors_v2_source"] = "cached_disk"
            return cached, "cached_disk", False

        task = self._start_background_vectors_v2(state)
        deadline = self._lazy_index_wait_seconds if wait_timeout is None else max(float(wait_timeout), 0.0)
        finished = task["event"].wait(timeout=deadline)
        if not finished:
            with self._lock:
                state["vectors_v2_source"] = "indexing"
            return None, "indexing", True
        if task["status"] == "computed" and task["vectors"] is not None:
            with self._lock:
                state["vectors_v2"] = task["vectors"]
                if state.get("vectors_v2_source", "none") in {"none", "indexing"}:
                    state["vectors_v2_source"] = "computed"
            return task["vectors"], state["vectors_v2_source"], False
        with self._lock:
            existing = state.get("vectors_v2")
            if existing is not None:
                return existing, state.get("vectors_v2_source", "computed"), False
        return None, "failed", False

    def _get_fresh_snapshot(self, state):
        path_str = state["case"]["source_path"]
        expected_sha = state["case"]["source_sha256"]
        st = Path(path_str).stat()
        cur_sig = (st.st_mtime_ns, st.st_size)
        if cur_sig == state.get("_snapshot_stat") and state.get("snapshot") is not None:
            return state["snapshot"]
        fresh = Snapshot(path_str, expected_sha)
        with self._lock:
            state["snapshot"] = fresh
            state["_snapshot_stat"] = cur_sig
        return fresh

    def _ensure_v1_state(self, state):
        with self._lock:
            if state.get("projection") is not None and state.get("bm25") is not None and state.get("fragments") is not None:
                return state
        proj_v1 = project(state["snapshot"], schema="v1")
        frags = [{"entry_index": u["entry_index"], "text": render_units([u])} for u in proj_v1["units"]]
        bm25 = BM25([f["text"] for f in frags], **self.retrieval_config["bm25"])
        with self._lock:
            if state.get("projection") is None:
                state["projection"] = proj_v1
            if state.get("fragments") is None:
                state["fragments"] = frags
            if state.get("bm25") is None:
                state["bm25"] = bm25
        return state

    def _resolve_retrieval_mode(self, mode, state, degraded_encoder=False, tool_trace=None, indexing_in_progress=False):
        if degraded_encoder or mode == "bm25" or indexing_in_progress:
            return "bm25_fallback"
        for step in tool_trace or []:
            if step.get("tool") == "hybrid_search":
                return "hybrid_dense_bm25" if step.get("used_dense") else "bm25_fallback"
        has_dense = (state.get("vectors_v2") is not None) or (state.get("vectors") is not None)
        if mode == "qwen":
            return "dense_only" if has_dense else "bm25_fallback"
        return "hybrid_dense_bm25" if has_dense else "bm25_fallback"

    def get_patient_state(self, patient_id):
        meta = self.resolve_patient_entry(patient_id)
        pid = meta["patient_id"]
        with self._lock:
            if pid in self._patient_cache:
                self._patient_cache.move_to_end(pid)
                return self._patient_cache[pid]

        st = Path(meta["path"]).stat()
        snapshot = Snapshot(meta["path"], meta["sha256"])
        projection_v2 = project(snapshot, schema="v2")
        v2_units = projection_v2["units"]
        safety = safety_context(projection_v2, snapshot)
        graph = PatientTemporalGraph(snapshot, projection_v2)

        case = meta.get("mvp_case") or {
            "patient_id": pid,
            "source_path": meta["path"],
            "source_sha256": meta["sha256"],
        }

        state = {
            "meta": meta,
            "case": case,
            "snapshot": snapshot,
            "_snapshot_stat": (st.st_mtime_ns, st.st_size),
            "projection": None,
            "projection_v2": projection_v2,
            "graph": graph,
            "safety": safety,
            "fragments": None,
            "fragments_v2": [{"entry_index": u["entry_index"]} for u in v2_units],
            "bm25": None,
            "bm25_v2": BM25([render_units([u]) for u in v2_units], **self.retrieval_config["bm25"]),
            "unit_tokens": {},
            "vectors": None,
            "vectors_v2": None,
            "vectors_v2_source": "none",
            "raw_tokens": meta.get("raw_tokens", 0),
        }
        state["clinical_snapshot"] = build_clinical_snapshot_payload(state)

        spec = meta.get("mvp_spec")
        if spec and Path(spec["units"]).exists() and Path(spec["vectors"]).exists():
            mvp_units = read_json(spec["units"])["fragments"]
            mvp_vecs = np.load(spec["vectors"], allow_pickle=False)["vectors"][: len(mvp_units)]
            state["fragments"] = mvp_units
            state["vectors"] = mvp_vecs
            state["bm25"] = BM25([f["text"] for f in mvp_units], **self.retrieval_config["bm25"])

        with self._lock:
            if pid in self._patient_cache:
                self._patient_cache.move_to_end(pid)
                return self._patient_cache[pid]
            self._patient_cache[pid] = state
            while len(self._patient_cache) > self._max_cached_patients:
                self._patient_cache.popitem(last=False)
        return state

    def _suggested_questions(self, state):
        proj = state["projection_v2"]
        obs_counts = Counter()
        obs_names = {}
        med_names = []
        cond_names = []
        for u in proj["units"]:
            fields = u["fields"]
            rt = fields.get("resourceType")
            if rt == "Observation" and fields.get("valueQuantity"):
                code = _extract_primary_code(fields)
                disp = _normalize_fhir_summary(u)
                if code:
                    obs_counts[code] += 1
                    obs_names[code] = disp
            elif rt == "MedicationRequest":
                disp = _normalize_fhir_summary(u)
                if disp and disp not in med_names:
                    med_names.append(disp)
            elif rt == "Condition":
                disp = _normalize_fhir_summary(u)
                if disp and disp not in cond_names:
                    cond_names.append(disp)

        suggestions = []
        if obs_counts:
            top_code, top_cnt = obs_counts.most_common(1)[0]
            lab_name = obs_names.get(top_code, top_code)
            suggestions.append(
                {
                    "family": "temporal_lab_trend",
                    "label": f"Lab trend: {lab_name} ({top_cnt} readings)",
                    "question": (
                        f"What are the earliest and latest {lab_name} (LOINC {top_code}) values, "
                        "their difference, and any same-timestamp discrepancies?"
                    ),
                }
            )
        if med_names:
            first_med = med_names[0].split()[0]
            if first_med.lower() == "acetaminophen":
                q = "Is the patient prescribed paracetamol or acetaminophen, and are any allergies recorded?"
            else:
                q = f"Check active or historical orders for {first_med} alongside any documented allergies."
            suggestions.append(
                {
                    "family": "medication_allergy_check",
                    "label": f"Medication & allergy safety ({first_med})",
                    "question": q,
                }
            )
        else:
            suggestions.append(
                {
                    "family": "medication_allergy_check",
                    "label": "Medication & allergy safety check",
                    "question": "Is the patient prescribed metformin or ibuprofen, and are any allergies recorded?",
                }
            )
        if cond_names:
            cond = cond_names[0]
            suggestions.append(
                {
                    "family": "condition_episode_join",
                    "label": f"Episode join: {cond[:40]}",
                    "question": f"Summarize diagnoses and linked encounter episodes related to {cond}.",
                }
            )
        cov = proj.get("coverage", {})
        if (cov.get("excluded_counts") or {}).get("Claim", 0) > 0:
            suggestions.append(
                {
                    "family": "unindexed_option_a",
                    "label": "Option A billing claims lookup",
                    "question": "List the most recent healthcare Claim total amounts and billing status from the raw bundle.",
                }
            )
        suggestions.append(
            {
                "family": "open_clinical_summary",
                "label": "Comprehensive clinical summary",
                "question": "Provide a concise clinical summary of active conditions, medications, allergies, and recent encounters.",
            }
        )
        return suggestions[:4]

    def get_patient_snapshot(self, patient_id):
        state = self.get_patient_state(patient_id)
        if state.get("clinical_snapshot") is None:
            state["clinical_snapshot"] = build_clinical_snapshot_payload(state)
        return state["clinical_snapshot"]

    def get_patient_overview(self, patient_id):
        state = self.get_patient_state(patient_id)
        meta = state["meta"]
        proj = state["projection_v2"]
        safety = state["safety"]
        cov = proj["coverage"]
        clinical_snapshot = state.get("clinical_snapshot") or build_clinical_snapshot_payload(state)

        raw_approx = max(meta.get("raw_tokens") or 0, 1)
        min_tok = meta.get("minified_tokens") or 0
        # Fast estimate if exact tokenization hasn't run yet for compressed v2
        v2_chars = len(render_compressed(proj["units"][:250]))
        if len(proj["units"]) > 250:
            v2_est_tokens = int((v2_chars / max(len(proj["units"][:250]), 1)) * len(proj["units"]) / 3.4)
        else:
            v2_est_tokens = max(1, int(v2_chars / 3.4))

        # Check Option A claim counts
        raw_counts = cov.get("raw_bundle_type_counts", {})
        indexed_counts = cov.get("included_counts", {})
        excluded_counts = cov.get("excluded_counts", {})

        # Compute earliest/latest timeline span across v2 units
        dates = []
        for u in proj["units"]:
            d = _extract_primary_date(u["fields"])
            if d and len(d) >= 10:
                dates.append(d[:10])

        return {
            "patient": {k: v for k, v in meta.items() if k not in {"mvp_spec", "mvp_case", "path"}},
            "safety_context": {
                "demographics": safety["banner_text"].splitlines()[1] if len(safety["banner_text"].splitlines()) > 1 else safety["banner_text"],
                "allergy_count": safety["allergy_count"],
                "raw_allergy_count": safety["raw_allergy_count"],
                "allergy_entries": safety["allergy_entries"],
                "banner_text": safety["banner_text"],
            },
            "coverage": {
                "raw_bundle_type_counts": raw_counts,
                "included_counts": indexed_counts,
                "excluded_counts": excluded_counts,
                "indexed_total": sum(indexed_counts.values()),
                "excluded_total": sum(excluded_counts.values()),
            },
            "token_tiers": {
                "raw_tokens": raw_approx,
                "minified_tokens": min_tok,
                "v2_compressed_est_tokens": v2_est_tokens,
                "overflows_128k_raw": raw_approx > 131072,
                "overflows_128k_v2_est": v2_est_tokens > 131072,
            },
            "timeline": {
                "earliest_date": min(dates) if dates else None,
                "latest_date": max(dates) if dates else None,
            },
            "clinical_snapshot": clinical_snapshot,
            "suggested_questions": self._suggested_questions(state),
        }

    def list_patient_resources(self, patient_id, resource_type=None, q=None, offset=0, limit=50):
        state = self.get_patient_state(patient_id)
        proj = state["projection_v2"]
        snap = state["snapshot"]

        rows = []
        if resource_type and resource_type in BILLING_ADMIN_TYPES:
            for idx, entry in enumerate(snap.entries):
                res = entry.get("resource") or {}
                if res.get("resourceType") != resource_type:
                    continue
                summary = _normalize_fhir_summary(None, res)
                date = _extract_primary_date(res)
                code = _extract_primary_code(res)
                rows.append(
                    {
                        "entry_index": idx,
                        "id": f"e{idx}",
                        "resource_type": resource_type,
                        "date": date,
                        "summary": summary,
                        "value": None,
                        "code": code,
                        "indexed": False,
                    }
                )
        else:
            for u in proj["units"]:
                fields = u["fields"]
                rt = fields.get("resourceType")
                if resource_type and resource_type != "all" and rt != resource_type:
                    continue
                rows.append(
                    {
                        "entry_index": u["entry_index"],
                        "id": u["id"],
                        "resource_type": rt,
                        "date": _extract_primary_date(fields),
                        "summary": _normalize_fhir_summary(u),
                        "value": _extract_value_text(fields),
                        "code": _extract_primary_code(fields),
                        "indexed": True,
                    }
                )

        if q:
            ql = q.strip().lower()
            rows = [
                r
                for r in rows
                if ql in (r["summary"] or "").lower()
                or ql in (r["resource_type"] or "").lower()
                or ql in (r["code"] or "").lower()
                or ql in (r["date"] or "").lower()
                or ql in (r["value"] or "").lower()
                or ql == r["id"].lower()
            ]

        rows.sort(key=lambda r: (r["date"] or "", r["entry_index"]), reverse=True)
        total = len(rows)
        start = max(0, int(offset))
        lim = max(1, min(200, int(limit)))
        return {
            "patient_id": state["meta"]["patient_id"],
            "total": total,
            "offset": start,
            "limit": lim,
            "items": rows[start : start + lim],
        }

    def get_source_entry(self, patient_id, entry_index, pointer=None):
        state = self.get_patient_state(patient_id)
        snap = self._get_fresh_snapshot(state)
        idx = int(entry_index)
        if idx < 0 or idx >= len(snap.entries):
            raise IndexError(f"Entry index out of range: {idx}")
        resolved_value = None
        if pointer:
            try:
                resolved_value = pointer_get(snap.document, pointer)
            except Exception:
                resolved_value = None
        graph = state.get("graph")
        verbalized = None
        decoded_attachments = []
        resource_type = (snap.entries[idx].get("resource") or {}).get("resourceType")
        if graph is not None and idx in graph.nodes:
            try:
                verbalized = graph.verbalize_node(idx)
            except Exception:
                verbalized = None
            decoded_attachments = list(graph.nodes[idx].decoded_attachments or [])
        return {
            "patient_id": state["meta"]["patient_id"],
            "entry_index": idx,
            "id": f"e{idx}",
            "resource_type": resource_type,
            "pointer": f"/entry/{idx}",
            "requested_pointer": pointer,
            "resolved_value": resolved_value,
            "verbalized": verbalized,
            "decoded_attachments": decoded_attachments,
            "source_sha256": snap.sha256,
            "entry": snap.entries[idx],
        }

    def build_patient_graph(self, patient_id, resource_types=None, focus_entry=None, limit=110):
        state = self.get_patient_state(patient_id)
        snap = state["snapshot"]
        proj = state["projection_v2"]
        units_by_idx = {u["entry_index"]: u for u in proj["units"]}
        allowed = set(resource_types) if resource_types else None
        limit = max(20, min(250, int(limit)))

        patient_idx = None
        for idx, entry in enumerate(snap.entries):
            if (entry.get("resource") or {}).get("resourceType") == "Patient":
                patient_idx = idx
                break

        selected = []
        seen = set()
        if patient_idx is not None:
            selected.append(patient_idx)
            seen.add(patient_idx)

        def _add(idx):
            if idx in seen or idx < 0 or idx >= len(snap.entries):
                return False
            res = snap.entries[idx].get("resource") or {}
            rt = res.get("resourceType")
            if rt != "Patient" and allowed is not None and rt not in allowed:
                return False
            seen.add(idx)
            selected.append(idx)
            return True

        # Always preserve safety allergies + conditions + medications first, then encounters/procedures/labs
        if focus_entry is not None and 0 <= int(focus_entry) < len(snap.entries):
            f_idx = int(focus_entry)
            _add(f_idx)
            res = snap.entries[f_idx].get("resource") or {}
            for _, ref in _iter_refs_in_obj(res):
                for target_idx in snap.by_url.get(ref, []):
                    _add(target_idx)

        priority_buckets = {
            "AllergyIntolerance": [],
            "Condition": [],
            "MedicationRequest": [],
            "CarePlan": [],
            "Encounter": [],
            "Procedure": [],
            "DiagnosticReport": [],
            "Immunization": [],
            "DocumentReference": [],
            "Observation": [],
            "Other": [],
        }
        # Deduplicate repeated observations by LOINC code so diverse clinical entities show cleanly
        seen_obs_codes = Counter()
        for u in reversed(proj["units"]):
            idx = u["entry_index"]
            fields = u["fields"]
            rt = fields.get("resourceType")
            if rt == "Patient":
                continue
            if allowed is not None and rt not in allowed:
                continue
            if rt == "Observation":
                code = _extract_primary_code(fields) or str(idx)
                if seen_obs_codes[code] >= 2:
                    continue
                seen_obs_codes[code] += 1
            bucket = rt if rt in priority_buckets else "Other"
            priority_buckets[bucket].append(idx)

        for bucket_name in (
            "AllergyIntolerance",
            "Condition",
            "MedicationRequest",
            "CarePlan",
            "Encounter",
            "DiagnosticReport",
            "Procedure",
            "Immunization",
            "DocumentReference",
            "Observation",
            "Other",
        ):
            for idx in priority_buckets[bucket_name]:
                if len(selected) >= limit:
                    break
                _add(idx)
            if len(selected) >= limit:
                break

        # If unindexed billing types explicitly requested, include up to 16 recent ones
        if allowed and (allowed & BILLING_ADMIN_TYPES):
            for idx, entry in enumerate(reversed(snap.entries)):
                real_idx = len(snap.entries) - 1 - idx
                rt = (entry.get("resource") or {}).get("resourceType")
                if rt in (allowed & BILLING_ADMIN_TYPES):
                    if len(selected) >= limit:
                        break
                    _add(real_idx)

        # Build Cytoscape nodes & edges
        selected_set = set(selected)
        nodes = []
        edges = []
        edge_seen = set()
        for idx in selected:
            entry = snap.entries[idx]
            res = entry.get("resource") or {}
            rt = res.get("resourceType", "Unknown")
            unit = units_by_idx.get(idx)
            summary = _normalize_fhir_summary(unit, res)
            nodes.append(
                {
                    "id": f"e{idx}",
                    "entry_index": idx,
                    "resource_type": rt,
                    "label": (summary[:36] + "…") if len(summary) > 36 else summary,
                    "summary": summary,
                    "date": _extract_primary_date(res),
                    "value": _extract_value_text(res),
                    "code": _extract_primary_code(res),
                    "indexed": rt in SUPPORTED_V2,
                    "is_center": rt == "Patient",
                }
            )
            has_non_patient_edge = False
            for rel_label, ref_url in _iter_refs_in_obj(res):
                for tgt_idx in snap.by_url.get(ref_url, []):
                    if tgt_idx in selected_set and tgt_idx != idx:
                        ek = (f"e{idx}", f"e{tgt_idx}", rel_label)
                        if ek not in edge_seen:
                            edge_seen.add(ek)
                            edges.append({"source": f"e{idx}", "target": f"e{tgt_idx}", "label": rel_label})
                        if tgt_idx != patient_idx:
                            has_non_patient_edge = True
            if not has_non_patient_edge and patient_idx is not None and idx != patient_idx:
                ek = (f"e{idx}", f"e{patient_idx}", "patient")
                if ek not in edge_seen:
                    edge_seen.add(ek)
                    edges.append({"source": f"e{idx}", "target": f"e{patient_idx}", "label": "patient"})

        return {
            "patient_id": state["meta"]["patient_id"],
            "total_bundle_entries": len(snap.entries),
            "shown_nodes": len(nodes),
            "truncated": len(snap.entries) > len(nodes),
            "counts_by_type": proj["coverage"]["raw_bundle_type_counts"],
            "nodes": nodes,
            "edges": edges,
        }

    def build_ontology(self):
        resources_csv = Path("data_eda/results/resources.csv")
        stats = {}
        total_tokens = 0
        if resources_csv.exists():
            with resources_csv.open(encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    tok = int(row["standalone_minified_tokens"])
                    total_tokens += tok
                    stats[row["resource_type"]] = {
                        "count": int(row["count"]),
                        "standalone_minified_tokens": tok,
                    }

        nodes = []
        all_types = sorted(SUPPORTED_V2 | BILLING_ADMIN_TYPES)
        for rt in all_types:
            st = stats.get(rt, {"count": 0, "standalone_minified_tokens": 0})
            tok = st["standalone_minified_tokens"]
            nodes.append(
                {
                    "id": rt,
                    "label": rt,
                    "group": (
                        "indexed_core_v1"
                        if rt in SUPPORTED_V1
                        else ("indexed_clinical_v2" if rt in SUPPORTED_V2 else "unindexed_option_a")
                    ),
                    "indexed_by_default": rt in SUPPORTED_V2,
                    "count": st["count"],
                    "standalone_minified_tokens": tok,
                    "token_share_pct": round(100.0 * tok / total_tokens, 2) if total_tokens else 0.0,
                    "description": FHIR_RESOURCE_DESCRIPTIONS.get(rt, ""),
                }
            )
        edges = [
            {"source": src, "target": tgt, "label": lbl, "description": desc}
            for src, tgt, lbl, desc in FHIR_ONTOLOGY_EDGES
        ]
        return {
            "cohort_patients": 112,
            "total_occurrences": sum(s["count"] for s in stats.values()),
            "total_standalone_tokens": total_tokens,
            "indexed_types_count": len(SUPPORTED_V2),
            "unindexed_types_count": len(BILLING_ADMIN_TYPES),
            "nodes": nodes,
            "edges": edges,
        }

    def _prune_uploads_dir(self):
        if not self.uploads_dir.exists():
            return
        bundle_files = sorted(
            [p for p in self.uploads_dir.iterdir() if p.is_file() and p.name.endswith(".json") and not p.name.endswith(".meta.json")],
            key=lambda p: p.stat().st_mtime,
        )
        total_bytes = sum(p.stat().st_size for p in bundle_files)
        while len(bundle_files) > 1 and total_bytes > MAX_UPLOADS_TOTAL_BYTES:
            oldest = bundle_files.pop(0)
            sz = oldest.stat().st_size
            prefix = oldest.name.split("_", 1)[0]
            oldest.unlink(missing_ok=True)
            meta_f = self.uploads_dir / f"{prefix}.meta.json"
            meta_f.unlink(missing_ok=True)
            total_bytes -= sz

    def upload_bundle(self, filename, raw_bytes):
        if not raw_bytes or len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise ValueError("Uploaded file must be between 1 byte and 25 MB.")
        try:
            doc = json.loads(raw_bytes.decode("utf-8"))
        except Exception as err:
            raise ValueError(f"Invalid UTF-8 JSON file: {err}") from err
        if not isinstance(doc, dict) or doc.get("resourceType") != "Bundle":
            raise ValueError("Uploaded JSON must be an HL7 FHIR Bundle (`resourceType: 'Bundle'`).")
        entries = doc.get("entry")
        if not isinstance(entries, list) or not entries:
            raise ValueError("FHIR Bundle must contain a non-empty `entry` list.")
        if len(entries) > MAX_UPLOAD_ENTRIES:
            raise ValueError(f"FHIR Bundle exceeds max entry limit ({len(entries)} > {MAX_UPLOAD_ENTRIES}).")

        # Validate ALL entries and decoded DocumentReference attachment limits in memory before touching disk.
        import base64

        for i, entry in enumerate(entries):
            if not isinstance(entry, dict) or not isinstance((entry.get("resource") or {}).get("resourceType"), str):
                raise ValueError(f"Bundle entry {i} is missing `resource.resourceType`.")
            res = entry["resource"]
            if res.get("resourceType") == "DocumentReference":
                for item in res.get("content", []) or []:
                    if not isinstance(item, dict):
                        continue
                    att = item.get("attachment") or {}
                    ctype = att.get("contentType", "")
                    if isinstance(att.get("data"), str) and isinstance(ctype, str) and ctype.startswith("text/plain"):
                        # Rough base64 decoded byte bound before full projection
                        if len(att["data"]) * 3 // 4 > MAX_DECODED_ATTACHMENT_BYTES + 16:
                            raise ValueError(f"Bundle entry {i} DocumentReference attachment exceeds 512 KiB limit.")
                        try:
                            raw_att = base64.b64decode(att["data"], validate=True)
                        except (ValueError, TypeError) as err:
                            raise ValueError(f"Bundle entry {i} has invalid base64 attachment: {err}") from err
                        if len(raw_att) > MAX_DECODED_ATTACHMENT_BYTES:
                            raise ValueError(f"Bundle entry {i} DocumentReference attachment exceeds 512 KiB limit.")

        digest = hashlib.sha256(raw_bytes).hexdigest()
        pid = f"upload-{digest[:12]}"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(filename or "bundle.json").name)
        bundle_path = self.uploads_dir / f"{pid}_{safe_name}"
        meta_path = self.uploads_dir / f"{pid}.meta.json"
        tmp_bundle = self.uploads_dir / f".{pid}_{uuid.uuid4().hex[:8]}.bundle.tmp"
        tmp_meta = self.uploads_dir / f".{pid}_{uuid.uuid4().hex[:8]}.meta.tmp"

        with self._lock:
            ulock = self._upload_locks.setdefault(digest, threading.Lock())

        with ulock:
            try:
                tmp_bundle.write_bytes(raw_bytes)
                snap = Snapshot(str(tmp_bundle), digest)
                proj_v2 = project(snap, schema="v2")
                safety = safety_context(proj_v2, snap)
                raw_counts = proj_v2["coverage"]["raw_bundle_type_counts"]
                min_text = json.dumps(doc, ensure_ascii=False, separators=(",", ":"))
                raw_est_tokens = max(1, int(len(raw_bytes) / 3.2))
                min_est_tokens = max(1, int(len(min_text) / 3.4))

                patient_name = _clean_synthea_name(safe_name)
                for u in proj_v2["units"]:
                    if u["fields"].get("resourceType") == "Patient":
                        pname = _normalize_fhir_summary(u)
                        if pname and not pname.startswith("Patient ("):
                            patient_name = pname
                            break

                meta = {
                    "patient_id": pid,
                    "alias": None,
                    "name": patient_name,
                    "filename": safe_name,
                    "path": str(bundle_path),
                    "sha256": digest,
                    "split": "uploaded",
                    "source": "Uploaded",
                    "resources": len(entries),
                    "raw_tokens": raw_est_tokens,
                    "minified_tokens": min_est_tokens,
                    "decoded_note_tokens": 0,
                    "encounter_days": raw_counts.get("Encounter", 0),
                    "medication_requests": raw_counts.get("MedicationRequest", 0),
                    "allergies": safety["raw_allergy_count"],
                    "different_value_groups": 0,
                    "overflows_128k": min_est_tokens > 131072,
                    "mvp_spec": None,
                    "mvp_case": None,
                }
                tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp_bundle, bundle_path)
                os.replace(tmp_meta, meta_path)
                self._prune_uploads_dir()
            finally:
                for leftover in (tmp_bundle, tmp_meta):
                    if leftover.exists():
                        leftover.unlink(missing_ok=True)

        with self._lock:
            self._catalog = [p for p in self._catalog if p["patient_id"] != pid]
            self._catalog.insert(0, meta)
        return {k: v for k, v in meta.items() if k not in {"mvp_spec", "mvp_case", "path"}}

    def build_evidence_subgraph(self, patient_state, packed_entries, cited_entries=None):
        snap = patient_state["snapshot"]
        proj = patient_state["projection_v2"]
        units_by_idx = {u["entry_index"]: u for u in proj["units"]}
        cited_set = set(cited_entries or [])
        target_indices = list(dict.fromkeys(list(cited_set) + list(packed_entries or [])[:24]))

        patient_idx = None
        for idx, entry in enumerate(snap.entries):
            if (entry.get("resource") or {}).get("resourceType") == "Patient":
                patient_idx = idx
                break
        if patient_idx is not None and patient_idx not in target_indices:
            target_indices.insert(0, patient_idx)

        target_set = set(target_indices)
        nodes = []
        edges = []
        edge_seen = set()
        for idx in target_indices:
            if idx < 0 or idx >= len(snap.entries):
                continue
            res = snap.entries[idx].get("resource") or {}
            rt = res.get("resourceType", "Unknown")
            unit = units_by_idx.get(idx)
            summary = _normalize_fhir_summary(unit, res)
            nodes.append(
                {
                    "id": f"e{idx}",
                    "entry_index": idx,
                    "resource_type": rt,
                    "label": (summary[:30] + "…") if len(summary) > 30 else summary,
                    "summary": summary,
                    "date": _extract_primary_date(res),
                    "value": _extract_value_text(res),
                    "cited": idx in cited_set,
                    "is_center": idx == patient_idx,
                }
            )
            linked = False
            for rel_label, ref_url in _iter_refs_in_obj(res):
                for tgt_idx in snap.by_url.get(ref_url, []):
                    if tgt_idx in target_set and tgt_idx != idx:
                        ek = (f"e{idx}", f"e{tgt_idx}", rel_label)
                        if ek not in edge_seen:
                            edge_seen.add(ek)
                            edges.append({"source": f"e{idx}", "target": f"e{tgt_idx}", "label": rel_label})
                        linked = True
            if not linked and patient_idx is not None and idx != patient_idx:
                ek = (f"e{idx}", f"e{patient_idx}", "patient")
                if ek not in edge_seen:
                    edge_seen.add(ek)
                    edges.append({"source": f"e{idx}", "target": f"e{patient_idx}", "label": "patient"})
        return {"nodes": nodes, "edges": edges}

    def build_patient_timeline(self, patient_id):
        """Group clinical records cleanly under chronological Encounters with <=13-node subgraphs."""
        state = self.get_patient_state(patient_id)
        snap = state["snapshot"]
        proj = state["projection_v2"]

        enc_by_idx = {}
        enc_ref_map = {}
        for u in proj["units"]:
            idx = u["entry_index"]
            fields = u["fields"]
            if fields.get("resourceType") != "Encounter":
                continue
            entry = snap.entries[idx]
            res = entry.get("resource") or {}
            period = res.get("period") or {}
            cls_obj = res.get("class") or {}
            enc_by_idx[idx] = {
                "id": f"e{idx}",
                "entry_index": idx,
                "resource_type": "Encounter",
                "summary": _normalize_fhir_summary(u, res),
                "date": (_extract_primary_date(res) or "")[:19],
                "end_date": (period.get("end") or "")[:19],
                "status": res.get("status") or "",
                "class_code": cls_obj.get("code") or "",
                "items": [],
            }
            full_url = entry.get("fullUrl")
            if isinstance(full_url, str) and full_url:
                enc_ref_map[full_url] = idx
            if res.get("id"):
                enc_ref_map[f"Encounter/{res['id']}"] = idx

        # Also map url -> entry_index for secondary encounter hop (e.g., DiagnosticReport -> Observation)
        url_to_enc = dict(enc_ref_map)
        pending_units = []
        for u in proj["units"]:
            idx = u["entry_index"]
            fields = u["fields"]
            rt = fields.get("resourceType")
            if rt in {"Patient", "Encounter"}:
                continue
            res = snap.entries[idx].get("resource") or {}
            linked_enc = None
            for _, ref_url in _iter_refs_in_obj(res):
                if ref_url in enc_ref_map:
                    linked_enc = enc_ref_map[ref_url]
                    break
            item = {
                "id": f"e{idx}",
                "entry_index": idx,
                "resource_type": rt,
                "summary": _normalize_fhir_summary(u, res),
                "value": _extract_value_text(res),
                "date": (_extract_primary_date(res) or "")[:10],
                "code": _extract_primary_code(res),
            }
            if linked_enc is not None:
                enc_by_idx[linked_enc]["items"].append(item)
                f_url = snap.entries[idx].get("fullUrl")
                if f_url:
                    url_to_enc[f_url] = linked_enc
            else:
                pending_units.append((idx, res, item))

        unlinked = []
        for idx, res, item in pending_units:
            linked_enc = None
            for _, ref_url in _iter_refs_in_obj(res):
                if ref_url in url_to_enc:
                    linked_enc = url_to_enc[ref_url]
                    break
            if linked_enc is not None and linked_enc in enc_by_idx:
                enc_by_idx[linked_enc]["items"].append(item)
            else:
                unlinked.append(item)

        group_order = ("Condition", "MedicationRequest", "Procedure", "Observation", "DiagnosticReport")
        encounters = []
        for enc in enc_by_idx.values():
            items = enc.pop("items")
            counts = Counter(it["resource_type"] for it in items)
            groups = {
                "Condition": [],
                "MedicationRequest": [],
                "Procedure": [],
                "Observation": [],
                "DiagnosticReport": [],
                "Other": [],
            }
            for it in items:
                rt = it["resource_type"]
                if rt in {"Medication", "MedicationAdministration"}:
                    groups["MedicationRequest"].append(it)
                elif rt in groups:
                    groups[rt].append(it)
                else:
                    groups["Other"].append(it)

            # Build small clean focused subgraph (Encounter center + up to 12 diverse linked records)
            picked = []
            seen_ids = {enc["id"]}
            for gname in ("Condition", "MedicationRequest", "Procedure", "DiagnosticReport", "Other", "Observation"):
                cap = 4 if gname in {"Condition", "MedicationRequest", "Procedure"} else 3
                for it in groups[gname][:cap]:
                    if it["id"] not in seen_ids and len(picked) < 12:
                        seen_ids.add(it["id"])
                        picked.append(it)
            if len(picked) < 12:
                for it in items:
                    if it["id"] not in seen_ids and len(picked) < 12:
                        seen_ids.add(it["id"])
                        picked.append(it)

            sub_nodes = [
                {
                    "id": enc["id"],
                    "entry_index": enc["entry_index"],
                    "resource_type": "Encounter",
                    "label": (enc["summary"][:28] + "…") if len(enc["summary"]) > 28 else enc["summary"],
                    "summary": enc["summary"],
                    "date": enc["date"][:10] if enc["date"] else None,
                    "value": enc["status"] or None,
                    "is_center": True,
                    "cited": False,
                }
            ]
            sub_edges = []
            for it in picked:
                sub_nodes.append(
                    {
                        "id": it["id"],
                        "entry_index": it["entry_index"],
                        "resource_type": it["resource_type"],
                        "label": (it["summary"][:26] + "…") if len(it["summary"]) > 26 else it["summary"],
                        "summary": it["summary"],
                        "date": it["date"] or None,
                        "value": it["value"],
                        "is_center": False,
                        "cited": False,
                    }
                )
                sub_edges.append({"source": it["id"], "target": enc["id"], "label": "encounter"})

            enc["total_linked"] = len(items)
            enc["counts_by_type"] = dict(counts.most_common())
            enc["groups"] = {k: v for k, v in groups.items() if v}
            enc["subgraph"] = {"nodes": sub_nodes, "edges": sub_edges}
            encounters.append(enc)

        encounters.sort(key=lambda e: (e["date"] or "", e["entry_index"]), reverse=True)
        unlinked.sort(key=lambda it: (it["date"] or "", it["entry_index"]), reverse=True)
        return {
            "patient_id": state["meta"]["patient_id"],
            "patient_name": state["meta"]["name"],
            "encounters_count": len(encounters),
            "encounters": encounters,
            "unlinked_count": len(unlinked),
            "unlinked": unlinked[:80],
        }

    def build_audit_summary(self, router_pred, tool_trace, packed_entries, token_tiers):
        """Produce a plain-English audit summary alongside the technical trace."""
        family = (router_pred or {}).get("query_family") or ""
        if family.startswith("baseline_"):
            q_label = f"{family.replace('baseline_', '').upper()} search baseline"
        else:
            q_label = _QUERY_FAMILY_LABELS.get(family, "clinical chart")

        checked_total = 0
        steps = []
        for s in tool_trace or []:
            tname = s.get("tool")
            op_name = s.get("op")
            if op_name == "ACTIVE_SNAPSHOT" or tname == "active_snapshot":
                snap_n = len(s.get("matched_entries") or s.get("entries") or [])
                checked_total += snap_n
                steps.append(f"Projected 5-pillar active clinical snapshot ({snap_n} prioritized records).")
            elif tname == "discover_patient_codes":
                matched_n = len(s.get("matched_codes") or [])
                terms_n = len(s.get("expanded_terms") or [])
                checked_total += len(s.get("matched_entries") or [])
                steps.append(f"Matched {matched_n} coded concept(s) across {terms_n} search term(s).")
            elif op_name == "CONCEPT_FILTER" or tname == "filter_resources":
                scanned = int(s.get("scanned_count") or s.get("scanned_total") or 0)
                matched = int(s.get("matched_total", len(s.get("entries") or s.get("matched_entries") or [])))
                rtypes = ", ".join((s.get("filters_applied") or {}).get("resource_types") or s.get("resource_types") or ["clinical"])
                checked_total += scanned or matched
                steps.append(f"Filtered {scanned} {rtypes} record(s); {matched} matched criteria.")
            elif op_name == "TEMPORAL_SERIES" or tname == "temporal_extremes":
                series_list = s.get("series") or []
                total_readings = sum(int(sr.get("count") or 0) for sr in series_list)
                coll_cnt = sum(len(sr.get("collisions") or []) for sr in series_list)
                checked_total += total_readings
                steps.append(
                    f"Ordered {total_readings} timestamped reading(s) across {len(series_list)} lab series"
                    + (f" ({coll_cnt} same-timestamp discrepancy flagged)." if coll_cnt else ".")
                )
            elif op_name == "NEIGHBORHOOD" or tname == "join_references":
                joined_n = len(s.get("all_entries") or s.get("matched_entries") or [])
                checked_total += joined_n
                steps.append(f"Traversed 2-hop encounter star, linking {joined_n} related clinical record(s).")
            elif op_name == "UNINDEXED_SCAN" or tname == "query_unindexed_resources":
                raw_n = len(s.get("entries") or s.get("matched_entries") or [])
                checked_total += raw_n
                steps.append(f"Inspected {raw_n} billing/admin record(s) directly from the raw FHIR bundle.")
            elif op_name == "HYBRID_SEARCH" or tname == "hybrid_search":
                hs_n = len(s.get("entries") or s.get("matched_entries") or [])
                checked_total += hs_n
                steps.append(f"Ran semantic + keyword search, ranking {hs_n} relevant clinical record(s).")

        packed_n = len(packed_entries or [])
        red_pct = round(float((token_tiers or {}).get("reduction_vs_raw") or 0.0) * 100, 1)
        headline = f"Identified {q_label} query"
        if checked_total > 0:
            headline += f" · Checked {checked_total} record(s)"
        headline += f" · Packed {packed_n} into context ({red_pct}% smaller than raw chart)"
        return {"headline": headline, "steps": steps}

    def build_ui_widgets(self, patient_state, router_pred, tool_trace, packed_entries):
        """Derive structured, verified visual widget payloads strictly reflecting packed context."""
        snap = patient_state["snapshot"]
        proj = patient_state["projection_v2"]
        safety = patient_state["safety"]
        units_by_idx = {u["entry_index"]: u for u in proj["units"]}
        packed_list = list(packed_entries or [])
        packed_set = set(packed_list)
        packed_rank = {idx: pos for pos, idx in enumerate(packed_list)}

        lab_trends = []
        seen_codes = set()
        for step in tool_trace or []:
            if step.get("tool") != "temporal_extremes":
                continue
            for s in step.get("series") or []:
                code = s.get("code") or s.get("display")
                if not code or code in seen_codes:
                    continue
                seen_codes.add(code)
                coll_entries = {e for c in (s.get("collisions") or []) for e in (c.get("entries") or [])}
                points = []
                for idx in s.get("entries") or []:
                    if idx < 0 or idx >= len(snap.entries):
                        continue
                    res = snap.entries[idx].get("resource") or {}
                    vq = res.get("valueQuantity") or {}
                    num = vq.get("value")
                    if isinstance(num, bool) or not isinstance(num, (int, float)):
                        continue
                    points.append(
                        {
                            "id": f"e{idx}",
                            "entry_index": idx,
                            "time": res.get("effectiveDateTime") or _extract_primary_date(res) or "",
                            "value": str(num),
                            "numeric_value": float(num),
                            "is_collision": idx in coll_entries,
                            "in_pack": idx in packed_set,
                        }
                    )
                points.sort(key=lambda p: (p["time"], p["entry_index"]))
                lab_trends.append(
                    {
                        "code": s.get("code"),
                        "display": s.get("display"),
                        "unit_code": s.get("unit_code"),
                        "count": s.get("count", len(points)),
                        "packed_point_count": sum(1 for p in points if p["in_pack"]),
                        "earliest": s.get("earliest"),
                        "latest": s.get("latest"),
                        "delta": s.get("delta"),
                        "delta_status": s.get("delta_status"),
                        "collisions": s.get("collisions") or [],
                        "points": points,
                    }
                )
                if len(lab_trends) >= 2:
                    break

        med_safety = None
        med_types = {"MedicationRequest", "Medication", "MedicationAdministration"}
        is_med_query = (router_pred or {}).get("query_family") == "medication_allergy_check"
        med_filter_steps = [
            s
            for s in (tool_trace or [])
            if s.get("tool") == "filter_resources"
            and set((s.get("filters_applied") or {}).get("resource_types") or s.get("resource_types") or [])
            & (med_types | {"AllergyIntolerance"})
        ]
        if is_med_query or med_filter_steps:
            total_med_requests_in_chart = sum(
                1 for u in proj["units"] if u["fields"].get("resourceType") == "MedicationRequest"
            )
            total_med_records_in_chart = sum(
                1 for u in proj["units"] if u["fields"].get("resourceType") in med_types
            )
            max_by_type = Counter()
            for s in med_filter_steps:
                for rt_name, cnt in (s.get("scanned_by_type") or {}).items():
                    max_by_type[rt_name] = max(max_by_type[rt_name], int(cnt))
            if med_filter_steps:
                if max_by_type:
                    scanned_med_requests = min(
                        total_med_requests_in_chart,
                        max_by_type.get("MedicationRequest", 0),
                    )
                    scanned_total_records = min(
                        total_med_records_in_chart,
                        sum(max_by_type.get(t, 0) for t in med_types),
                    )
                else:
                    raw_max = max((int(s.get("scanned_total") or 0) for s in med_filter_steps), default=total_med_requests_in_chart)
                    scanned_med_requests = min(total_med_requests_in_chart, raw_max)
                    scanned_total_records = min(total_med_records_in_chart, raw_max)
            else:
                scanned_med_requests = total_med_requests_in_chart
                scanned_total_records = total_med_records_in_chart

            all_matched_indices = []
            for s in med_filter_steps:
                for idx in s.get("entries") or []:
                    unit = units_by_idx.get(idx)
                    if unit and unit["fields"].get("resourceType") in med_types:
                        all_matched_indices.append(idx)
            if not med_filter_steps and not all_matched_indices:
                for idx in packed_list:
                    unit = units_by_idx.get(idx)
                    if unit and unit["fields"].get("resourceType") in med_types:
                        all_matched_indices.append(idx)
            all_matched_indices = list(dict.fromkeys(all_matched_indices))

            packed_med_indices = sorted(
                [idx for idx in all_matched_indices if idx in packed_set],
                key=lambda i: packed_rank.get(i, 10**6),
            )
            unpacked_med_indices = [idx for idx in all_matched_indices if idx not in packed_set]

            def _make_med_item(idx):
                unit = units_by_idx.get(idx)
                res = snap.entries[idx].get("resource") or {}
                return {
                    "id": f"e{idx}",
                    "entry_index": idx,
                    "resource_type": res.get("resourceType", "MedicationRequest"),
                    "name": _normalize_fhir_summary(unit, res),
                    "status": res.get("status") or "",
                    "date": (_extract_primary_date(res) or "")[:10],
                    "code": _extract_primary_code(res),
                }

            med_safety = {
                "scanned_meds": scanned_med_requests,
                "scanned_med_requests": scanned_med_requests,
                "scanned_total_records": scanned_total_records,
                "total_matched": len(packed_med_indices) + len(unpacked_med_indices),
                "packed_count": len(packed_med_indices),
                "unpacked_count": len(unpacked_med_indices),
                "matched_meds": len(packed_med_indices),
                "verified_true_negative": bool(med_filter_steps)
                and len(packed_med_indices) == 0
                and len(unpacked_med_indices) == 0
                and scanned_med_requests >= total_med_requests_in_chart,
                "allergy_count": safety.get("allergy_count", 0),
                "raw_allergy_count": safety.get("raw_allergy_count", 0),
                "matched_items": [_make_med_item(idx) for idx in packed_med_indices[:8]],
                "omitted_items": [_make_med_item(idx) for idx in unpacked_med_indices[:6]],
            }

        counts_by_type = Counter()
        for idx in packed_list:
            if 0 <= idx < len(snap.entries):
                rt = (snap.entries[idx].get("resource") or {}).get("resourceType", "Resource")
                if rt != "Patient":
                    counts_by_type[rt] += 1

        return {
            "lab_trends": lab_trends,
            "med_safety": med_safety,
            "evidence_strip": {
                "total_packed": len(packed_list),
                "counts_by_type": dict(counts_by_type.most_common()),
            },
        }

    def _run_router_preview(self, state, question, budget_choice, emit, rewritten_question=None):
        t_start = time.perf_counter()
        snap = state["snapshot"]
        toks = self._ensure_tokenizers()
        qvec, vec_receipt = self._encode_query_fast(question, snap.sha256)
        degraded_encoder = bool(vec_receipt.get("fallback_zero_vec"))
        effective_qvec = None if degraded_encoder else qvec
        indexing_in_progress = False
        if not degraded_encoder and state.get("vectors_v2") is None and state.get("vectors") is None:
            _, _, indexing_in_progress = self._ensure_patient_vectors_v2(state)

        router_pred = dict(self._predict_router_safe(question, effective_qvec, vec_receipt))
        resolved_budget = (
            _resolve_adaptive_budget(router_pred, question)
            if budget_choice == "adaptive"
            else _validate_studio_budget(int(budget_choice))
        )

        local_unit_tokens = self._snapshot_unit_tokens(state)
        state_for_run = {
            **state,
            "_precomputed_query_vector": effective_qvec,
            "_precomputed_router_prediction": router_pred,
            "unit_tokens": local_unit_tokens,
        }
        if degraded_encoder or indexing_in_progress:
            state_for_run["vectors"] = None
            state_for_run["vectors_v2"] = None

        agent = ContextRouterAgent(
            router=None if degraded_encoder else self.router,
            encoder_model=None,
            qwen_tokenizer=toks["qwen"],
            budget_tokenizer=toks["budget"],
            models_config=self.models_config,
            retrieval_config=self.retrieval_config,
            generation_config=self.generation_config,
            provider_config=resolve_provider_config(),
            llm_caller=self.llm_caller,
        )
        res = agent.run(
            state_for_run,
            question,
            budget=resolved_budget,
            call_id=f"preview-{uuid.uuid4().hex[:8]}",
            deterministic_only=True,
        )
        self._merge_unit_tokens(state, local_unit_tokens)

        tool_trace = list(res.get("tool_trace") or [])
        retrieval_mode = self._resolve_retrieval_mode(
            "router_preview",
            state_for_run,
            degraded_encoder=degraded_encoder,
            tool_trace=tool_trace,
            indexing_in_progress=indexing_in_progress,
        )
        router_out = dict(res["router"])
        if degraded_encoder:
            router_out["fallback_reason"] = "encoder_fallback_bm25_only"
        router_out["retrieval_mode"] = retrieval_mode
        router_out["vectors_v2_source"] = state.get("vectors_v2_source", "none")
        router_out["indexing_in_progress"] = indexing_in_progress
        emit("router", router_out)

        emit(
            "tools",
            {
                "rounds_executed": (res.get("plan") or {}).get("rounds_executed", 1),
                "steps": [
                    {
                        "tool": s.get("tool"),
                        "summary": f"matched {s.get('matched_total', len(s.get('entries', s.get('matched_entries', s.get('all_entries', [])))))}",
                    }
                    for s in tool_trace
                ],
            },
        )

        pack = res["pack"]
        packed_entries = list(pack["entries"])
        cert = res["certificate"]
        emit(
            "pack",
            {
                "resolved_budget": resolved_budget,
                "packed_count": len(packed_entries),
                "packed_tokens": pack["tokens"],
                "certificate": cert["certificate_text"],
            },
        )

        safety_ctx = res.get("safety_context") or state["safety"]
        safety_entries = list(safety_ctx.get("entries") or [])
        display_entries = [i for i in packed_entries if i not in safety_entries[:1]] or packed_entries
        all_units_by_idx = res["all_units_by_idx"]
        claims = []
        for idx in display_entries[:6]:
            raw_entry = snap.entries[idx].get("resource") or {}
            unit = all_units_by_idx.get(idx)
            rt = raw_entry.get("resourceType", "Resource")
            summ = _normalize_fhir_summary(unit, raw_entry)
            val = _extract_value_text(raw_entry)
            dt = _extract_primary_date(raw_entry)
            stmt = f"{rt}: {summ}"
            if val:
                stmt += f" ({val})"
            if dt:
                stmt += f" [{dt[:10]}]"
            claims.append(
                {
                    "text": stmt,
                    "citations": [{"id": f"e{idx}", "pointer": f"/entry/{idx}/resource/resourceType", "value": rt}],
                }
            )
        if not claims:
            claims.append({"text": safety_ctx["banner_text"], "citations": []})

        raw_tok = max(state.get("raw_tokens") or (res.get("token_tiers") or {}).get("raw_tokens") or 1, 1)
        token_tiers = {
            "raw_tokens": raw_tok,
            "packed_tokens": pack["tokens"],
            "reduction_vs_raw": 1.0 - (pack["tokens"] / raw_tok),
        }
        preview_answer = {
            "claims": claims,
            "gaps": [
                "Local Preview ($0): records retrieved and verified locally without calling a generative model. Switch to Clinical Agent for full clinical synthesis."
            ],
        }
        preview_verification = {
            "final": {
                "tier1_passed": True,
                "tier1_errors": [],
                "tier2_passed": True,
                "tier2_errors": [],
                "checked_dates": 0,
                "checked_numbers": 0,
                "all_passed": True,
            },
            "repair_attempts": 0,
        }
        ui_blocks = build_ui_blocks(state, tool_trace, cert, packed_entries)
        citation_previews = build_citation_previews(state, preview_answer, cert, preview_verification)
        payload = {
            "session_id": f"sess-{uuid.uuid4().hex[:10]}",
            "mode": "router_preview",
            "turn_type": "chart_query",
            "rewritten_question": rewritten_question,
            "patient_id": state["meta"]["patient_id"],
            "patient_name": state["meta"]["name"],
            "question": question,
            "budget_requested": str(budget_choice),
            "budget_resolved": resolved_budget,
            "status": "router_preview_verified",
            "retrieval_mode": retrieval_mode,
            "vectors_v2_source": state.get("vectors_v2_source", "none"),
            "indexing_in_progress": indexing_in_progress,
            "router": router_out,
            "plan": res.get("plan"),
            "graph_ops": (res.get("plan") or {}).get("graph_ops", []),
            "tool_trace": [
                {
                    "round": s.get("round", 1),
                    "tool": s.get("tool"),
                    "op": s.get("op"),
                    "cert_id": s.get("cert_id"),
                    "params": s.get("params") or {},
                    "scanned_count": s.get("scanned_count"),
                    "matched_entries": s.get("entries", s.get("matched_entries", s.get("all_entries", []))),
                    "matched_codes": s.get("matched_codes", []),
                    "series": s.get("series", []),
                    "raw_counts_by_type": s.get("raw_counts_by_type"),
                }
                for s in tool_trace
            ],
            "audit_summary": self.build_audit_summary(router_out, tool_trace, packed_entries, token_tiers),
            "safety_context": {
                "demographics": safety_ctx["banner_text"].splitlines()[1]
                if len(safety_ctx["banner_text"].splitlines()) > 1
                else safety_ctx["banner_text"],
                "allergy_count": safety_ctx["allergy_count"],
                "raw_allergy_count": safety_ctx["raw_allergy_count"],
                "banner_text": safety_ctx["banner_text"],
            },
            "certificate": cert,
            "answer": preview_answer,
            "verification": preview_verification,
            "token_tiers": token_tiers,
            "provider_cost_upper_estimate_usd": 0.0,
            "elapsed_seconds": round(time.perf_counter() - t_start, 3),
            "ui_blocks": ui_blocks,
            "citation_previews": citation_previews,
            "ui_widgets": self.build_ui_widgets(state, router_out, tool_trace, packed_entries),
            "evidence_graph": self.build_evidence_subgraph(state, packed_entries, display_entries[:6]),
        }
        self._save_session(payload)
        emit("complete", payload)
        return payload

    def _execute_verified_chart_pipeline(
        self,
        state,
        effective_q,
        display_q,
        mode,
        budget,
        emit=None,
        rewritten_question=None,
    ):
        def _emit(ev_type, data):
            if emit:
                emit(ev_type, data)

        provider_cfg = resolve_provider_config()
        deadline_monotonic = time.monotonic() + self._turn_deadline_seconds
        toks = self._ensure_tokenizers()
        qvec, vec_receipt = self._encode_query_fast(effective_q, state["snapshot"].sha256)
        degraded_encoder = bool(vec_receipt.get("fallback_zero_vec"))
        effective_qvec = None if degraded_encoder else qvec
        indexing_in_progress = False
        if (
            mode in {"agent", "qwen"}
            and not degraded_encoder
            and state.get("vectors_v2") is None
            and state.get("vectors") is None
        ):
            _, _, indexing_in_progress = self._ensure_patient_vectors_v2(state)
        local_unit_tokens = self._snapshot_unit_tokens(state)

        pre_router_pred = None
        if budget == "adaptive":
            pre_router_pred = self._predict_router_safe(effective_q, effective_qvec, vec_receipt)
            resolved_budget = _resolve_adaptive_budget(pre_router_pred, effective_q)
        else:
            resolved_budget = _validate_studio_budget(int(budget))

        if mode == "agent":
            def _streaming_llm(request, call_id, provider_config=None):
                stage_model = (provider_config or provider_cfg).get("model", provider_cfg["model"])
                if call_id.endswith("-plan"):
                    _emit("planner", {"status": "generating_plan", "model": stage_model})
                elif call_id.endswith("-repair"):
                    _emit("repair", {"status": "repairing_citations", "model": stage_model})
                else:
                    _emit("summarizer", {"status": "generating_grounded_answer", "model": stage_model})
                return self.llm_caller(request, call_id, provider_config=provider_config)

            agent = ContextRouterAgent(
                router=None if degraded_encoder else self.router,
                encoder_model=None,
                qwen_tokenizer=toks["qwen"],
                budget_tokenizer=toks["budget"],
                models_config=self.models_config,
                retrieval_config=self.retrieval_config,
                generation_config=self.generation_config,
                provider_config=provider_cfg,
                llm_caller=_streaming_llm,
            )
            state_for_run = {
                **state,
                "_precomputed_query_vector": effective_qvec,
                "unit_tokens": local_unit_tokens,
            }
            if pre_router_pred is not None:
                state_for_run["_precomputed_router_prediction"] = pre_router_pred
            if degraded_encoder or indexing_in_progress:
                # Avoid dense vector dot-products when query encoding degraded or indexing is still running.
                state_for_run["vectors"] = None
                state_for_run["vectors_v2"] = None
            res = agent.run(
                state_for_run,
                effective_q,
                budget=resolved_budget,
                call_id=f"webapp-{uuid.uuid4().hex[:8]}",
                deadline_monotonic=deadline_monotonic,
            )
            self._merge_unit_tokens(state, local_unit_tokens)
            if degraded_encoder:
                res["router"]["fallback_reason"] = "encoder_fallback_bm25_only"
            retrieval_mode = self._resolve_retrieval_mode(
                "agent",
                state_for_run,
                degraded_encoder=degraded_encoder,
                tool_trace=res.get("tool_trace"),
                indexing_in_progress=indexing_in_progress,
            )
            res["router"]["retrieval_mode"] = retrieval_mode
            res["router"]["vectors_v2_source"] = state.get("vectors_v2_source", "none")
            res["router"]["indexing_in_progress"] = indexing_in_progress
            _emit("router", res["router"])
            _emit("tools", {"rounds_executed": res["plan"].get("rounds_executed", 1), "steps": res["tool_trace"]})
            _emit("verifier", res["verification"])

            cited_idx = sorted(
                {
                    int(c["pointer"].split("/")[2])
                    for cl in (res["answer"].get("claims") or [])
                    for c in (cl.get("citations") or [])
                    if isinstance(c.get("pointer"), str) and c["pointer"].startswith("/entry/")
                }
            )
            ui_blocks = build_ui_blocks(
                state,
                res.get("tool_trace"),
                res.get("certificate"),
                res["pack"]["entries"],
            )
            citation_previews = build_citation_previews(
                state,
                res.get("answer"),
                res.get("certificate"),
                res.get("verification"),
            )
            payload = {
                "session_id": f"sess-{uuid.uuid4().hex[:10]}",
                "mode": "agent",
                "turn_type": "chart_lookup",
                "rewritten_question": rewritten_question,
                "patient_id": state["meta"]["patient_id"],
                "patient_name": state["meta"]["name"],
                "question": display_q,
                "budget_requested": str(budget),
                "budget_resolved": resolved_budget,
                "retrieval_mode": retrieval_mode,
                "vectors_v2_source": state.get("vectors_v2_source", "none"),
                "indexing_in_progress": indexing_in_progress,
                **res,
                "graph_ops": (res.get("plan") or {}).get("graph_ops", []),
                "elapsed_seconds": round(res.get("end_to_end_seconds", 0.0), 3),
                "audit_summary": self.build_audit_summary(res.get("router"), res.get("tool_trace"), res["pack"]["entries"], res.get("token_tiers")),
                "ui_blocks": ui_blocks,
                "citation_previews": citation_previews,
                "ui_widgets": self.build_ui_widgets(state, res.get("router"), res.get("tool_trace"), res["pack"]["entries"]),
                "evidence_graph": self.build_evidence_subgraph(state, res["pack"]["entries"], cited_idx),
            }
            payload.pop("pack", None)
            payload["pack_summary"] = {
                "entries_count": len(res["pack"]["entries"]),
                "tokens": res["pack"]["tokens"],
            }
            return payload

        # Flat baselines: qwen or bm25 (lazily materialize v1 projection + BM25 index).
        self._ensure_v1_state(state)
        retrieval_mode = self._resolve_retrieval_mode(
            mode,
            state,
            degraded_encoder=degraded_encoder,
            indexing_in_progress=indexing_in_progress,
        )
        router_stub = {
            "query_family": f"baseline_{mode}",
            "family_confidence": 0.0 if (mode == "qwen" and effective_qvec is None) else 1.0,
            "fallback_to_hybrid": bool(mode == "qwen" and (effective_qvec is None or indexing_in_progress)),
            "fallback_reason": "encoder_fallback_bm25_only" if (mode == "qwen" and effective_qvec is None) else None,
            "retrieval_mode": retrieval_mode,
            "vectors_v2_source": state.get("vectors_v2_source", "none"),
            "indexing_in_progress": indexing_in_progress,
        }
        _emit("router", router_stub)
        pack_units = state["projection"]["units"]
        if mode == "qwen" and effective_qvec is not None and not indexing_in_progress and state.get("vectors_v2") is not None:
            scores = state["vectors_v2"] @ effective_qvec
            order = rank_resources(state["fragments_v2"], scores)
            pack_units = state["projection_v2"]["units"]
        elif mode == "qwen" and effective_qvec is not None and not indexing_in_progress and state.get("vectors") is not None:
            scores = state["vectors"] @ effective_qvec
            order = rank_resources(state["fragments"], scores)
        elif mode == "qwen" and effective_qvec is not None:
            search_state = {**state, "vectors": None, "vectors_v2": None} if indexing_in_progress else state
            hs = hybrid_search(search_state, effective_q, top_k=50, query_vector=effective_qvec)
            order = hs["entries"]
            pack_units = state["projection_v2"]["units"]
            retrieval_mode = "hybrid_dense_bm25" if (hs.get("used_dense") and not indexing_in_progress) else "bm25_fallback"
            router_stub["retrieval_mode"] = retrieval_mode
        else:
            scores = state["bm25"].scores(effective_q)
            order = rank_resources(state["fragments"], scores)
        pack = pack_resources(
            order,
            pack_units,
            toks["budget"],
            resolved_budget,
            unit_tokens=local_unit_tokens,
        )
        self._merge_unit_tokens(state, local_unit_tokens)
        pack.update({"source_sha256": state["snapshot"].sha256, "source_path": state["case"]["source_path"]})
        snapshot, selected = verified_evidence(state["case"], pack)
        _emit("pack", {"resolved_budget": resolved_budget, "packed_count": len(pack["entries"]), "packed_tokens": pack["tokens"]})
        _emit("summarizer", {"status": "generating_baseline_answer", "model": provider_cfg["model"]})
        active_cfg = {
            **self.generation_config,
            "model": provider_cfg["model"],
            "max_request_bytes": max(int(self.generation_config.get("max_request_bytes", 65536)), resolved_budget * 8),
        }
        req = request_for(effective_q, pack["text"], active_cfg)
        raw = self.llm_caller(
            req,
            f"webapp-{uuid.uuid4().hex[:8]}",
            provider_config={**provider_cfg, "_deadline_monotonic": deadline_monotonic},
        )
        content, accounting = validate_llm_response(raw, req, active_cfg, provider_config=provider_cfg)
        verification = verify_answer(content, snapshot, selected)
        final_verification = {k: v for k, v in verification.items() if k != "tier1_result"}
        verification_block = {"final": final_verification, "repair_attempts": 0}
        _emit("verifier", verification_block)
        if verification["tier1_passed"] and verification["tier1_result"] is not None:
            parsed = json.loads(content)
            checks = verification["tier1_result"]
            answer = {"claims": checks["canonical_claims"], "gaps": parsed.get("gaps", [])}
        else:
            checks = {"citation_integrity": False}
            try:
                parsed = json.loads(content)
                answer = parsed if isinstance(parsed, dict) and "claims" in parsed else {"claims": [], "gaps": ["Answer verification failed."]}
            except Exception:
                answer = {"claims": [], "gaps": ["Answer verification failed."]}
        status = "passed_integrity" if verification["all_passed"] else "failed"
        cited_idx = sorted(
            {
                int(c["pointer"].split("/")[2])
                for cl in (answer.get("claims") or [])
                for c in (cl.get("citations") or [])
                if isinstance(c.get("pointer"), str) and c["pointer"].startswith("/entry/")
            }
        )
        token_tiers = {
            "raw_tokens": max(state["raw_tokens"] or 1, 1),
            "packed_tokens": pack["tokens"],
            "reduction_vs_raw": 1.0 - pack["tokens"] / max(state["raw_tokens"] or 1, 1),
        }
        return {
            "session_id": f"sess-{uuid.uuid4().hex[:10]}",
            "mode": mode,
            "turn_type": "chart_lookup",
            "rewritten_question": rewritten_question,
            "patient_id": state["meta"]["patient_id"],
            "patient_name": state["meta"]["name"],
            "question": display_q,
            "budget_requested": str(budget),
            "budget_resolved": resolved_budget,
            "status": status,
            "retrieval_mode": retrieval_mode,
            "vectors_v2_source": state.get("vectors_v2_source", "none"),
            "indexing_in_progress": indexing_in_progress,
            "router": router_stub,
            "answer": answer,
            "checks": checks,
            "verification": verification_block,
            "token_tiers": token_tiers,
            "audit_summary": self.build_audit_summary(router_stub, [], pack["entries"], token_tiers),
            "ui_blocks": [],
            "citation_previews": build_citation_previews(state, answer, None, verification_block),
            "ui_widgets": self.build_ui_widgets(state, None, [], pack["entries"]),
            "evidence_graph": self.build_evidence_subgraph(state, pack["entries"], cited_idx),
            **accounting,
        }

    def stream_query(
        self,
        patient_id,
        question,
        mode="router_preview",
        budget="4096",
        emit=None,
        history=None,
        thread_id=None,
    ):
        def _emit(ev_type, data):
            if emit:
                emit(ev_type, data)

        if not isinstance(question, str) or not question.strip() or len(question) > 2000:
            _emit("error", {"error": "Question must be 1–2,000 characters."})
            return None
        if mode not in {"router_preview", "agent", "qwen", "bm25"}:
            _emit("error", {"error": f"Unsupported mode: {mode}"})
            return None

        clean_q = question.strip()
        t_start = time.perf_counter()
        try:
            state = self.get_patient_state(patient_id)
            snap = self._get_fresh_snapshot(state)

            # Local Preview ($0) bypasses LangGraph orchestrator completely (0 LLM calls).
            if mode == "router_preview":
                _emit(
                    "verify_hash",
                    {
                        "patient_id": state["meta"]["patient_id"],
                        "patient_name": state["meta"]["name"],
                        "sha256": snap.sha256,
                        "verified": True,
                    },
                )
                _emit(
                    "safety_context",
                    {
                        "banner_text": state["safety"]["banner_text"],
                        "allergy_count": state["safety"]["allergy_count"],
                    },
                )
                return self._run_router_preview(state, clean_q, budget, _emit)

            cov = state["projection_v2"].get("coverage", {})
            indexed_total = sum((cov.get("included_counts") or {}).values())
            excluded_total = sum((cov.get("excluded_counts") or {}).values())
            patient_summary = (
                f"{state['meta']['name']} ({indexed_total} indexed clinical FHIR records, "
                f"{excluded_total} Option A billing/admin records; allergies={state['safety']['raw_allergy_count']})"
            )
            effective_thread_id = (
                str(thread_id).strip() if thread_id and str(thread_id).strip() else f"ephemeral-{uuid.uuid4().hex[:10]}"
            )
            graph_input = {
                "thread_id": effective_thread_id,
                "patient_id": state["meta"]["patient_id"],
                "patient_name": state["meta"]["name"],
                "patient_summary": patient_summary,
                "safety_banner": state["safety"]["banner_text"],
                "mode": mode,
                "budget": str(budget),
                "user_question": clean_q,
                "client_history": list(history or []),
                "chart_result": None,
                "clinical_context": "",
                "final_payload": None,
            }
            with self._checkpointer.thread_lock(effective_thread_id):
                out = self._chat_graph.invoke(
                    graph_input,
                    config={"configurable": {"thread_id": effective_thread_id, "emit": _emit}},
                )
            payload = dict(out["final_payload"])
            payload["thread_id"] = effective_thread_id
            payload["elapsed_seconds"] = round(time.perf_counter() - t_start, 3)
            self._save_session(payload)
            _emit("complete", payload)
            return payload

        except Exception as err:
            _emit(
                "error",
                {
                    "error_type": type(err).__name__,
                    "error": (
                        f"{type(err).__name__}: {err}. Check PORTKEY_API_KEY / LLM_BACKEND configuration, "
                        "or run in zero-cost Router Preview mode."
                    ),
                },
            )
            return None

    def _save_session(self, payload):
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        sid = payload["session_id"]
        summary = {
            "session_id": sid,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "mode": payload.get("mode"),
            "patient_id": payload.get("patient_id"),
            "patient_name": payload.get("patient_name"),
            "question": payload.get("question"),
            "status": payload.get("status"),
            "budget_resolved": payload.get("budget_resolved"),
            "packed_tokens": (payload.get("token_tiers") or {}).get("packed_tokens"),
            "cost_usd": payload.get("provider_cost_upper_estimate_usd", 0.0),
        }
        with self._lock:
            (self.sessions_dir / f"{sid}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            with (self.sessions_dir / "ledger.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(summary) + "\n")
            sess_files = sorted(self.sessions_dir.glob("sess-*.json"), key=lambda p: p.stat().st_mtime)
            excess = len(sess_files) - MAX_SESSIONS_KEEP
            if excess > 0:
                for old_file in sess_files[:excess]:
                    old_file.unlink(missing_ok=True)

    def list_sessions(self, limit=40):
        ledger = self.sessions_dir / "ledger.jsonl"
        if not ledger.exists():
            return []
        rows = []
        for line in ledger.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
        return list(reversed(rows[-limit:]))

    def get_benchmarks(self):
        out = {}
        docs_bench = Path(__file__).resolve().parents[2] / "documentation" / "benchmarks"
        mapping = {
            "milestone3_part_b": docs_bench / "part-b-eval.json"
            if (docs_bench / "part-b-eval.json").exists()
            else Path("results/part-b-eval.json"),
            "v15_verifier_audit": docs_bench / "verifier_false_positive_audit.json"
            if (docs_bench / "verifier_false_positive_audit.json").exists()
            else Path("results/v15_verifier_false_positive_audit.json"),
            "seminar6_summary": Path("retrieval/results/seminar6/summary.json"),
            "budget_curve": Path("retrieval/results/seminar6/budget-curve.json"),
            "router_cv": Path("retrieval/results/router-cv.json"),
            "cohort_eda": Path("data_eda/results/summary.json"),
        }
        for key, path in mapping.items():
            if path.exists():
                out[key] = json.loads(path.read_text(encoding="utf-8"))
        out["ontology_summary"] = self.build_ontology()
        return out

    def get_saved_runs(self, arm=None, subtype=None, q=None, limit=60):
        bench_path = Path("outputs/seminar6-eval/benchmark-evaluation.json")
        bench_tasks = {}
        if bench_path.exists():
            bench_tasks = {
                t["task_id"]: t
                for t in json.loads(bench_path.read_text(encoding="utf-8")).get("tasks", [])
            }

        ckpt_map = {
            "arm2_agent_4k_v9_temporal": Path("outputs/seminar6-eval/checkpoints/arm2_agent_4k_v9_temporal.jsonl"),
            "arm2_agent_4k_v8": Path("outputs/seminar6-eval/checkpoints/arm2_agent_4k_v8.jsonl"),
            "arm2_agent_4k": Path("outputs/seminar6-eval/checkpoints/arm2_agent_4k.jsonl"),
            "arm1_flat_qwen_4k": Path("outputs/seminar6-eval/checkpoints/arm1_flat_qwen_4k.jsonl"),
            "arm3_long_context_128k": Path("outputs/seminar6-eval/checkpoints/arm3_long_context_128k.jsonl"),
        }
        chosen_arm = arm if arm in ckpt_map else "arm2_agent_4k_v8"
        items = []
        ckpt_file = ckpt_map.get(chosen_arm)
        if ckpt_file and ckpt_file.exists():
            for line in ckpt_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                task = bench_tasks.get(rec.get("task_id"), {})
                st = rec.get("subtype") or task.get("subtype") or ""
                if subtype and subtype != "all" and st != subtype:
                    continue
                question = task.get("question", rec.get("task_id", ""))
                pid = rec.get("patient_id") or task.get("patient_id")
                pname = pid
                try:
                    pname = self.resolve_patient_entry(pid)["name"]
                except Exception:
                    pass
                if q:
                    ql = q.strip().lower()
                    if ql not in question.lower() and ql not in str(pname).lower() and ql not in str(st).lower():
                        continue
                items.append(
                    {
                        "arm": chosen_arm,
                        "task_id": rec.get("task_id"),
                        "patient_id": pid,
                        "patient_name": pname,
                        "family": task.get("family", rec.get("router", {}).get("family")),
                        "subtype": st,
                        "question": question,
                        "status": rec.get("status"),
                        "direct_recall": rec.get("direct_recall"),
                        "scope_recall": rec.get("scope_recall"),
                        "router": rec.get("router"),
                        "tool_trace": rec.get("tool_trace", []),
                        "certificate_text": rec.get("certificate_text", ""),
                        "verification": rec.get("verification"),
                        "answer": rec.get("answer"),
                        "token_tiers": rec.get("token_tiers"),
                        "provider_cost_upper_estimate_usd": rec.get("provider_cost_upper_estimate_usd"),
                    }
                )
        return {
            "arm": chosen_arm,
            "available_arms": [k for k, p in ckpt_map.items() if p.exists()],
            "total": len(items),
            "items": items[: max(1, min(160, int(limit)))],
        }

    def get_system_status(self):
        cfg = resolve_provider_config()
        backend = cfg.get("backend")
        if os.environ.get("ICR_LLM_API_KEY"):
            key_env = "ICR_LLM_API_KEY"
        elif backend == "portkey":
            key_env = "PORTKEY_API_KEY"
        elif backend == "openai":
            key_env = "OPENAI_API_KEY"
        else:
            key_env = None
        has_key = bool(cfg.get("api_key"))
        sessions = self.list_sessions(limit=200)
        with self._lock:
            qvec_count = len(self._query_vec_cache)
            pat_count = len(self._patient_cache)
            pat_max = self._max_cached_patients
            qvec_max = self._max_query_vec_cache
        thread_count = self._checkpointer.active_thread_count() if self._checkpointer is not None else 0
        return {
            "runtime_schema": self.runtime_manifest.get("schema", "unknown"),
            "pinned_files_count": len(self.runtime_manifest.get("files", {})),
            "patients_total": len(self._catalog),
            "uploaded_patients": sum(1 for p in self._catalog if p.get("split") == "uploaded"),
            "router_loaded": self.router is not None,
            "provider": {
                "backend": backend,
                "model": cfg.get("model"),
                "role_models": cfg.get("role_models", {}),
                "api_key_env": key_env,
                "api_key_configured": has_key,
            },
            "caches": {
                "query_vec_entries": qvec_count,
                "query_vec_max": qvec_max,
                "patient_entries": pat_count,
                "patient_max": pat_max,
                "chat_threads_active": thread_count,
            },
            "webapp_sessions_count": len(sessions),
            "webapp_total_spend_usd": round(sum(float(s.get("cost_usd") or 0.0) for s in sessions), 6),
            "recent_sessions": sessions[:25],
        }
