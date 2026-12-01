import json
import re

from retrieval.graph_dsl import (
    VALID_GRAPH_OPS,
    GraphOp,
    compile_deterministic_plan,
    extract_query_terms,
)


MAX_TOOL_ROUNDS = 2
MAX_CALLS_PER_ROUND = 4
ALLOWED_GRAPH_OPS = VALID_GRAPH_OPS
ALLOWED_PLANNER_TOOLS = (
    "discover_patient_codes",
    "filter_resources",
    "join_references",
    "temporal_extremes",
    "query_unindexed_resources",
    "hybrid_search",
)

_LOINC_IN_Q_RE = re.compile(r"\b\d{3,6}-\d\b")
_STOP_QUERY_WORDS = frozenset({
    "the", "and", "for", "with", "are", "any", "what", "when", "does", "have", "this",
    "patient", "from", "into", "about", "there", "their", "earliest", "latest", "values",
    "value", "difference", "between", "same", "timestamp", "discrepancies", "check", "list",
    "most", "recent", "clinical", "summary", "active", "recorded", "prescribed", "think", "might",
})

PLANNER_SYSTEM_PROMPT = """You are a clinical FHIR Graph Query & TOOL Planner. You DO NOT answer the clinical question directly and you DO NOT see patient records directly—you emit a typed JSON list of composable graph/search operators (`graph_ops`) that execute deterministically on the patient's `PatientTemporalGraph` with formal `#cert_N` completeness certificates.
Given:
- the user's question,
- a fast System One ML router hint (top query family, multi-intent predicted_families list, is_multi_intent flag, confidence, and suggested FHIR resource types),
- the patient's raw bundle counts by FHIR resourceType (split into indexed clinical types vs unindexed billing/admin types),

Return ONLY a valid JSON object with exactly 4 keys:
{
  "expanded_terms": ["list of standard clinical/international equivalents for entities in the question, e.g. paracetamol -> [\"paracetamol\", \"acetaminophen\", \"APAP\"], blood sugar -> [\"glucose\", \"HbA1c\"]; empty list if no clinical entity"],
  "graph_ops": [
    {"op": "<OP_NAME>", "params": {...}, "weight": 0.05..1.0, "rationale": "short reason"}
  ],
  "needs_hybrid_fallback": false,
  "rationale": "one short sentence"
}

Available composable GraphOps (emit 1 to 6 ops total; weights allocate proportional token sub-quotas):
1. "ACTIVE_SNAPSHOT": {"max_per_category": 6, "recent_encounters": 4, "max_latest_observations": 6, "include_resolved_history": true} — stratified overview across demographics, allergies, clinical conditions, medications, encounters, notes, and latest lab/vital endpoints.
2. "TEMPORAL_SERIES": {"codes": ["optional LOINC/code strings"], "query_terms": ["optional lab/vital terms"], "max_series": 4, "include_all_readings": true} — chronological numeric Observation + component[] trajectories, exact Decimal deltas, and same-timestamp collision preservation.
3. "NEIGHBORHOOD": {"seed_query": "...", "seed_types": ["Condition", "Encounter", "Procedure"], "max_hops": 2, "allowed_types": null, "exclude_types": ["Observation", "Practitioner", "Organization", "Location"], "preferred_types": [...], "max_nodes": 64} — multi-hop Encounter-star subgraph traversal around a clinical episode.
4. "CONCEPT_FILTER": {"resource_types": [...], "codes": [...], "status": "active"|"completed"|null, "terms": [...], "time_window": {"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}, "limit": 24} — exhaustive deterministic scan with verifiable `#cert_N VERIFIED_ABSENCE` receipts when 0 match.
5. "HYBRID_SEARCH": {"query": "...", "resource_types": [...] or null, "top_k": 16, "expand_hops": 0|1} — first-class dense (Qwen3-Embedding) + BM25 search over verbalized nodes & decoded notes/reports with optional 1-hop context attachment.
6. "UNINDEXED_SCAN": {"resource_types": ["Claim", "ExplanationOfBenefit", "Provenance", ...], "terms": null, "limit": 24} — raw FHIR bundle scan outside default clinical indexing, preserving both newest and oldest boundary records and exact raw counts.

Rules:
- Never fabricate LOINC/RxNorm/SNOMED/ICD codes absent from the question; use `expanded_terms` + `query_terms`/`terms` + `HYBRID_SEARCH` instead.
- Cover ALL active intents when `is_multi_intent` is true, balancing `weight` across operators so no intent is starved.
- For broad chart summaries, pair `ACTIVE_SNAPSHOT` (high weight ~0.90) with supplemental `HYBRID_SEARCH` (~0.10).
- For clinical episodes around a diagnosis/encounter, pair `NEIGHBORHOOD` (~0.90) with supplemental `HYBRID_SEARCH` (~0.10).
- For medication/allergy checks, include `CONCEPT_FILTER` on `AllergyIntolerance` (`terms: null`), `CONCEPT_FILTER` on medication types with `expanded_terms`, and `HYBRID_SEARCH` for brand/generic synonym recall.
- For unindexed billing/claims/provenance queries, use `UNINDEXED_SCAN`.
- No markdown fences, no extra prose."""


def _active_families(router_prediction):
    pred_fams = list((router_prediction or {}).get("predicted_families") or [])
    if pred_fams:
        return pred_fams
    fam = (router_prediction or {}).get("query_family")
    return [fam] if fam else []


def build_planner_request(question, router_prediction, projection_coverage, config):
    raw_counts = projection_coverage.get("raw_bundle_type_counts", {})
    indexed_counts = projection_coverage.get("included_counts", {})
    unindexed_counts = projection_coverage.get("excluded_counts", {})
    active_fams = _active_families(router_prediction)
    payload = {
        "question": question,
        "ml_router_hint": {
            "query_family": router_prediction.get("query_family"),
            "predicted_families": active_fams,
            "is_multi_intent": bool(router_prediction.get("is_multi_intent", len(active_fams) > 1)),
            "family_confidence": round(float(router_prediction.get("family_confidence", 0.0)), 4),
            "predicted_resource_types": router_prediction.get("predicted_resource_types", []),
            "fallback_to_hybrid": bool(router_prediction.get("fallback_to_hybrid", True)),
        },
        "raw_bundle_type_counts": raw_counts,
        "indexed_type_counts": indexed_counts,
        "unindexed_type_counts": unindexed_counts,
        "available_graph_ops": list(ALLOWED_GRAPH_OPS),
        "available_tools": list(ALLOWED_PLANNER_TOOLS),
    }
    request = {
        "model": config["model"],
        "max_tokens": min(int(config.get("planner_max_tokens", 1024)), int(config.get("max_tokens", 3072))),
        "messages": [
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
    }
    if "reasoning_effort" in config and config["reasoning_effort"] is not None:
        request["reasoning_effort"] = config["reasoning_effort"]
    return request


def build_graph_plan(question, router_prediction, graph, projection_coverage=None):
    """Compile a $0 deterministic GraphOp plan directly against PatientTemporalGraph."""
    ops = compile_deterministic_plan(question, router_prediction, graph)
    active_fams = _active_families(router_prediction)
    return {
        "expanded_terms": extract_query_terms(question),
        "graph_ops": [op.to_dict() for op in ops],
        "tool_calls": [],
        "needs_hybrid_fallback": any(op.op == "HYBRID_SEARCH" for op in ops),
        "rationale": f"Deterministic GraphOp plan ({', '.join(active_fams) or 'hybrid'}).",
        "plan_mode": "graph_dsl",
    }


def build_deterministic_plan(question, router_prediction, projection_coverage, graph=None):
    """Build a zero-cost deterministic plan; uses GraphOp algebra when graph is supplied, legacy tool_calls otherwise."""
    if graph is not None:
        return build_graph_plan(question, router_prediction, graph, projection_coverage=projection_coverage)

    words = [w.strip("?,.;:()[]'\"") for w in (question or "").split()]
    terms = [w for w in words if len(w) >= 3 and w.lower() not in _STOP_QUERY_WORDS]
    loinc_codes = _LOINC_IN_Q_RE.findall(question or "")
    expanded_terms = list(dict.fromkeys(terms + loinc_codes))[:12]
    ql = (question or "").lower()
    active_fams = set(_active_families(router_prediction))
    calls = []

    if (
        "unindexed_option_a" in active_fams
        or any(k in ql for k in ("claim", "billing", "explanationofbenefit", "eob", "payer", "cost", "provenance"))
    ):
        excl = projection_coverage.get("excluded_counts", {})
        unindexed_types = [rt for rt in ("Claim", "ExplanationOfBenefit", "Provenance") if excl.get(rt, 0) > 0]
        calls.append({
            "tool": "query_unindexed_resources",
            "args": {"resource_types": unindexed_types or ["Claim", "ExplanationOfBenefit", "Provenance"], "max_entries": 16},
        })

    if expanded_terms:
        calls.append({"tool": "discover_patient_codes", "args": {"expanded_terms": expanded_terms}})

    if (
        "temporal_lab_trend" in active_fams
        or loinc_codes
        or any(k in ql for k in ("earliest", "latest", "trend", "creatinine", "a1c", "hemoglobin", "egfr", "gfr"))
    ):
        args = {"code": loinc_codes[0]} if len(loinc_codes) == 1 else {}
        calls.append({"tool": "temporal_extremes", "args": args})

    if "medication_allergy_check" in active_fams and len(calls) < MAX_CALLS_PER_ROUND:
        calls.append({
            "tool": "filter_resources",
            "args": {
                "resource_types": ["MedicationRequest", "Medication", "MedicationAdministration", "AllergyIntolerance"],
                "text_terms": None if expanded_terms else (terms[:5] or None),
            },
        })

    if "condition_episode_join" in active_fams and len(calls) < MAX_CALLS_PER_ROUND:
        calls.append({
            "tool": "filter_resources",
            "args": {"resource_types": ["Condition", "Encounter", "Procedure"]},
        })

    if (
        not calls
        or router_prediction.get("fallback_to_hybrid")
        or "open_clinical_summary" in active_fams
    ) and len(calls) < MAX_CALLS_PER_ROUND:
        calls.append({
            "tool": "hybrid_search",
            "args": {
                "resource_types": (
                    None
                    if router_prediction.get("fallback_to_hybrid")
                    else router_prediction.get("effective_resource_types")
                ),
                "top_k": 24,
            },
        })

    return {
        "expanded_terms": expanded_terms,
        "tool_calls": calls[:MAX_CALLS_PER_ROUND],
        "graph_ops": [],
        "needs_hybrid_fallback": bool(router_prediction.get("fallback_to_hybrid") or "open_clinical_summary" in active_fams),
        "rationale": f"Deterministic multi-intent plan ({', '.join(sorted(active_fams)) or 'hybrid'}).",
        "plan_mode": "legacy_tools",
    }


def _strip_json_fences(raw_text):
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def parse_planner_output(raw_text, max_calls=MAX_CALLS_PER_ROUND):
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Empty planner response")
    cleaned = _strip_json_fences(raw_text)
    obj = json.loads(cleaned)
    if not isinstance(obj, dict):
        raise ValueError("Planner output must be a JSON object")

    has_graph_ops = "graph_ops" in obj
    has_tool_calls = "tool_calls" in obj
    if not has_graph_ops and not has_tool_calls:
        raise ValueError("Planner output missing required key: 'graph_ops' (or legacy 'tool_calls')")

    base_required = {"expanded_terms", "needs_hybrid_fallback", "rationale"}
    if not base_required <= set(obj.keys()):
        raise ValueError(f"Planner output missing keys: {sorted(base_required - set(obj.keys()))}")

    expanded_terms = obj["expanded_terms"]
    if not isinstance(expanded_terms, list) or any(not isinstance(t, str) for t in expanded_terms):
        raise ValueError("expanded_terms must be a list of strings")
    expanded_terms = [t.strip() for t in expanded_terms if t.strip()][:16]

    if not isinstance(obj["needs_hybrid_fallback"], bool):
        raise ValueError("needs_hybrid_fallback must be boolean")
    rationale = obj["rationale"]
    if not isinstance(rationale, str):
        raise ValueError("rationale must be a string")

    if has_graph_ops:
        raw_ops = obj["graph_ops"]
        max_ops = max(int(max_calls), 6)
        if not isinstance(raw_ops, list) or not raw_ops:
            raise ValueError("graph_ops must be a nonempty list")
        if len(raw_ops) > max_ops:
            raise ValueError(f"graph_ops exceeds max_ops ({len(raw_ops)} > {max_ops})")
        validated_ops = [GraphOp.from_dict(item).to_dict() for item in raw_ops]
        return {
            "expanded_terms": expanded_terms,
            "graph_ops": validated_ops,
            "tool_calls": [],
            "needs_hybrid_fallback": obj["needs_hybrid_fallback"],
            "rationale": rationale.strip(),
            "plan_mode": "graph_dsl",
        }

    tool_calls = obj["tool_calls"]
    if not isinstance(tool_calls, list) or not tool_calls:
        raise ValueError("tool_calls must be a nonempty list")
    if len(tool_calls) > max_calls:
        raise ValueError(f"tool_calls exceeds max_calls ({len(tool_calls)} > {max_calls})")

    validated_calls = []
    allowed = set(ALLOWED_PLANNER_TOOLS)
    for call in tool_calls:
        if not isinstance(call, dict) or "tool" not in call:
            raise ValueError("Each tool_call must be an object with 'tool'")
        tool_name = call["tool"]
        if not isinstance(tool_name, str) or tool_name not in allowed:
            raise ValueError(f"Unknown or disallowed planner tool: {tool_name}")
        args = call.get("args") or {}
        if not isinstance(args, dict):
            raise ValueError(f"Tool args for {tool_name} must be a dict")
        validated_calls.append({"tool": tool_name, "args": args})

    return {
        "expanded_terms": expanded_terms,
        "tool_calls": validated_calls,
        "graph_ops": [],
        "needs_hybrid_fallback": obj["needs_hybrid_fallback"],
        "rationale": rationale.strip(),
        "plan_mode": "legacy_tools",
    }


def compile_legacy_calls_to_graph_ops(
    calls,
    expanded_terms,
    question,
    discovered_codes=None,
    seed_entries=None,
):
    """Translate legacy tool_calls (e.g. from older mocks or Round-2 followups) into composable GraphOps."""
    ops = []
    exp_terms = list(expanded_terms or [])
    disc_codes = sorted(discovered_codes or [])
    seen_temporal = False

    for call in calls or []:
        tname = call.get("tool")
        args = dict(call.get("args") or {})
        if tname == "discover_patient_codes":
            terms = list(args.get("expanded_terms") or exp_terms)
            codes = [t for t in terms if _LOINC_IN_Q_RE.fullmatch(str(t).strip())]
            non_code_terms = [t for t in terms if not _LOINC_IN_Q_RE.fullmatch(str(t).strip())]
            ops.append(
                GraphOp(
                    op="CONCEPT_FILTER",
                    params={
                        "resource_types": args.get("resource_types"),
                        "codes": codes or None,
                        "terms": non_code_terms or None,
                        "limit": 40,
                        "_legacy_tool": "discover_patient_codes",
                    },
                    weight=0.5,
                    rationale="Translated legacy discover_patient_codes into CONCEPT_FILTER.",
                )
            )
        elif tname == "filter_resources":
            codes = list(args.get("codes") or [])
            text_terms = list(args.get("text_terms") or [])
            if text_terms and exp_terms:
                text_terms = list(dict.fromkeys(text_terms + exp_terms))
            elif not codes and not text_terms and not args.get("status") and disc_codes:
                codes = list(disc_codes)
            ops.append(
                GraphOp(
                    op="CONCEPT_FILTER",
                    params={
                        "resource_types": args.get("resource_types"),
                        "codes": codes or None,
                        "status": args.get("status"),
                        "terms": text_terms or None,
                        "time_window": args.get("date_range"),
                        "limit": int(args.get("limit", 40)),
                        "_legacy_tool": "filter_resources",
                    },
                    weight=0.75,
                    rationale="Translated legacy filter_resources into CONCEPT_FILTER.",
                )
            )
        elif tname == "temporal_extremes":
            if seen_temporal:
                continue
            seen_temporal = True
            code_arg = args.get("code")
            if isinstance(code_arg, str) and code_arg.strip():
                codes = [code_arg.strip()]
            elif isinstance(code_arg, list):
                codes = [str(c).strip() for c in code_arg if str(c).strip()]
            else:
                codes = list(disc_codes) if disc_codes else None
            q_terms = None if codes else (exp_terms or None)
            ops.append(
                GraphOp(
                    op="TEMPORAL_SERIES",
                    params={
                        "codes": codes or None,
                        "query_terms": q_terms,
                        "max_series": 6,
                        "include_all_readings": True,
                        "_legacy_tool": "temporal_extremes",
                    },
                    weight=0.85,
                    rationale="Translated legacy temporal_extremes into TEMPORAL_SERIES.",
                )
            )
        elif tname == "join_references":
            seeds = args.get("seed_entries") or list(seed_entries or [])[:20]
            ops.append(
                GraphOp(
                    op="NEIGHBORHOOD",
                    params={
                        "seed_pointers": [f"e{i}" for i in seeds] if seeds else None,
                        "seed_query": question,
                        "max_hops": max(1, int(args.get("max_hops", 1))),
                        "allowed_types": args.get("target_types"),
                        "max_nodes": 48,
                        "_legacy_tool": "join_references",
                    },
                    weight=0.75,
                    rationale="Translated legacy join_references into NEIGHBORHOOD.",
                )
            )
        elif tname == "query_unindexed_resources":
            ops.append(
                GraphOp(
                    op="UNINDEXED_SCAN",
                    params={
                        "resource_types": args.get("resource_types") or ["Claim", "ExplanationOfBenefit", "Provenance"],
                        "terms": args.get("text_terms"),
                        "limit": int(args.get("max_entries", 20)),
                        "_legacy_tool": "query_unindexed_resources",
                    },
                    weight=0.90,
                    rationale="Translated legacy query_unindexed_resources into UNINDEXED_SCAN.",
                )
            )
        elif tname == "hybrid_search":
            ops.append(
                GraphOp(
                    op="HYBRID_SEARCH",
                    params={
                        "query": args.get("query") or question,
                        "resource_types": args.get("resource_types"),
                        "top_k": int(args.get("top_k", 24)),
                        "expand_hops": 0,
                        "_legacy_tool": "hybrid_search",
                    },
                    weight=0.35,
                    rationale="Translated legacy hybrid_search into HYBRID_SEARCH.",
                )
            )
    return ops


def plan_round2_actions(round1_trace, router_prediction, plan, projection):
    """Deterministic Round-2 follow-up planner (keeps total rounds bounded <= 2)."""
    tools_ran = {step["tool"] for step in round1_trace}
    by_index = {u["entry_index"]: u for u in projection["units"]}

    discovered_obs_codes = []
    matched_entries = []
    unindexed_ran = False
    explicit_negative_filter = False

    for step in round1_trace:
        t = step["tool"]
        if t == "discover_patient_codes":
            matched_entries.extend(step.get("matched_entries", []))
            for m in step.get("matches", []):
                if m.get("resource_type") == "Observation" and m.get("code"):
                    discovered_obs_codes.append(m["code"])
        elif t == "filter_resources":
            matched_entries.extend(step.get("entries", []))
            f = step.get("filters_applied", {})
            if step.get("matched_total", 0) == 0 and (f.get("status") or f.get("codes") or f.get("text_terms")):
                explicit_negative_filter = True
        elif t == "join_references":
            matched_entries.extend(step.get("all_entries", []))
        elif t == "temporal_extremes":
            matched_entries.extend(step.get("all_entries", []))
        elif t == "query_unindexed_resources":
            unindexed_ran = True
            matched_entries.extend(step.get("entries", []))

    followups = []
    active_families = set(_active_families(router_prediction))

    # 1. If codes were discovered on Observations or temporal_lab_trend missed temporal_extremes, compute exact endpoints/collisions.
    if ("temporal_lab_trend" in active_families or discovered_obs_codes) and "temporal_extremes" not in tools_ran:
        obs_entries = [i for i in matched_entries if i in by_index and by_index[i]["fields"].get("resourceType") == "Observation"]
        args = {}
        if obs_entries:
            args["entries"] = obs_entries
        elif discovered_obs_codes:
            args["code"] = sorted(set(discovered_obs_codes))
        followups.append({"tool": "temporal_extremes", "args": args})

    # 2. If unindexed_option_a is an active intent and query_unindexed_resources did not run, query raw billing types.
    if "unindexed_option_a" in active_families and not unindexed_ran:
        excl = projection.get("coverage", {}).get("excluded_counts", {})
        unindexed_types = [rt for rt in ("Claim", "ExplanationOfBenefit", "Provenance") if excl.get(rt, 0) > 0]
        followups.append({
            "tool": "query_unindexed_resources",
            "args": {"resource_types": unindexed_types or ["Claim", "ExplanationOfBenefit", "Provenance"], "max_entries": 16},
        })

    # 3. If medication/allergy intent is active without any medication/allergy filter, add deterministic filter pass.
    if "medication_allergy_check" in active_families and "filter_resources" not in tools_ran:
        followups.append({
            "tool": "filter_resources",
            "args": {
                "resource_types": ["MedicationRequest", "Medication", "MedicationAdministration", "AllergyIntolerance"],
            },
        })

    # 4. If matched MedicationRequests use medicationReference or episode join lacked join_references, follow 1 hop.
    if "join_references" not in tools_ran and matched_entries:
        needs_med_join = any(
            i in by_index
            and by_index[i]["fields"].get("resourceType") == "MedicationRequest"
            and "medicationReference" in by_index[i]["fields"]
            for i in matched_entries
        )
        if needs_med_join or "condition_episode_join" in active_families:
            followups.append({
                "tool": "join_references",
                "args": {"seed_entries": matched_entries[:20], "max_hops": 1},
            })

    # 5. Hybrid fallback when uncertain, requested, broad summary, or non-negative Round 1 yielded zero hits.
    need_hybrid = (
        "hybrid_search" not in tools_ran
        and (
            plan.get("needs_hybrid_fallback")
            or router_prediction.get("fallback_to_hybrid")
            or "open_clinical_summary" in active_families
            or (not matched_entries and not unindexed_ran and not explicit_negative_filter)
        )
    )
    if need_hybrid:
        followups.append({
            "tool": "hybrid_search",
            "args": {
                "resource_types": (
                    None
                    if router_prediction.get("fallback_to_hybrid")
                    else router_prediction.get("effective_resource_types")
                )
            },
        })

    return followups[:MAX_CALLS_PER_ROUND]
