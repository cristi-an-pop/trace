import json
import re
import time
from pathlib import Path

from data_eda.evidence import Snapshot
from data_eda.normalize import infer_patient_ref, project, render_units
from retrieval.embeddings import EmbeddingModel, embed
from retrieval.fhir_graph import PatientTemporalGraph
from retrieval.fhir_tools import (
    discover_patient_codes,
    safety_context,
)
from retrieval.graph_dsl import (
    GraphOp,
    execute_graph_plan,
)
from retrieval.stratified_packer import pack_stratified_subgraph

from .generation import check_answer, read_json, request_for
from .generation_gateway import call_llm, resolve_provider_config, validate_llm_response
from .planner import (
    MAX_TOOL_ROUNDS,
    build_graph_plan,
    build_planner_request,
    compile_legacy_calls_to_graph_ops,
    parse_planner_output,
    plan_round2_actions,
)
from .verifier import MAX_REPAIR_ATTEMPTS, build_repair_request, verify_answer


AGENT_BUDGETS = (1024, 2048, 4096, 8192, 16384)
_ALLERGY_MED_RE = re.compile(
    r"\b(allerg\w*|intoleran\w*|anaphylax\w*|reaction\w*|hypersensitiv\w*|medicat\w*|drug\w*|prescri\w*|rx)\b",
    re.IGNORECASE,
)

_OP_TO_TRACE_TOOL = {
    "ACTIVE_SNAPSHOT": "active_snapshot",
    "TEMPORAL_SERIES": "temporal_extremes",
    "NEIGHBORHOOD": "join_references",
    "CONCEPT_FILTER": "filter_resources",
    "HYBRID_SEARCH": "hybrid_search",
    "UNINDEXED_SCAN": "query_unindexed_resources",
}


def _validate_agent_budget(budget):
    if type(budget) is not int or budget not in AGENT_BUDGETS:
        raise ValueError("Choose 1024, 2048, 4096, 8192 or 16384 reference tokens")
    return budget


def _query_targets_allergies(question, router_pred, plan, tool_trace):
    active_fams = set((router_pred or {}).get("predicted_families") or [])
    if (router_pred or {}).get("query_family"):
        active_fams.add(router_pred["query_family"])
    if "medication_allergy_check" in active_fams:
        return True
    if "AllergyIntolerance" in ((router_pred or {}).get("predicted_resource_types") or []):
        return True
    for step in tool_trace or []:
        rtypes = (
            (step.get("filters_applied") or {}).get("resource_types")
            or (step.get("params") or {}).get("resource_types")
            or step.get("resource_types")
            or []
        )
        if "AllergyIntolerance" in rtypes:
            return True
    blob = question + " " + " ".join((plan or {}).get("expanded_terms") or [])
    return bool(_ALLERGY_MED_RE.search(blob))


def _is_protected_header_line(line):
    stripped = line.strip()
    return (
        stripped.startswith("[SAFETY CONTEXT]")
        or stripped.startswith("Patient:")
        or stripped.startswith("Allergies")
        or stripped.startswith("[COMPLETENESS CERTIFICATE]")
        or stripped.startswith("Pack coverage:")
        or "SAME-TIME COLLISION" in stripped
        or "VERIFIED_ABSENCE" in stripped
    )


def _accumulate_usage(total_usage, accounting):
    usage = accounting.get("usage") or {}
    total_usage["prompt_tokens"] += int(usage.get("prompt_tokens", 0))
    total_usage["completion_tokens"] += int(usage.get("completion_tokens", 0))
    total_usage["total_tokens"] += int(usage.get("total_tokens", 0))


def _op_result_to_trace_step(res, round_num=1):
    tool_name = res.params.get("_legacy_tool") or _OP_TO_TRACE_TOOL.get(res.op, res.op.lower())
    step = {
        "round": round_num,
        "tool": tool_name,
        "op": res.op,
        "cert_id": res.cert_id,
        "params": {k: v for k, v in res.params.items() if not str(k).startswith("_")},
        "matched_entries": list(res.matched_entries),
        "entries": list(res.matched_entries),
        "all_entries": list(res.matched_entries),
        "scanned_count": res.scanned_count,
        "used_dense": res.used_dense,
    }
    if res.op == "TEMPORAL_SERIES":
        step["series"] = list(res.series_summaries or [])
        step["total_collisions"] = sum(len(s.get("collisions") or []) for s in step["series"])
        step["endpoint_and_collision_entries"] = list(res.priority_entries)
    if res.raw_counts_by_type is not None:
        step["raw_counts_by_type"] = dict(res.raw_counts_by_type)
    if res.op == "CONCEPT_FILTER":
        step["resource_types"] = res.params.get("resource_types")
        step["matched_total"] = len(res.matched_entries)
        step["filters_applied"] = {
            "resource_types": res.params.get("resource_types"),
            "codes": res.params.get("codes"),
            "status": res.params.get("status"),
            "text_terms": res.params.get("terms"),
        }
    return step


class ContextRouterAgent:
    """Bounded neuro-symbolic FHIR Graph Context Router (Graph DSL + Stratified Packer + Tier 1/2/3 Verification)."""

    def __init__(
        self,
        router=None,
        encoder_model=None,
        qwen_tokenizer=None,
        budget_tokenizer=None,
        models_config=None,
        retrieval_config=None,
        generation_config=None,
        provider_config=None,
        llm_caller=None,
        nli_verifier=None,
    ):
        self.router = router
        self.encoder_model = encoder_model
        self.qwen_tokenizer = qwen_tokenizer
        self.budget_tokenizer = budget_tokenizer
        self.models_config = models_config or read_json("retrieval/config/models.json")
        self.retrieval_config = retrieval_config or read_json("retrieval/config/retrieval.json")
        self.generation_config = generation_config or read_json("answer_demo/config/generation.json")
        self.provider_config = resolve_provider_config(provider_config)
        self.llm_caller = llm_caller or call_llm
        self.nli_verifier = nli_verifier

    def _count_tokens(self, text):
        if not text:
            return 0
        return len(self.budget_tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False))

    def _encode_query(self, question, source_sha256, cache_dir=None):
        if self.encoder_model is None or self.qwen_tokenizer is None:
            return None, {"cache_hit": False, "skipped": True}
        spec = self.models_config["dense_retriever"]
        formatted = spec["query_format"].format(instruction=spec["query_instruction"], question=question)
        vectors, receipt = embed(
            [formatted],
            spec,
            self.qwen_tokenizer,
            "qwen",
            self.retrieval_config,
            source_sha256,
            cache_dir,
            model=self.encoder_model,
        )
        return vectors[0], receipt

    def _enrich_graph_ops_with_expanded_terms(self, graph_ops, expanded_terms):
        if not expanded_terms:
            return graph_ops
        enriched = []
        for op in graph_ops:
            params = dict(op.params)
            if op.op == "CONCEPT_FILTER":
                rtypes = set(params.get("resource_types") or [])
                if params.get("terms") and rtypes != {"AllergyIntolerance"}:
                    params["terms"] = list(dict.fromkeys(list(params["terms"]) + list(expanded_terms)))
            elif op.op == "TEMPORAL_SERIES" and not params.get("codes") and params.get("query_terms"):
                params["query_terms"] = list(dict.fromkeys(list(params["query_terms"]) + list(expanded_terms)))
            enriched.append(GraphOp(op=op.op, params=params, weight=op.weight, rationale=op.rationale))
        return enriched

    def run(
        self,
        patient_state,
        question,
        budget=4096,
        call_id="agent-01",
        query_cache_dir=None,
        enable_rxnav=False,
        deterministic_only=False,
        deadline_monotonic=None,
        planner_shortcut_confidence=None,
        enable_tier3_nli=False,
    ):
        _validate_agent_budget(budget)
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be nonempty")

        total_start = time.perf_counter()
        timings = {}
        case = patient_state["case"]
        cached_snap = patient_state.get("snapshot")
        if (
            cached_snap is not None
            and getattr(cached_snap, "sha256", None) == case["source_sha256"]
            and hasattr(cached_snap, "entries")
        ):
            snapshot = cached_snap
        else:
            snapshot = Snapshot(case["source_path"], case["source_sha256"])

        projection = patient_state.get("projection_v2")
        if projection is None:
            projection = project(snapshot, schema="v2")
            patient_state["projection_v2"] = projection

        t_g0 = time.perf_counter()
        graph = patient_state.get("graph")
        if graph is None or getattr(graph.snapshot, "sha256", None) != snapshot.sha256:
            graph = PatientTemporalGraph(snapshot, projection)
            patient_state["graph"] = graph
        timings["graph_build_seconds"] = time.perf_counter() - t_g0

        planner_provider = resolve_provider_config(self.provider_config, role="planner")
        summarizer_provider = resolve_provider_config(self.provider_config, role="summarizer")
        repair_provider = resolve_provider_config(self.provider_config, role="repair")
        if deadline_monotonic is not None:
            planner_provider = {**planner_provider, "_deadline_monotonic": deadline_monotonic}
            summarizer_provider = {**summarizer_provider, "_deadline_monotonic": deadline_monotonic}
            repair_provider = {**repair_provider, "_deadline_monotonic": deadline_monotonic}

        base_config = {
            **self.generation_config,
            "max_request_bytes": max(int(self.generation_config.get("max_request_bytes", 65536)), budget * 8),
        }

        def _cfg_for(pcfg):
            out = {**base_config, "model": pcfg["model"], "backend": pcfg["backend"]}
            if pcfg.get("pricing") is not None:
                out["pricing"] = pcfg["pricing"]
            return out

        planner_config = _cfg_for(planner_provider)
        summarizer_config = _cfg_for(summarizer_provider)
        repair_config = _cfg_for(repair_provider)

        # Stage 1: Query embedding + System One ML Router
        t0 = time.perf_counter()
        query_vector = patient_state.get("_precomputed_query_vector")
        embed_receipt = {"cache_hit": True, "precomputed": True} if query_vector is not None else {}
        if query_vector is None:
            if self.encoder_model is None and self.qwen_tokenizer is not None and patient_state.get("vectors") is not None:
                self.encoder_model = EmbeddingModel(
                    self.models_config["dense_retriever"],
                    self.qwen_tokenizer,
                    "qwen",
                    self.retrieval_config,
                )
            query_vector, embed_receipt = self._encode_query(question, snapshot.sha256, cache_dir=query_cache_dir)
        timings["embed_seconds"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        if patient_state.get("_precomputed_router_prediction") is not None:
            router_pred = dict(patient_state["_precomputed_router_prediction"])
        elif self.router is not None:
            router_pred = self.router.predict(question, query_vector)
        else:
            router_pred = {
                "query_family": "open_clinical_summary",
                "predicted_families": ["open_clinical_summary"],
                "is_multi_intent": False,
                "family_confidence": 0.0,
                "predicted_resource_types": [],
                "effective_resource_types": sorted(projection["coverage"]["supported_types"]),
                "fallback_to_hybrid": True,
                "fallback_reason": "router_unavailable",
                "inference_ms": 0.0,
            }
        timings["router_seconds"] = time.perf_counter() - t0

        # Stage 2: Always-on Safety Context
        t0 = time.perf_counter()
        safety_info = safety_context(projection, snapshot)
        timings["safety_seconds"] = time.perf_counter() - t0

        # Stage 3: Bounded Graph Query Planner (LLM GraphOp plan or $0 deterministic shortcut)
        total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        total_cost = 0.0
        t0 = time.perf_counter()
        plan_valid = True
        planner_error = None
        planner_shortcut_used = False

        can_shortcut = (
            not deterministic_only
            and planner_shortcut_confidence is not None
            and not router_pred.get("fallback_to_hybrid")
            and not router_pred.get("is_multi_intent")
            and float(router_pred.get("family_confidence", 0.0)) >= float(planner_shortcut_confidence)
        )

        if deterministic_only or can_shortcut:
            plan = build_graph_plan(question, router_pred, graph, projection["coverage"])
            planner_shortcut_used = can_shortcut
        else:
            planner_req = build_planner_request(question, router_pred, projection["coverage"], planner_config)
            try:
                planner_raw = self.llm_caller(planner_req, f"icr-{call_id}-plan", provider_config=planner_provider)
                planner_content, planner_acc = validate_llm_response(
                    planner_raw,
                    planner_req,
                    planner_config,
                    provider_config=planner_provider,
                )
                _accumulate_usage(total_usage, planner_acc)
                total_cost += float(planner_acc.get("provider_cost_upper_estimate_usd", 0.0))
                plan = parse_planner_output(planner_content)
            except Exception as err:
                plan_valid = False
                planner_error = f"{type(err).__name__}: {err}"
                plan = build_graph_plan(question, router_pred, graph, projection["coverage"])
                plan["rationale"] = "Deterministic GraphOp fallback after planner parse/transport error."
        timings["planner_seconds"] = time.perf_counter() - t0

        # Stage 4: Bounded Deterministic Graph Plan Execution (Max 2 Rounds)
        t0 = time.perf_counter()
        tool_trace = []
        op_results = []
        rounds_executed = 1
        is_legacy_plan = plan.get("plan_mode") == "legacy_tools" or (
            bool(plan.get("tool_calls")) and not plan.get("graph_ops")
        )

        if not is_legacy_plan:
            raw_ops = [GraphOp.from_dict(d) for d in (plan.get("graph_ops") or [])]
            graph_ops = self._enrich_graph_ops_with_expanded_terms(raw_ops, plan.get("expanded_terms") or [])
            op_results = execute_graph_plan(
                graph_ops,
                graph,
                patient_state=patient_state,
                query_vector=query_vector,
            )
            tool_trace = [_op_result_to_trace_step(r, round_num=1) for r in op_results]

            # Optional bounded Round-2 hybrid fallback if planner requested fallback or all non-absence ops returned empty
            has_hybrid = any(r.op == "HYBRID_SEARCH" for r in op_results)
            any_matched = any(r.matched_entries for r in op_results)
            any_verified_absence = any(
                (not r.matched_entries) and r.op in {"CONCEPT_FILTER", "UNINDEXED_SCAN", "TEMPORAL_SERIES"}
                for r in op_results
            )
            if (
                not deterministic_only
                and not has_hybrid
                and rounds_executed < MAX_TOOL_ROUNDS
                and (plan.get("needs_hybrid_fallback") or (not any_matched and not any_verified_absence))
            ):
                rounds_executed = 2
                fallback_op = GraphOp(
                    op="HYBRID_SEARCH",
                    params={
                        "query": question,
                        "resource_types": None if router_pred.get("fallback_to_hybrid") else router_pred.get("effective_resource_types"),
                        "top_k": 16,
                        "expand_hops": 1,
                    },
                    weight=0.35,
                    rationale="Round-2 hybrid fallback after sparse Round-1 graph execution.",
                )
                r2_res = execute_graph_plan(
                    [fallback_op],
                    graph,
                    patient_state=patient_state,
                    query_vector=query_vector,
                )
                for r in r2_res:
                    r.op_index = len(op_results) + 1
                    r.cert_id = f"#cert_{r.op_index}"
                    op_results.append(r)
                    tool_trace.append(_op_result_to_trace_step(r, round_num=2))
        else:
            # Backward-compatible translation of legacy tool_calls into composable GraphOps + stratified packing
            discovered_codes = set()
            matched_entries_pool = []
            round1_calls = sorted(
                plan.get("tool_calls") or [],
                key=lambda c: 0 if c["tool"] == "discover_patient_codes" else 1,
            )
            round1_trace = []
            round1_ops = []

            for call in round1_calls:
                if call["tool"] == "discover_patient_codes":
                    args = call.get("args") or {}
                    terms = args.get("expanded_terms") or plan.get("expanded_terms") or []
                    disc = discover_patient_codes(
                        projection,
                        terms,
                        resource_types=args.get("resource_types"),
                        enable_rxnav=enable_rxnav,
                    )
                    discovered_codes.update(disc.get("matched_codes", []))
                    matched_entries_pool.extend(disc.get("matched_entries", []))
                    step = {"round": 1, **disc}
                    round1_trace.append(step)
                    tool_trace.append(step)
                else:
                    compiled = compile_legacy_calls_to_graph_ops(
                        [call],
                        plan.get("expanded_terms") or [],
                        question,
                        discovered_codes=discovered_codes,
                        seed_entries=matched_entries_pool,
                    )
                    if compiled:
                        res_list = execute_graph_plan(
                            compiled,
                            graph,
                            patient_state=patient_state,
                            query_vector=query_vector,
                        )
                        for r in res_list:
                            r.op_index = len(op_results) + 1
                            r.cert_id = f"#cert_{r.op_index}"
                            op_results.append(r)
                            round1_ops.append(r)
                            matched_entries_pool.extend(r.matched_entries)
                            step = _op_result_to_trace_step(r, round_num=1)
                            round1_trace.append(step)
                            tool_trace.append(step)

            # If Round 1 only ran discover_patient_codes without producing a GraphOp, attach CONCEPT_FILTER for matched codes
            if not op_results and discovered_codes:
                disc_op = GraphOp(
                    op="CONCEPT_FILTER",
                    params={"codes": sorted(discovered_codes), "limit": 40, "_legacy_tool": "discover_patient_codes"},
                    weight=0.60,
                    rationale="Materialize discovered patient codes as CONCEPT_FILTER.",
                )
                for r in execute_graph_plan([disc_op], graph, patient_state=patient_state, query_vector=query_vector):
                    r.op_index = len(op_results) + 1
                    r.cert_id = f"#cert_{r.op_index}"
                    op_results.append(r)

            round2_calls = plan_round2_actions(round1_trace, router_pred, plan, projection)
            round1_ran_unindexed = any(step.get("tool") == "query_unindexed_resources" for step in round1_trace)
            obs_index_set = {
                u["entry_index"]
                for u in projection["units"]
                if u["fields"].get("resourceType") == "Observation"
            }
            round1_has_obs_hits = any(i in obs_index_set for i in matched_entries_pool)
            round2_calls = [
                call
                for call in round2_calls
                if not (
                    call["tool"] == "temporal_extremes"
                    and not (call.get("args") or {}).get("code")
                    and not (call.get("args") or {}).get("entries")
                    and (round1_ran_unindexed or (not round1_has_obs_hits and not discovered_codes))
                )
            ]
            if round2_calls and rounds_executed < MAX_TOOL_ROUNDS:
                rounds_executed = 2
                r2_ops = compile_legacy_calls_to_graph_ops(
                    round2_calls,
                    plan.get("expanded_terms") or [],
                    question,
                    discovered_codes=discovered_codes,
                    seed_entries=matched_entries_pool,
                )
                if r2_ops:
                    r2_res = execute_graph_plan(
                        r2_ops,
                        graph,
                        patient_state=patient_state,
                        query_vector=query_vector,
                    )
                    for r in r2_res:
                        r.op_index = len(op_results) + 1
                        r.cert_id = f"#cert_{r.op_index}"
                        op_results.append(r)
                        tool_trace.append(_op_result_to_trace_step(r, round_num=2))

        assert rounds_executed <= MAX_TOOL_ROUNDS
        timings["tools_seconds"] = time.perf_counter() - t0

        # Stage 5: Quota-Stratified Subgraph Packing + Formal #cert_N Certificates <= budget
        t0 = time.perf_counter()
        unit_tokens_cache = patient_state.get("unit_tokens")
        if unit_tokens_cache is None:
            unit_tokens_cache = {}
            patient_state["unit_tokens"] = unit_tokens_cache

        targets_allergies = _query_targets_allergies(question, router_pred, plan, tool_trace)
        packed = pack_stratified_subgraph(
            op_results,
            graph,
            self.budget_tokenizer,
            budget=budget,
            safety_info=safety_info,
            unit_tokens=unit_tokens_cache,
            anchor_patient=(is_legacy_plan and targets_allergies),
        )
        packed_entries = packed["entries"]
        cert = packed["certificate"]
        safety_banner_text = packed["safety_banner"]
        full_text = packed["text"]
        total_pack_tokens = packed["tokens"]
        header_tokens = packed["header_tokens"]
        evidence_tokens = packed["evidence_tokens"]
        patient_ref = infer_patient_ref(projection["units"])

        all_units_by_idx = {u["entry_index"]: u for u in projection["units"]}
        for idx in packed_entries:
            if idx not in all_units_by_idx and idx in graph.nodes:
                all_units_by_idx[idx] = graph.nodes[idx].to_unit()
        admitted_units = [graph.nodes[i].to_unit() for i in packed_entries if i in graph.nodes]
        timings["pack_seconds"] = time.perf_counter() - t0

        if deterministic_only:
            timings["summarizer_seconds"] = 0.0
            timings["verifier_seconds"] = 0.0
            timings["end_to_end_seconds"] = time.perf_counter() - total_start
            raw_tokens = patient_state.get("raw_tokens")
            if raw_tokens is None:
                raw_tokens = self._count_tokens(Path(case["source_path"]).read_text())
                patient_state["raw_tokens"] = raw_tokens
            billing_stripped_tokens = patient_state.get("billing_stripped_tokens")
            if billing_stripped_tokens is None:
                billing_stripped_tokens = self._count_tokens(render_units(projection["units"]))
                patient_state["billing_stripped_tokens"] = billing_stripped_tokens
            return {
                "call_id": call_id,
                "patient": case.get("patient_id") or Path(case["source_path"]).stem,
                "question": question,
                "method": "router_preview",
                "budget": budget,
                "status": "router_preview_verified",
                "answer": {"claims": [], "gaps": []},
                "raw_answer": None,
                "router": router_pred,
                "plan": {
                    "valid": True,
                    "error": None,
                    "rounds_executed": rounds_executed,
                    "shortcut_used": False,
                    **plan,
                },
                "tool_trace": tool_trace,
                "safety_context": {**safety_info, "banner_text": safety_banner_text},
                "certificate": cert,
                "all_units_by_idx": all_units_by_idx,
                "verification": {
                    "initial": {"tier1_passed": True, "tier1_errors": [], "tier2_passed": True, "tier2_errors": [], "checked_dates": 0, "checked_numbers": 0, "all_passed": True},
                    "final": {"tier1_passed": True, "tier1_errors": [], "tier2_passed": True, "tier2_errors": [], "checked_dates": 0, "checked_numbers": 0, "all_passed": True},
                    "repair_attempts": 0,
                    "repair_error": None,
                },
                "checks": {"citation_integrity": True},
                "pack": {
                    "schema": "stratified-graph-pack-v1",
                    "render_mode": "compressed",
                    "patient_ref": patient_ref,
                    "entries": packed_entries,
                    "pointers": packed["pointers"],
                    "tokens": total_pack_tokens,
                    "evidence_tokens": evidence_tokens,
                    "header_tokens": header_tokens,
                    "text": full_text,
                    "source_sha256": snapshot.sha256,
                    "source_path": case["source_path"],
                },
                "token_tiers": {
                    "raw_tokens": raw_tokens,
                    "billing_stripped_tokens": billing_stripped_tokens,
                    "packed_tokens": total_pack_tokens,
                    "reduction_vs_raw": 1.0 - total_pack_tokens / max(raw_tokens, 1),
                    "reduction_vs_billing_stripped": 1.0 - total_pack_tokens / max(billing_stripped_tokens, 1),
                },
                "reduction_vs_raw": 1.0 - total_pack_tokens / max(raw_tokens, 1),
                "usage": total_usage,
                "provider_cost_upper_estimate_usd": 0.0,
                "query_encoding": embed_receipt,
                "timings": timings,
                "generation_seconds": 0.0,
                "retrieval_seconds": timings.get("embed_seconds", 0.0) + timings.get("router_seconds", 0.0) + timings.get("tools_seconds", 0.0) + timings.get("pack_seconds", 0.0),
                "end_to_end_seconds": timings["end_to_end_seconds"],
            }

        # Stage 6: Summarizer LLM (Compact + #cert_N Citations)
        t0 = time.perf_counter()
        summarizer_req = request_for(question, full_text, summarizer_config)
        summarizer_raw = self.llm_caller(summarizer_req, f"icr-{call_id}-sum", provider_config=summarizer_provider)
        draft_content, sum_acc = validate_llm_response(
            summarizer_raw,
            summarizer_req,
            summarizer_config,
            provider_config=summarizer_provider,
        )
        _accumulate_usage(total_usage, sum_acc)
        total_cost += float(sum_acc.get("provider_cost_upper_estimate_usd", 0.0))
        timings["summarizer_seconds"] = time.perf_counter() - t0

        # Stage 7: Tier-1 + Tier-2 (+ Optional Tier-3 NLI) Verifier + Max-1 Repair
        t0 = time.perf_counter()
        verify_kwargs = {
            "certificate": cert,
            "tool_trace": tool_trace,
        }
        if enable_tier3_nli or self.nli_verifier is not None:
            verify_kwargs["graph"] = graph
            verify_kwargs["enable_tier3_nli"] = True
            if self.nli_verifier is not None:
                verify_kwargs["nli_verifier"] = self.nli_verifier

        verification = verify_answer(
            draft_content,
            snapshot,
            admitted_units,
            **verify_kwargs,
        )
        initial_verification = {k: v for k, v in verification.items() if k != "tier1_result"}
        final_content = draft_content
        repair_attempts = 0
        repair_error = None

        if not verification["all_passed"] and repair_attempts < MAX_REPAIR_ATTEMPTS:
            repair_attempts += 1
            try:
                repair_req = build_repair_request(summarizer_req, draft_content, verification, repair_config)
                repair_raw = self.llm_caller(repair_req, f"icr-{call_id}-repair", provider_config=repair_provider)
                repair_content, rep_acc = validate_llm_response(
                    repair_raw,
                    repair_req,
                    repair_config,
                    provider_config=repair_provider,
                )
                _accumulate_usage(total_usage, rep_acc)
                total_cost += float(rep_acc.get("provider_cost_upper_estimate_usd", 0.0))
                final_content = repair_content
                verification = verify_answer(
                    final_content,
                    snapshot,
                    admitted_units,
                    **verify_kwargs,
                )
            except Exception as err:
                repair_error = f"{type(err).__name__}: {err}"
        timings["verifier_seconds"] = time.perf_counter() - t0
        timings["end_to_end_seconds"] = time.perf_counter() - total_start

        raw_tokens = patient_state.get("raw_tokens")
        if raw_tokens is None:
            raw_tokens = self._count_tokens(Path(case["source_path"]).read_text())
            patient_state["raw_tokens"] = raw_tokens
        billing_stripped_tokens = patient_state.get("billing_stripped_tokens")
        if billing_stripped_tokens is None:
            billing_stripped_tokens = self._count_tokens(render_units(projection["units"]))
            patient_state["billing_stripped_tokens"] = billing_stripped_tokens

        parsed_answer = None
        canonical_answer = None
        if verification["tier1_passed"] and verification["tier1_result"] is not None:
            parsed_answer = json.loads(final_content)
            canonical_answer = {
                "claims": verification["tier1_result"]["canonical_claims"],
                "gaps": parsed_answer["gaps"],
            }
        else:
            try:
                parsed_answer = json.loads(final_content)
                canonical_answer = parsed_answer
            except Exception:
                canonical_answer = {"claims": [], "gaps": ["Answer verification failed."]}

        final_verification = {k: v for k, v in verification.items() if k != "tier1_result"}
        status = "passed_integrity" if verification["all_passed"] else "failed"

        return {
            "call_id": call_id,
            "patient": case.get("patient_id") or Path(case["source_path"]).stem,
            "question": question,
            "method": "agent",
            "budget": budget,
            "status": status,
            "answer": canonical_answer,
            "raw_answer": parsed_answer,
            "router": router_pred,
            "plan": {
                "valid": plan_valid,
                "error": planner_error,
                "rounds_executed": rounds_executed,
                "shortcut_used": planner_shortcut_used,
                **plan,
            },
            "tool_trace": tool_trace,
            "safety_context": {**safety_info, "banner_text": safety_banner_text},
            "certificate": cert,
            "verification": {
                "initial": initial_verification,
                "final": final_verification,
                "repair_attempts": repair_attempts,
                "repair_error": repair_error,
            },
            "checks": verification.get("tier1_result") or {"citation_integrity": False},
            "pack": {
                "schema": "stratified-graph-pack-v1",
                "render_mode": "compressed",
                "patient_ref": patient_ref,
                "entries": packed_entries,
                "pointers": packed["pointers"],
                "tokens": total_pack_tokens,
                "evidence_tokens": evidence_tokens,
                "header_tokens": header_tokens,
                "text": full_text,
                "source_sha256": snapshot.sha256,
                "source_path": case["source_path"],
            },
            "token_tiers": {
                "raw_tokens": raw_tokens,
                "billing_stripped_tokens": billing_stripped_tokens,
                "packed_tokens": total_pack_tokens,
                "reduction_vs_raw": 1.0 - total_pack_tokens / max(raw_tokens, 1),
                "reduction_vs_billing_stripped": 1.0 - total_pack_tokens / max(billing_stripped_tokens, 1),
            },
            "reduction_vs_raw": 1.0 - total_pack_tokens / max(raw_tokens, 1),
            "usage": total_usage,
            "provider_cost_upper_estimate_usd": total_cost,
            "query_encoding": embed_receipt,
            "timings": timings,
            "generation_seconds": timings.get("planner_seconds", 0.0) + timings.get("summarizer_seconds", 0.0),
            "retrieval_seconds": timings.get("embed_seconds", 0.0) + timings.get("router_seconds", 0.0) + timings.get("tools_seconds", 0.0) + timings.get("pack_seconds", 0.0),
            "end_to_end_seconds": timings["end_to_end_seconds"],
        }
