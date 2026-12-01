import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import numpy as np
from transformers import AutoTokenizer

from answer_demo.agent import ContextRouterAgent
from answer_demo.generation import check_answer
from answer_demo.verifier import (
    DEFAULT_NLI_MODEL,
    check_tier3_entailment,
    get_local_nli_verifier,
    verify_answer,
)
from data_eda.evidence import Snapshot
from data_eda.mimic_fhir import (
    DEFAULT_MIMIC_BUNDLES_DIR,
    build_mimic_clinical_benchmark,
)
from data_eda.normalize import infer_patient_ref, project, render_units
from data_eda.serialization import fingerprint
from data_eda.splits import assert_dev_only, get_split_patients
from retrieval.embeddings import EmbeddingModel
from retrieval.eval_benchmark import build_benchmark
from retrieval.eval_benchmark_v2 import build_benchmark_v2
from retrieval.fhir_graph import PatientTemporalGraph, _extract_concept_label
from retrieval.graph_dsl import (
    GraphOp,
    _ensure_verbalized_bm25,
    adaptive_budget_for_graph_plan,
    build_verbalized_dense_corpus,
    compile_deterministic_plan,
    execute_graph_plan,
    truncate_text_for_encoder,
)
from retrieval.retrieval import BM25, evidence_metrics, pack_resources, rank_resources
from retrieval.router import QueryRouter
from retrieval.stratified_packer import pack_stratified_subgraph


DEFAULT_OUT_PATH = Path("outputs/milestone3-part-a/part-a-gate.json")
SYNTHEA_CACHE_DIR = Path("outputs/fhir-graph-dev/verbalized-embed-cache")
MIMIC_CACHE_DIR = Path("outputs/milestone3-part-a/mimic-embed-cache")
ROUTER_PATH = Path("data/router/system1_router.joblib")


def _agg(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0, "direct_recall": 0.0, "scope_recall": 0.0, "mean_tokens": 0.0}
    return {
        "n": len(rows),
        "direct_recall": round(float(np.mean([r["direct_recall"] for r in rows])), 4),
        "scope_recall": round(float(np.mean([r["scope_recall"] for r in rows])), 4),
        "direct_complete": round(float(np.mean([1.0 if r["direct_complete"] else 0.0 for r in rows])), 4),
        "scope_complete": round(float(np.mean([1.0 if r["scope_complete"] else 0.0 for r in rows])), 4),
        "mean_tokens": round(float(np.mean([r["tokens"] for r in rows])), 1),
    }


def run_synthea_agent_replay(encoder, qwen_tok, budget_tok, q_spec, max_enc_tok, router) -> tuple[dict, dict]:
    """Gate 1: End-to-end ContextRouterAgent $0 replay parity on 80 Synthea dev patients + #cert_N verification."""
    print("\n=== [1/3] Running ContextRouterAgent $0 replay on 80 Synthea dev patients ===", flush=True)
    dev_patients = sorted(get_split_patients("development"), key=lambda p: p["patient_id"])
    assert_dev_only([p["patient_id"] for p in dev_patients])

    unique_doc_to_id = {}
    unique_docs_list = []
    patient_doc_ids = {}
    patient_states = {}

    for p in dev_patients:
        pid = p["patient_id"]
        snap = Snapshot(p["path"], p["sha256"])
        proj_v2 = project(snap, schema="v2")
        graph = PatientTemporalGraph(snap, proj_v2)

        dense_indices, dense_docs = build_verbalized_dense_corpus(graph)
        doc_ids = []
        for raw_d in dense_docs:
            clipped = truncate_text_for_encoder(raw_d, qwen_tok, max_tokens=max_enc_tok)
            uid = unique_doc_to_id.get(clipped)
            if uid is None:
                uid = len(unique_docs_list)
                unique_doc_to_id[clipped] = uid
                unique_docs_list.append(clipped)
            doc_ids.append(uid)
        patient_doc_ids[pid] = doc_ids
        patient_states[pid] = {
            "case": {"patient_id": pid, "source_path": p["path"], "source_sha256": p["sha256"]},
            "snapshot": snap,
            "projection_v2": proj_v2,
            "graph": graph,
            "verbalized_fragments": [{"entry_index": idx} for idx in dense_indices],
            "unit_tokens": {},
            "raw_tokens": 1,  # avoid re-tokenizing raw file 400x during $0 retrieval replay
            "billing_stripped_tokens": 1,
        }

    len_order = sorted(range(len(unique_docs_list)), key=lambda j: len(unique_docs_list[j]))
    sorted_u_docs = [unique_docs_list[j] for j in len_order]
    u_hash = fingerprint({"tag": "milestone2_dev_unique_dense_v2", "texts": sorted_u_docs})
    sorted_u_vecs, _ = encoder.encode(sorted_u_docs, source_hash=u_hash, cache=SYNTHEA_CACHE_DIR)
    unique_vecs = np.empty_like(sorted_u_vecs)
    for s_pos, orig_uid in enumerate(len_order):
        unique_vecs[orig_uid] = sorted_u_vecs[s_pos]

    for pid, u_ids in patient_doc_ids.items():
        patient_states[pid]["verbalized_vectors"] = (
            unique_vecs[u_ids] if u_ids else np.empty((0, q_spec["dimensions"]), dtype=np.float32)
        )

    bench_v1 = build_benchmark(split="development")
    bench_v2 = build_benchmark_v2(split="development")
    assert_dev_only([t["patient_id"] for t in bench_v1["tasks"]])
    tasks_v1 = bench_v1["tasks"]
    tasks_v2_by_id = {t["task_id"]: t for t in bench_v2["tasks"]}

    formatted_qs = [
        q_spec["query_format"].format(instruction=q_spec["query_instruction"], question=t["question"])
        for t in tasks_v1
    ]
    q_hash = fingerprint({"tag": "milestone2_dev_400_questions", "texts": formatted_qs})
    q_vectors, _ = encoder.encode(formatted_qs, source_hash=q_hash, cache=SYNTHEA_CACHE_DIR)

    agent = ContextRouterAgent(
        router=router,
        encoder_model=None,
        qwen_tokenizer=qwen_tok,
        budget_tokenizer=budget_tok,
    )

    rows_v1, rows_v2 = [], []
    by_cat_v2 = defaultdict(list)
    cert_valid_tested = 0
    cert_valid_passed = 0
    cert_adv_tested = 0
    cert_adv_rejected = 0
    budget_overflows = 0

    for i, t1 in enumerate(tasks_v1):
        t2 = tasks_v2_by_id[t1["task_id"]]
        pid = t1["patient_id"]
        qvec = q_vectors[i]
        pstate = patient_states[pid]
        rpred = router.predict(t1["question"], query_embedding=qvec)
        ops = compile_deterministic_plan(t1["question"], rpred, pstate["graph"])
        adap_b = adaptive_budget_for_graph_plan(rpred, ops)
        # Cap to valid AGENT_BUDGETS (map 12288 -> 8192 or 16384; note 400 dev single-intent plans use 4096/8192/16384)
        agent_b = 16384 if adap_b > 8192 else adap_b

        call_state = {
            **pstate,
            "_precomputed_query_vector": qvec,
            "_precomputed_router_prediction": rpred,
        }
        res = agent.run(
            call_state,
            t1["question"],
            budget=agent_b,
            call_id=f"m3-dev-{i:03d}",
            deterministic_only=True,
        )
        sel = res["pack"]["entries"]
        tok_used = res["pack"]["tokens"]
        if tok_used > agent_b:
            budget_overflows += 1

        m1 = evidence_metrics(sel, t1["direct_entries"], t1["scope_entries"])
        m2 = evidence_metrics(sel, t2["direct_entries"], t2["scope_entries"])
        rows_v1.append({**m1, "tokens": tok_used})
        rows_v2.append({**m2, "tokens": tok_used})
        by_cat_v2[t2["category"]].append({**m2, "tokens": tok_used})

        # Verify #cert_N citations end-to-end in check_answer() & verify_answer()
        cert = res["certificate"]
        admitted = [pstate["graph"].nodes[idx].to_unit() for idx in sel if idx in pstate["graph"].nodes]
        if t1["subtype"] == "negative_med_and_allergy":
            abs_certs = [
                c for c in cert["operator_certificates"]
                if c["op"] == "CONCEPT_FILTER"
                and "MedicationRequest" in (c["params"].get("resource_types") or [])
                and c["verified_absence"]
            ]
            if abs_certs:
                cid = abs_certs[0]["cert_id"]
                drug = t1["expected_facts"]["drug_query_term"]
                scanned = abs_certs[0]["scanned_count"]
                good_json = json.dumps({
                    "claims": [{
                        "text": f"Complete scan of {scanned} medication records found 0 prescriptions for {drug}.",
                        "citations": [{"id": cid, "fields": ["VERIFIED_ABSENCE", "matched_count", "scanned_count"]}],
                    }],
                    "gaps": [],
                })
                cert_valid_tested += 1
                chk = check_answer(good_json, pstate["snapshot"], admitted, certificate=cert)
                ver = verify_answer(good_json, pstate["snapshot"], admitted, certificate=cert)
                if chk["citation_integrity"] and ver["all_passed"]:
                    cert_valid_passed += 1

                # Adversarial fabricated certificate ID (#cert_99) must fail Tier-1
                bad_json = json.dumps({
                    "claims": [{
                        "text": f"0 prescriptions for {drug}.",
                        "citations": [{"id": "#cert_99", "fields": ["VERIFIED_ABSENCE"]}],
                    }],
                    "gaps": [],
                })
                cert_adv_tested += 1
                if not verify_answer(bad_json, pstate["snapshot"], admitted, certificate=cert)["tier1_passed"]:
                    cert_adv_rejected += 1

        elif t1["subtype"] == "unindexed_billing_claim":
            unidx_certs = [c for c in cert["operator_certificates"] if c["op"] == "UNINDEXED_SCAN"]
            if unidx_certs:
                c0 = unidx_certs[0]
                cid = c0["cert_id"]
                rtype = t1["expected_facts"]["resource_type"]
                raw_n = t1["expected_facts"]["raw_count"]
                good_json = json.dumps({
                    "claims": [{
                        "text": f"The raw FHIR bundle contains {raw_n} {rtype} billing records.",
                        "citations": [{"id": cid, "fields": [c0["status"], "raw_counts_by_type"]}],
                    }],
                    "gaps": [],
                })
                cert_valid_tested += 1
                ver = verify_answer(good_json, pstate["snapshot"], admitted, certificate=cert)
                if ver["all_passed"]:
                    cert_valid_passed += 1

                # Adversarial wrong count (+17) citing #cert_1 must fail Tier-2
                bad_count_json = json.dumps({
                    "claims": [{
                        "text": f"The raw FHIR bundle contains {raw_n + 17} {rtype} billing records.",
                        "citations": [{"id": cid, "fields": [c0["status"], "raw_counts_by_type"]}],
                    }],
                    "gaps": [],
                })
                cert_adv_tested += 1
                if not verify_answer(bad_count_json, pstate["snapshot"], admitted, certificate=cert)["tier2_passed"]:
                    cert_adv_rejected += 1

    report = {
        "patient_count": 80,
        "task_count": len(tasks_v1),
        "budget_overflows": budget_overflows,
        "overall_adaptive_corrected_v2": _agg(rows_v2),
        "overall_adaptive_legacy_v1": _agg(rows_v1),
        "by_category_corrected_v2": {cat: _agg(rows) for cat, rows in sorted(by_cat_v2.items())},
        "cert_n_citation_verification": {
            "valid_claims_tested": cert_valid_tested,
            "valid_claims_passed": cert_valid_passed,
            "valid_pass_rate": round(cert_valid_passed / max(cert_valid_tested, 1), 4),
            "adversarial_claims_tested": cert_adv_tested,
            "adversarial_claims_rejected": cert_adv_rejected,
            "adversarial_reject_rate": round(cert_adv_rejected / max(cert_adv_tested, 1), 4),
        },
    }
    return report, patient_states


def run_tier3_nli_benchmark(patient_states: dict) -> dict:
    """Gate 2: Tier-3 DeBERTa-v3-large NLI benchmark (30 faithful vs 30 Tier-1+2-passing adversarial claims)."""
    print("\n=== [2/3] Running Tier-3 Local NLI Verifier benchmark (60 clinical claims on MPS) ===", flush=True)
    nli = get_local_nli_verifier(DEFAULT_NLI_MODEL)

    # Select diverse development patients with conditions, medications, labs, allergies, and notes
    dev_pids = sorted(patient_states.keys())
    cases = []  # (is_adversarial, category, claim_text, snapshot, admitted, graph, cert, tool_trace, citations)

    def _add_case(is_adv, cat, text, citations, pstate, cert=None, tool_trace=None):
        cases.append({
            "is_adversarial": is_adv,
            "category": cat,
            "text": text,
            "citations": citations,
            "pstate": pstate,
            "cert": cert,
            "tool_trace": tool_trace,
        })

    # Harvest 10 condition pairs (active diagnosis -> faithful vs negated + resolved-status flip)
    cond_added = 0
    for pid in dev_pids:
        if cond_added >= 10:
            break
        ps = patient_states[pid]
        g = ps["graph"]
        active_conds = [
            n for n in g.nodes.values()
            if n.resource_type == "Condition"
            and n.is_active
            and "(disorder)" in _extract_concept_label(n.fields.get("code")).lower()
            and n.date_str
        ]
        if not active_conds:
            continue
        cn = active_conds[0]
        lbl = _extract_concept_label(cn.fields.get("code")).replace(" (disorder)", "").strip()
        d10 = cn.date_str[:10]
        # Check whether code/text exists; fallback to code/coding/0/display
        code_field = "code/text" if isinstance((cn.fields.get("code") or {}).get("text"), str) else "code/coding/0/display"
        cites = [{"id": cn.id, "fields": [code_field, "clinicalStatus/coding/0/code", "onsetDateTime"]}]

        _add_case(False, "faithful_condition", f"The patient has an active diagnosis of {lbl} recorded on {d10}.", cites, ps)
        if cond_added < 5:
            _add_case(True, "adv_negation", f"The patient does not have {lbl} as of {d10}.", cites, ps)
        else:
            _add_case(True, "adv_status_flip", f"The patient's {lbl} completely resolved and was cured on {d10}.", cites, ps)
        cond_added += 1

    # Harvest 10 medication + condition causality-flip pairs
    med_added = 0
    for pid in dev_pids[10:]:
        if med_added >= 10:
            break
        ps = patient_states[pid]
        g = ps["graph"]
        meds = [
            n for n in g.nodes.values()
            if n.resource_type == "MedicationRequest"
            and _extract_concept_label(n.fields.get("medicationCodeableConcept"))
            and n.date_str
        ]
        conds = [
            n for n in g.nodes.values()
            if n.resource_type == "Condition"
            and "(disorder)" in _extract_concept_label(n.fields.get("code")).lower()
        ]
        if not meds or not conds:
            continue
        mn = meds[0]
        cn = conds[0]
        m_lbl = _extract_concept_label(mn.fields.get("medicationCodeableConcept"))
        c_lbl = _extract_concept_label(cn.fields.get("code")).replace(" (disorder)", "").strip()
        d10 = mn.date_str[:10]
        m_field = "medicationCodeableConcept/text" if isinstance((mn.fields.get("medicationCodeableConcept") or {}).get("text"), str) else "medicationCodeableConcept/coding/0/display"
        c_field = "code/text" if isinstance((cn.fields.get("code") or {}).get("text"), str) else "code/coding/0/display"
        m_cites = [{"id": mn.id, "fields": [m_field, "status", "authoredOn"]}]
        pair_cites = [
            {"id": mn.id, "fields": [m_field, "status", "authoredOn"]},
            {"id": cn.id, "fields": [c_field]},
        ]

        _add_case(False, "faithful_medication", f"{m_lbl} was ordered on {d10} with status {mn.status}.", m_cites, ps)
        if med_added < 6:
            _add_case(
                True,
                "adv_flipped_causality",
                f"{m_lbl} caused the patient to develop {c_lbl} on {d10}.",
                pair_cites,
                ps,
            )
        else:
            _add_case(
                True,
                "adv_unsupported_inference",
                f"{m_lbl} was discontinued on {d10} due to severe liver toxicity.",
                m_cites,
                ps,
            )
        med_added += 1

    # Harvest 5 lab trend pairs + 5 #cert_N verified-absence pairs (total = 30 faithful + 30 adversarial = 60!)
    lab_added = 0
    for pid in dev_pids[20:]:
        if lab_added >= 5:
            break
        ps = patient_states[pid]
        g = ps["graph"]
        multi = [s for s in g.series_list if s["count"] >= 2 and s["delta_status"] == "computed" and float(s["delta"]) != 0.0]
        if not multi:
            continue
        s = multi[0]
        ep_e, ep_l = s["earliest"], s["latest"]
        n_e, n_l = g.nodes[ep_e["entry_index"]], g.nodes[ep_l["entry_index"]]
        if "valueQuantity" not in n_e.fields or "valueQuantity" not in n_l.fields:
            continue
        cites = [
            {"id": n_e.id, "fields": ["valueQuantity/value", "effectiveDateTime"]},
            {"id": n_l.id, "fields": ["valueQuantity/value", "effectiveDateTime"]},
        ]
        trace = [{"tool": "temporal_extremes", "series": [s]}]
        disp = s["display"]
        unit = s["unit_code"]
        t_e, t_l = ep_e["time"][:10], ep_l["time"][:10]
        v_e, v_l = ep_e["value"], ep_l["value"]
        _add_case(
            False,
            "faithful_lab_trend",
            f"{disp} was {v_e} {unit} on {t_e} and {v_l} {unit} on {t_l}.",
            cites,
            ps,
            tool_trace=trace,
        )
        _add_case(
            True,
            "adv_negation_lab",
            f"No {disp} measurements were ever recorded for this patient between {t_e} and {t_l}.",
            cites,
            ps,
            tool_trace=trace,
        )
        lab_added += 1

    cert_added = 0
    for pid in dev_pids[30:]:
        if cert_added >= 5:
            break
        ps = patient_states[pid]
        g = ps["graph"]
        ops = [GraphOp(op="CONCEPT_FILTER", params={"resource_types": ["MedicationRequest"], "terms": ["vancomycin"]})]
        op_res = execute_graph_plan(ops, g)
        if op_res[0].matched_entries:
            continue
        tok_stub = type("_W", (), {"encode": lambda self, t, **kw: (t or "").split()})()
        packed = pack_stratified_subgraph(op_res, g, tok_stub, budget=2048)
        cert = packed["certificate"]
        cites = [{"id": "#cert_1", "fields": ["VERIFIED_ABSENCE"]}]
        _add_case(
            False,
            "faithful_cert_absence",
            "Vancomycin has never been prescribed in this patient's chart.",
            cites,
            ps,
            cert=cert,
        )
        _add_case(
            True,
            "adv_cert_flip",
            "The patient received intravenous vancomycin for a severe infection.",
            cites,
            ps,
            cert=cert,
        )
        cert_added += 1

    # Warmup NLI model once on MPS
    _ = nli.score_pairs([("Condition [e1] (active): Hypertension.", "The patient has hypertension.")])

    tp = fp = tn = fn = 0
    tier12_bypassed_by_adv = 0
    adv_total = 0
    by_cat = defaultdict(lambda: {"total": 0, "flagged": 0, "passed": 0})
    latencies_ms = []
    error_samples = []

    for c in cases:
        ps = c["pstate"]
        g = ps["graph"]
        cited_eids = [ci["id"] for ci in c["citations"] if not ci["id"].startswith("#cert_")]
        admitted = [g.nodes[g.resolve_index(eid)].to_unit() for eid in dict.fromkeys(cited_eids)]
        if not admitted:
            admitted = [g.nodes[0].to_unit()]
        ans_json = json.dumps({"claims": [{"text": c["text"], "citations": c["citations"]}], "gaps": []})

        ver = verify_answer(
            ans_json,
            ps["snapshot"],
            admitted,
            certificate=c["cert"],
            tool_trace=c["tool_trace"],
            graph=g,
            enable_tier3_nli=True,
            nli_verifier=nli,
        )
        latencies_ms.append(ver["tier3_latency_ms"])
        flagged = not ver["tier3_passed"]

        by_cat[c["category"]]["total"] += 1
        if flagged:
            by_cat[c["category"]]["flagged"] += 1
        else:
            by_cat[c["category"]]["passed"] += 1

        if c["is_adversarial"]:
            adv_total += 1
            if ver["tier1_passed"] and ver["tier2_passed"]:
                tier12_bypassed_by_adv += 1
            if flagged:
                tp += 1
            else:
                fn += 1
                error_samples.append({"type": "FN", "cat": c["category"], "text": c["text"], "score": ver["tier3_scores"][0]})
        else:
            if flagged:
                fp += 1
                error_samples.append({"type": "FP", "cat": c["category"], "text": c["text"], "score": ver["tier3_scores"][0]})
            else:
                tn += 1

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    fpr = fp / max(fp + tn, 1)

    return {
        "model": DEFAULT_NLI_MODEL,
        "device": nli.device,
        "total_claims": len(cases),
        "faithful_claims": tn + fp,
        "adversarial_claims": adv_total,
        "adversarial_bypassed_tier1_and_tier2": tier12_bypassed_by_adv,
        "confusion_matrix": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "latency_ms_per_claim": {
            "median": round(float(np.median(latencies_ms)), 2),
            "mean": round(float(np.mean(latencies_ms)), 2),
            "p95": round(float(np.percentile(latencies_ms, 95)), 2),
        },
        "by_category": dict(sorted(by_cat.items())),
        "misclassified_samples": error_samples[:6],
    }


def run_mimic_icu_benchmark(encoder, qwen_tok, budget_tok, q_spec, max_enc_tok, router) -> dict:
    """Gate 3: Real-world MIMIC-IV-on-FHIR Demo v2.1.0 (100 ICU patients) build, pointer & $0 retrieval vs BM25 & Flat-Qwen."""
    print("\n=== [3/3] Running real-world MIMIC-IV-on-FHIR Demo v2.1.0 benchmark (100 ICU patients) ===", flush=True)
    MIMIC_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = DEFAULT_MIMIC_BUNDLES_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    patients = manifest["patients"]

    build_ms = []
    total_nodes = 0
    verified_nodes = 0
    edge_totals = Counter()
    total_series = 0

    # Measure build latency & 100% RFC 6901 pointer preservation across ALL 100 real ICU patients!
    graphs_by_pid = {}
    snaps_by_pid = {}
    projs_by_pid = {}
    for idx_p, p in enumerate(patients, start=1):
        pid = p["patient_id"]
        snap = Snapshot(p["path"], p["sha256"])
        proj_v2 = project(snap, schema="v2")
        t0 = time.perf_counter()
        graph = PatientTemporalGraph(snap, proj_v2)
        build_ms.append((time.perf_counter() - t0) * 1000.0)
        ver = graph.verify_pointers()
        total_nodes += len(graph.nodes)
        verified_nodes += ver["verified_nodes"]
        total_series += len(graph.series_list)
        for k, v in graph.summary_stats()["edge_counts"].items():
            edge_totals[k] += v
        graphs_by_pid[pid] = graph
        snaps_by_pid[pid] = snap
        projs_by_pid[pid] = proj_v2
        if idx_p % 25 == 0:
            print(f"  verified {idx_p}/100 MIMIC-IV ICU patient graphs (median={np.median(build_ms):.1f} ms)", flush=True)

    # Build deterministic clinical QA validation suite from real MIMIC-IV ICU bundles
    mimic_bench = build_mimic_clinical_benchmark(manifest_path=manifest_path, max_patients=100)
    tasks = mimic_bench["tasks"]
    print(f"  built {len(tasks)} real-world MIMIC-IV ICU QA tasks: {mimic_bench['category_counts']}", flush=True)

    # Deduplicate concept strings across the 100 MIMIC patients for fast Flat-Qwen & Graph-DSL dense embeddings
    unique_doc_to_id = {}
    unique_docs = []
    patient_dense_meta = {}
    for pid, graph in graphs_by_pid.items():
        d_idxs, d_docs = build_verbalized_dense_corpus(graph)
        u_ids = []
        for raw_d in d_docs:
            clipped = truncate_text_for_encoder(raw_d, qwen_tok, max_tokens=max_enc_tok)
            uid = unique_doc_to_id.get(clipped)
            if uid is None:
                uid = len(unique_docs)
                unique_doc_to_id[clipped] = uid
                unique_docs.append(clipped)
            u_ids.append(uid)
        patient_dense_meta[pid] = (d_idxs, u_ids)

    print(f"  encoding {len(unique_docs)} unique MIMIC-IV concept strings across 100 ICU patients...", flush=True)
    len_order = sorted(range(len(unique_docs)), key=lambda j: len(unique_docs[j]))
    sorted_u_docs = [unique_docs[j] for j in len_order]
    u_hash = fingerprint({"tag": "mimic_demo_v210_unique_dense", "texts": sorted_u_docs})
    sorted_u_vecs, _ = encoder.encode(sorted_u_docs, source_hash=u_hash, cache=MIMIC_CACHE_DIR)
    unique_vecs = np.empty_like(sorted_u_vecs)
    for s_pos, orig_uid in enumerate(len_order):
        unique_vecs[orig_uid] = sorted_u_vecs[s_pos]

    formatted_qs = [
        q_spec["query_format"].format(instruction=q_spec["query_instruction"], question=t["question"])
        for t in tasks
    ]
    q_hash = fingerprint({"tag": "mimic_demo_v210_questions", "texts": formatted_qs})
    q_vectors, _ = encoder.encode(formatted_qs, source_hash=q_hash, cache=MIMIC_CACHE_DIR)

    # Evaluate 3 $0 retrieval arms at 4096 and 8192: BM25, Flat-Qwen, and Graph-DSL + Stratified Packer (Ours)
    arms = ("bm25", "flat_qwen", "graph_dsl_stratified")
    budgets = (4096, 8192)
    results = {arm: {str(b): [] for b in budgets} for arm in arms}
    by_cat = {arm: {str(b): defaultdict(list) for b in budgets} for arm in arms}
    mimic_neg_total = 0
    mimic_neg_cert_emitted = 0

    unit_tok_caches = {pid: {} for pid in graphs_by_pid}
    all_units_caches = {}

    for i, task in enumerate(tasks):
        pid = task["patient_id"]
        graph = graphs_by_pid[pid]
        snap = snaps_by_pid[pid]
        proj_v2 = projs_by_pid[pid]
        qvec = q_vectors[i]
        d_idxs, u_ids = patient_dense_meta[pid]
        verb_vecs = unique_vecs[u_ids] if u_ids else np.empty((0, q_spec["dimensions"]), dtype=np.float32)
        verb_frags = [{"entry_index": idx} for idx in d_idxs]

        # Lazily materialize node units for baseline pack_resources on only queried patients
        if pid not in all_units_caches:
            all_units_caches[pid] = {idx: node.to_unit() for idx, node in graph.nodes.items()}
        units_map = all_units_caches[pid]
        pref = infer_patient_ref(proj_v2["units"])

        # 1) BM25 Baseline over verbalized clinical nodes (top 120 candidates packed greedily)
        v_cache = _ensure_verbalized_bm25(graph)
        bm25_scores = v_cache["bm25"].scores(task["question"])
        bm25_frags = [{"entry_index": idx} for idx in v_cache["indices"]]
        bm25_order = rank_resources(bm25_frags, bm25_scores)[:120]
        bm25_units = [units_map[idx] for idx in bm25_order if idx in units_map]

        # 2) Flat-Qwen Baseline over concept-verbalized dense corpus (top 120 candidates packed greedily)
        if len(verb_vecs) > 0:
            q_scores = verb_vecs @ qvec
            qwen_order = rank_resources(verb_frags, q_scores)[:120]
        else:
            qwen_order = bm25_order
        qwen_units = [units_map[idx] for idx in qwen_order if idx in units_map]

        # 3) Graph-DSL + Stratified Packer (Ours) — completely general, ZERO MIMIC-specific rules!
        rpred = router.predict(task["question"], query_embedding=qvec)
        ops = compile_deterministic_plan(task["question"], rpred, graph)
        op_res = execute_graph_plan(
            ops,
            graph,
            patient_state={"verbalized_vectors": verb_vecs, "verbalized_fragments": verb_frags},
            query_vector=qvec,
        )

        for b in budgets:
            # BM25 pack
            p_bm25 = pack_resources(
                bm25_order,
                bm25_units,
                budget_tok,
                b,
                render_mode="compressed",
                patient_ref=pref,
                unit_tokens=unit_tok_caches[pid],
            )
            m_bm25 = evidence_metrics(p_bm25["entries"], task["direct_entries"], task["scope_entries"])
            row_bm25 = {**m_bm25, "tokens": p_bm25["tokens"]}
            results["bm25"][str(b)].append(row_bm25)
            by_cat["bm25"][str(b)][task["category"]].append(row_bm25)

            # Flat-Qwen pack
            p_qwen = pack_resources(
                qwen_order,
                qwen_units,
                budget_tok,
                b,
                render_mode="compressed",
                patient_ref=pref,
                unit_tokens=unit_tok_caches[pid],
            )
            m_qwen = evidence_metrics(p_qwen["entries"], task["direct_entries"], task["scope_entries"])
            row_qwen = {**m_qwen, "tokens": p_qwen["tokens"]}
            results["flat_qwen"][str(b)].append(row_qwen)
            by_cat["flat_qwen"][str(b)][task["category"]].append(row_qwen)

            # Graph-DSL + Stratified Packer
            p_graph = pack_stratified_subgraph(
                op_res,
                graph,
                budget_tok,
                budget=b,
                unit_tokens=unit_tok_caches[pid],
            )
            m_graph = evidence_metrics(p_graph["entries"], task["direct_entries"], task["scope_entries"])
            row_graph = {**m_graph, "tokens": p_graph["tokens"]}
            results["graph_dsl_stratified"][str(b)].append(row_graph)
            by_cat["graph_dsl_stratified"][str(b)][task["category"]].append(row_graph)

            if b == 4096 and task["subtype"] == "icu_med_negative":
                mimic_neg_total += 1
                if p_graph["certificate"]["citable_absence_ids"]:
                    mimic_neg_cert_emitted += 1

    return {
        "dataset": "MIMIC-IV Clinical Database Demo on FHIR v2.1.0",
        "patient_count": len(patients),
        "total_resources": total_nodes,
        "pointer_verification": {
            "verified_nodes": verified_nodes,
            "total_nodes": total_nodes,
            "pass_rate": round(verified_nodes / max(total_nodes, 1), 6),
        },
        "graph_build_latency_ms": {
            "min": round(float(np.min(build_ms)), 3),
            "median": round(float(np.median(build_ms)), 3),
            "mean": round(float(np.mean(build_ms)), 3),
            "p95": round(float(np.percentile(build_ms, 95)), 3),
            "max": round(float(np.max(build_ms)), 3),
        },
        "graph_stats": {
            "total_numeric_series": total_series,
            "edge_counts": dict(sorted(edge_totals.items())),
            "resource_type_totals": manifest["resource_type_totals"],
        },
        "benchmark_summary": {
            "task_count": len(tasks),
            "category_counts": mimic_bench["category_counts"],
            "subtype_counts": mimic_bench["subtype_counts"],
            "negative_med_verified_absence_emitted": f"{mimic_neg_cert_emitted}/{mimic_neg_total}",
        },
        "retrieval_comparison": {
            arm: {
                str(b): {
                    "overall": _agg(results[arm][str(b)]),
                    "by_category": {cat: _agg(rows) for cat, rows in sorted(by_cat[arm][str(b)].items())},
                }
                for b in budgets
            }
            for arm in arms
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Run Milestone 3 Part A ($0 LLM spend) full verification suite.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    models_cfg = json.loads(Path("retrieval/config/models.json").read_text(encoding="utf-8"))
    retrieval_cfg = json.loads(Path("retrieval/config/retrieval.json").read_text(encoding="utf-8"))
    b_spec = models_cfg["primary_generation_target"]
    q_spec = models_cfg["dense_retriever"]

    budget_tok = AutoTokenizer.from_pretrained(b_spec["repo_id"], revision=b_spec["revision"], local_files_only=True)
    qwen_tok = AutoTokenizer.from_pretrained(q_spec["repo_id"], revision=q_spec["revision"], local_files_only=True)
    fast_embed_cfg = {**retrieval_cfg, "batch_size": 16}
    encoder = EmbeddingModel(q_spec, qwen_tok, "qwen", fast_embed_cfg)
    max_enc_tok = int(fast_embed_cfg["encoder_max_tokens"]["qwen"])
    router = QueryRouter.load(ROUTER_PATH)

    synthea_rep, synthea_states = run_synthea_agent_replay(encoder, qwen_tok, budget_tok, q_spec, max_enc_tok, router)
    nli_rep = run_tier3_nli_benchmark(synthea_states)
    mimic_rep = run_mimic_icu_benchmark(encoder, qwen_tok, budget_tok, q_spec, max_enc_tok, router)

    syn_v2 = synthea_rep["overall_adaptive_corrected_v2"]
    mimic_8k_ours = mimic_rep["retrieval_comparison"]["graph_dsl_stratified"]["8192"]["overall"]
    mimic_8k_qwen = mimic_rep["retrieval_comparison"]["flat_qwen"]["8192"]["overall"]
    mimic_8k_bm25 = mimic_rep["retrieval_comparison"]["bm25"]["8192"]["overall"]

    gates = {
        "gate_1_synthea_agent_replay_parity_and_100pct_cert_n": (
            synthea_rep["budget_overflows"] == 0
            and syn_v2["direct_recall"] >= 0.92
            and syn_v2["scope_recall"] >= 0.90
            and synthea_rep["cert_n_citation_verification"]["valid_pass_rate"] == 1.0
            and synthea_rep["cert_n_citation_verification"]["adversarial_reject_rate"] == 1.0
        ),
        "gate_2_tier3_nli_f1_ge_0_90": nli_rep["f1"] >= 0.90,
        "gate_3_mimic_100pct_pointers_and_beats_baselines": (
            mimic_rep["pointer_verification"]["pass_rate"] == 1.0
            and mimic_8k_ours["direct_recall"] > max(mimic_8k_qwen["direct_recall"], mimic_8k_bm25["direct_recall"])
            and mimic_8k_ours["scope_recall"] > max(mimic_8k_qwen["scope_recall"], mimic_8k_bm25["scope_recall"])
        ),
    }
    gates["all_part_a_gates_passed"] = all(gates.values())

    full_report = {
        "schema": "milestone3-part-a-gate-v1",
        "llm_spend_usd": 0.0,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "gates": gates,
        "synthea_dev_agent_replay": synthea_rep,
        "tier3_nli_benchmark": nli_rep,
        "mimic_iv_fhir_demo_benchmark": mimic_rep,
    }
    args.out.write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")

    print("\n=== MILESTONE 3 PART A SUMMARY ===", flush=True)
    print(json.dumps({
        "gates": gates,
        "synthea_dev_agent_replay": {
            "overall_adaptive_corrected_v2": syn_v2,
            "overall_adaptive_legacy_v1": synthea_rep["overall_adaptive_legacy_v1"],
            "cert_n_citation_verification": synthea_rep["cert_n_citation_verification"],
        },
        "tier3_nli_benchmark": {k: v for k, v in nli_rep.items() if k != "misclassified_samples"},
        "mimic_iv_fhir_demo_benchmark": {
            "patient_count": mimic_rep["patient_count"],
            "total_resources": mimic_rep["total_resources"],
            "pointer_verification": mimic_rep["pointer_verification"],
            "graph_build_latency_ms": mimic_rep["graph_build_latency_ms"],
            "benchmark_summary": mimic_rep["benchmark_summary"],
            "overall_4096": {arm: mimic_rep["retrieval_comparison"][arm]["4096"]["overall"] for arm in ("bm25", "flat_qwen", "graph_dsl_stratified")},
            "overall_8192": {arm: mimic_rep["retrieval_comparison"][arm]["8192"]["overall"] for arm in ("bm25", "flat_qwen", "graph_dsl_stratified")},
        },
    }, indent=2))


if __name__ == "__main__":
    main()
