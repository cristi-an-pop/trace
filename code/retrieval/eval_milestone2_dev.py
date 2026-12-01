import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import numpy as np
from transformers import AutoTokenizer

from data_eda.evidence import Snapshot
from data_eda.normalize import project, verify_projection
from data_eda.serialization import fingerprint
from data_eda.splits import assert_dev_only, get_split_patients
from retrieval.embeddings import EmbeddingModel
from retrieval.eval_benchmark import build_benchmark
from retrieval.eval_benchmark_v2 import build_benchmark_v2
from retrieval.fhir_graph import PatientTemporalGraph
from retrieval.fhir_tools import safety_context
from retrieval.graph_dsl import (
    adaptive_budget_for_graph_plan,
    build_verbalized_dense_corpus,
    compile_deterministic_plan,
    execute_graph_plan,
    truncate_text_for_encoder,
)
from retrieval.retrieval import evidence_metrics
from retrieval.router import QueryRouter
from retrieval.stratified_packer import pack_stratified_subgraph


DEFAULT_OUT_PATH = Path("outputs/fhir-graph-dev/milestone2-gate.json")
EMBED_CACHE_DIR = Path("outputs/fhir-graph-dev/verbalized-embed-cache")
ROUTER_PATH = Path("data/router/system1_router.joblib")


def _aggregate_metrics(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0, "direct_recall": 0.0, "scope_recall": 0.0, "direct_complete": 0.0, "scope_complete": 0.0}
    return {
        "n": len(rows),
        "direct_recall": round(float(np.mean([r["direct_recall"] for r in rows])), 4),
        "scope_recall": round(float(np.mean([r["scope_recall"] for r in rows])), 4),
        "direct_complete": round(float(np.mean([1.0 if r["direct_complete"] else 0.0 for r in rows])), 4),
        "scope_complete": round(float(np.mean([1.0 if r["scope_complete"] else 0.0 for r in rows])), 4),
        "mean_packed_tokens": round(float(np.mean([r["packed_tokens"] for r in rows])), 1),
        "mean_budget_ceiling": round(float(np.mean([r["budget_ceiling"] for r in rows])), 1),
        "mean_packed_entries": round(float(np.mean([r["packed_count"] for r in rows])), 2),
    }


def run_milestone2_dev_gate(out_path: Path = DEFAULT_OUT_PATH) -> dict:
    t_start = time.perf_counter()
    dev_patients = sorted(get_split_patients("development"), key=lambda p: p["patient_id"])
    dev_pids = [p["patient_id"] for p in dev_patients]
    assert_dev_only(dev_pids)
    if len(dev_patients) != 80:
        raise AssertionError(f"Expected 80 development patients, got {len(dev_patients)}")

    EMBED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    models_cfg = json.loads(Path("retrieval/config/models.json").read_text(encoding="utf-8"))
    retrieval_cfg = json.loads(Path("retrieval/config/retrieval.json").read_text(encoding="utf-8"))

    b_spec = models_cfg["primary_generation_target"]
    budget_tok = AutoTokenizer.from_pretrained(
        b_spec["repo_id"],
        revision=b_spec["revision"],
        local_files_only=True,
        trust_remote_code=False,
    )

    q_spec = models_cfg["dense_retriever"]
    qwen_tok = AutoTokenizer.from_pretrained(
        q_spec["repo_id"],
        revision=q_spec["revision"],
        local_files_only=True,
        trust_remote_code=False,
    )
    fast_embed_cfg = {**retrieval_cfg, "batch_size": 16}
    encoder = EmbeddingModel(q_spec, qwen_tok, "qwen", fast_embed_cfg)
    max_enc_tok = int(fast_embed_cfg["encoder_max_tokens"]["qwen"])

    router = QueryRouter.load(ROUTER_PATH)

    print("Building 80 development PatientTemporalGraphs and verifying RFC 6901 pointers...", flush=True)
    patient_bundle_cache = {}
    total_nodes_verified = 0
    total_locators_verified = 0
    total_attachments_verified = 0
    decoded_by_rtype = Counter()

    unique_doc_to_id: dict[str, int] = {}
    unique_docs_list: list[str] = []
    patient_doc_ids: dict[str, list[int]] = {}

    for idx_p, p in enumerate(dev_patients, start=1):
        pid = p["patient_id"]
        snap = Snapshot(p["path"], p["sha256"])
        proj_v2 = project(snap, schema="v2")
        loc_count = verify_projection(snap, proj_v2)
        total_locators_verified += loc_count

        graph = PatientTemporalGraph(snap, proj_v2)
        ver = graph.verify_pointers()
        total_nodes_verified += ver["verified_nodes"]
        total_attachments_verified += ver["verified_attachments"]

        for node in graph.nodes.values():
            if node.decoded_attachments:
                decoded_by_rtype[node.resource_type] += len(node.decoded_attachments)

        dense_indices, dense_docs = build_verbalized_dense_corpus(graph)
        doc_ids_for_patient = []
        for raw_d in dense_docs:
            clipped = truncate_text_for_encoder(raw_d, qwen_tok, max_tokens=max_enc_tok)
            u_id = unique_doc_to_id.get(clipped)
            if u_id is None:
                u_id = len(unique_docs_list)
                unique_doc_to_id[clipped] = u_id
                unique_docs_list.append(clipped)
            doc_ids_for_patient.append(u_id)

        patient_doc_ids[pid] = doc_ids_for_patient
        patient_bundle_cache[pid] = {
            "snap": snap,
            "proj_v2": proj_v2,
            "graph": graph,
            "safety_info": safety_context(proj_v2, snap),
            "verbalized_fragments": [{"entry_index": idx} for idx in dense_indices],
            "unit_tokens": {},
        }

    print(f"Encoding {len(unique_docs_list)} unique clinical concept/note strings across 80 dev patients...", flush=True)
    len_order = sorted(range(len(unique_docs_list)), key=lambda j: len(unique_docs_list[j]))
    sorted_unique_docs = [unique_docs_list[j] for j in len_order]
    u_hash = fingerprint({"tag": "milestone2_dev_unique_dense_v2", "texts": sorted_unique_docs})
    sorted_u_vecs, _ = encoder.encode(sorted_unique_docs, source_hash=u_hash, cache=EMBED_CACHE_DIR)
    unique_vecs = np.empty_like(sorted_u_vecs)
    for s_pos, orig_u_id in enumerate(len_order):
        unique_vecs[orig_u_id] = sorted_u_vecs[s_pos]

    for pid, u_ids in patient_doc_ids.items():
        patient_bundle_cache[pid]["verbalized_vectors"] = (
            unique_vecs[u_ids] if u_ids else np.empty((0, q_spec["dimensions"]), dtype=np.float32)
        )

    print("Building Legacy-v1 and Corrected-v2 benchmarks on 80 development patients...", flush=True)
    bench_v1 = build_benchmark(split="development")
    bench_v2 = build_benchmark_v2(split="development")
    assert_dev_only([t["patient_id"] for t in bench_v1["tasks"]])
    assert_dev_only([t["patient_id"] for t in bench_v2["tasks"]])

    tasks_v1 = bench_v1["tasks"]
    tasks_v2_by_id = {t["task_id"]: t for t in bench_v2["tasks"]}
    if len(tasks_v1) != 400 or len(tasks_v2_by_id) != 400:
        raise AssertionError("Expected 400 tasks in both v1 and v2 dev benchmarks")

    questions = []
    for t1 in tasks_v1:
        t2 = tasks_v2_by_id[t1["task_id"]]
        if t1["question"] != t2["question"]:
            raise AssertionError(f"Question mismatch between v1 and v2 on {t1['task_id']}")
        questions.append(t1["question"])

    formatted_qs = [
        q_spec["query_format"].format(instruction=q_spec["query_instruction"], question=q)
        for q in questions
    ]
    q_hash = fingerprint({"tag": "milestone2_dev_400_questions", "texts": formatted_qs})
    q_vectors, _ = encoder.encode(formatted_qs, source_hash=q_hash, cache=EMBED_CACHE_DIR)

    budgets_to_eval = ("4096", "8192", "16384", "adaptive")
    records_v1 = {b: [] for b in budgets_to_eval}
    records_v2 = {b: [] for b in budgets_to_eval}
    by_cat_v1 = {b: defaultdict(list) for b in budgets_to_eval}
    by_cat_v2 = {b: defaultdict(list) for b in budgets_to_eval}
    by_sub_v1 = {b: defaultdict(list) for b in budgets_to_eval}
    by_sub_v2 = {b: defaultdict(list) for b in budgets_to_eval}

    op_usage_counts = Counter()
    budget_overflows = 0
    cert_arithmetic_mismatches = 0
    negative_med_tasks_total = 0
    negative_med_verified_absence_emitted = 0
    plan_exec_ms = []

    print("Executing deterministic GraphOp plans + stratified packing across 400 dev tasks ($0 LLM spend)...", flush=True)
    for i, t1 in enumerate(tasks_v1):
        t2 = tasks_v2_by_id[t1["task_id"]]
        pid = t1["patient_id"]
        qvec = q_vectors[i]
        ctx = patient_bundle_cache[pid]
        graph = ctx["graph"]

        t_op0 = time.perf_counter()
        rpred = router.predict(t1["question"], query_embedding=qvec)
        ops = compile_deterministic_plan(t1["question"], rpred, graph)
        for op in ops:
            op_usage_counts[op.op] += 1

        op_results = execute_graph_plan(
            ops,
            graph,
            patient_state={
                "verbalized_vectors": ctx["verbalized_vectors"],
                "verbalized_fragments": ctx["verbalized_fragments"],
            },
            query_vector=qvec,
        )
        plan_exec_ms.append((time.perf_counter() - t_op0) * 1000.0)

        adap_b = adaptive_budget_for_graph_plan(rpred, ops)
        pack_by_int_budget = {}
        for b_int in {4096, 8192, 16384, adap_b}:
            packed = pack_stratified_subgraph(
                op_results,
                graph,
                budget_tok,
                budget=b_int,
                safety_info=ctx["safety_info"],
                unit_tokens=ctx["unit_tokens"],
            )
            if packed["tokens"] > b_int:
                budget_overflows += 1
            for c_item in packed["certificate"]["operator_certificates"]:
                if c_item["matched_count"] != c_item["packed_count"] + c_item["omitted_count"]:
                    cert_arithmetic_mismatches += 1
            pack_by_int_budget[b_int] = packed

        if t1["subtype"] == "negative_med_and_allergy":
            negative_med_tasks_total += 1
            adap_cert = pack_by_int_budget[adap_b]["certificate"]
            # Check that the drug-filtered CONCEPT_FILTER operator emitted a citable #cert_N VERIFIED_ABSENCE
            med_abs = [
                c for c in adap_cert["operator_certificates"]
                if c["op"] == "CONCEPT_FILTER"
                and "MedicationRequest" in (c["params"].get("resource_types") or [])
                and c["verified_absence"]
            ]
            if med_abs:
                negative_med_verified_absence_emitted += 1

        for b_key in budgets_to_eval:
            b_int = adap_b if b_key == "adaptive" else int(b_key)
            packed = pack_by_int_budget[b_int]
            sel = packed["entries"]

            m1 = evidence_metrics(sel, t1["direct_entries"], t1["scope_entries"])
            row1 = {
                **m1,
                "task_id": t1["task_id"],
                "category": t1["category"],
                "subtype": t1["subtype"],
                "packed_tokens": packed["tokens"],
                "budget_ceiling": b_int,
                "packed_count": len(sel),
            }
            records_v1[b_key].append(row1)
            by_cat_v1[b_key][t1["category"]].append(row1)
            by_sub_v1[b_key][t1["subtype"]].append(row1)

            m2 = evidence_metrics(sel, t2["direct_entries"], t2["scope_entries"])
            row2 = {
                **m2,
                "task_id": t2["task_id"],
                "category": t2["category"],
                "subtype": t2["subtype"],
                "packed_tokens": packed["tokens"],
                "budget_ceiling": b_int,
                "packed_count": len(sel),
            }
            records_v2[b_key].append(row2)
            by_cat_v2[b_key][t2["category"]].append(row2)
            by_sub_v2[b_key][t2["subtype"]].append(row2)

    def _summarize_suite(rec_map, cat_map, sub_map):
        out = {}
        for b_key in budgets_to_eval:
            out[b_key] = {
                "overall": _aggregate_metrics(rec_map[b_key]),
                "by_category": {
                    cat: _aggregate_metrics(rows) for cat, rows in sorted(cat_map[b_key].items())
                },
                "by_subtype": {
                    sub: _aggregate_metrics(rows) for sub, rows in sorted(sub_map[b_key].items())
                },
            }
        return out

    summary_v1 = _summarize_suite(records_v1, by_cat_v1, by_sub_v1)
    summary_v2 = _summarize_suite(records_v2, by_cat_v2, by_sub_v2)

    sum_4k = summary_v2["4096"]["by_category"]["open_clinical_summary"]
    ep_4k_v1 = summary_v1["4096"]["by_category"]["condition_episode_join"]
    ep_8k_v1 = summary_v1["8192"]["by_category"]["condition_episode_join"]
    ep_4k_v2 = summary_v2["4096"]["by_category"]["condition_episode_join"]
    ep_8k_v2 = summary_v2["8192"]["by_category"]["condition_episode_join"]
    adap_v1 = summary_v1["adaptive"]["overall"]
    adap_v2 = summary_v2["adaptive"]["overall"]

    gates = {
        "gate_1_open_summary_4k_direct_ge_0_75_scope_ge_0_60": (
            sum_4k["direct_recall"] >= 0.75 and sum_4k["scope_recall"] >= 0.60
        ),
        "gate_2_episode_join_v2_scope_4k_ge_0_78_and_8k_ge_0_92": (
            ep_4k_v2["scope_recall"] >= 0.78 and ep_8k_v2["scope_recall"] >= 0.92
        ),
        "gate_3_overall_adaptive_under_8500_direct_ge_0_90_scope_ge_0_82_v2": (
            adap_v2["mean_packed_tokens"] <= 8500.0
            and adap_v2["mean_budget_ceiling"] <= 8500.0
            and adap_v2["direct_recall"] >= 0.90
            and adap_v2["scope_recall"] >= 0.82
        ),
        "gate_3b_overall_adaptive_under_8500_direct_ge_0_90_scope_ge_0_82_v1": (
            adap_v1["mean_packed_tokens"] <= 8500.0
            and adap_v1["mean_budget_ceiling"] <= 8500.0
            and adap_v1["direct_recall"] >= 0.90
            and adap_v1["scope_recall"] >= 0.82
        ),
        "gate_4_pointer_and_certificate_integrity_100pct": (
            budget_overflows == 0
            and cert_arithmetic_mismatches == 0
            and total_nodes_verified == sum(len(c["graph"].nodes) for c in patient_bundle_cache.values())
            and negative_med_verified_absence_emitted == negative_med_tasks_total
        ),
    }
    gates["all_milestone2_gates_passed"] = all(
        gates[k]
        for k in (
            "gate_1_open_summary_4k_direct_ge_0_75_scope_ge_0_60",
            "gate_2_episode_join_v2_scope_4k_ge_0_78_and_8k_ge_0_92",
            "gate_3_overall_adaptive_under_8500_direct_ge_0_90_scope_ge_0_82_v2",
            "gate_4_pointer_and_certificate_integrity_100pct",
        )
    )

    report = {
        "schema": "fhir-temporal-graph-milestone2-dev-gate-v1",
        "split": "development",
        "patient_count": len(dev_patients),
        "task_count": len(tasks_v1),
        "llm_spend_usd": 0.0,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "plan_execution_latency_ms": {
            "median": round(float(np.median(plan_exec_ms)), 3),
            "mean": round(float(np.mean(plan_exec_ms)), 3),
            "p95": round(float(np.percentile(plan_exec_ms, 95)), 3),
        },
        "pointer_and_certificate_audit": {
            "patients_verified": len(dev_patients),
            "projection_locators_verified": total_locators_verified,
            "graph_nodes_verified": total_nodes_verified,
            "decoded_attachments_verified": total_attachments_verified,
            "decoded_attachments_by_resource_type": dict(sorted(decoded_by_rtype.items())),
            "budget_overflows_across_1600_packs": budget_overflows,
            "certificate_arithmetic_mismatches": cert_arithmetic_mismatches,
            "negative_med_tasks_total": negative_med_tasks_total,
            "negative_med_verified_absence_emitted": negative_med_verified_absence_emitted,
        },
        "operator_invocation_counts": dict(sorted(op_usage_counts.items())),
        "key_gate_comparisons": {
            "open_clinical_summary_4096": sum_4k,
            "condition_episode_join_4096_legacy_v1": ep_4k_v1,
            "condition_episode_join_4096_corrected_v2": ep_4k_v2,
            "condition_episode_join_8192_legacy_v1": ep_8k_v1,
            "condition_episode_join_8192_corrected_v2": ep_8k_v2,
            "overall_adaptive_legacy_v1": adap_v1,
            "overall_adaptive_corrected_v2": adap_v2,
        },
        "legacy_v1_benchmark_results": summary_v1,
        "corrected_v2_benchmark_results": summary_v2,
        "gates": gates,
    }

    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Run $0 80-patient Milestone 2 dev-set gate evaluation.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()
    rep = run_milestone2_dev_gate(out_path=args.out)
    print(json.dumps({
        "gates": rep["gates"],
        "pointer_and_certificate_audit": rep["pointer_and_certificate_audit"],
        "plan_execution_latency_ms": rep["plan_execution_latency_ms"],
        "key_gate_comparisons": rep["key_gate_comparisons"],
    }, indent=2))


if __name__ == "__main__":
    main()
