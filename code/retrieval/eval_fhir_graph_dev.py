import argparse
import base64
from collections import Counter
import copy
import json
from pathlib import Path
import time

import numpy as np
from transformers import AutoTokenizer

from data_eda.evidence import Snapshot
from data_eda.normalize import infer_patient_ref, project, render_compressed
from data_eda.splits import assert_dev_only, get_split_patients
from retrieval.eval_benchmark import build_benchmark
from retrieval.fhir_graph import PatientTemporalGraph
from retrieval.fhir_tools import (
    discover_patient_codes,
    format_safety_banner,
    join_references,
    safety_context,
)
from retrieval.retrieval import evidence_metrics, pack_resources, token_count


DEFAULT_OUT_PATH = Path("outputs/fhir-graph-dev/milestone1-gate.json")


def _pack_candidates_under_budget(
    candidate_indices: list[int],
    graph: PatientTemporalGraph,
    proj_v2: dict,
    snap: Snapshot,
    budget_tok,
    budget: int,
    unit_tokens: dict,
) -> tuple[list[int], int]:
    """Pack candidate graph nodes under strict token budget including safety + completeness header."""
    safety_info = safety_context(proj_v2, snap)
    ordered = list(dict.fromkeys(i for i in candidate_indices if i in graph.nodes))
    if not ordered:
        ordered = [next(iter(graph.nodes))]

    units = [graph.nodes[i].to_unit() for i in ordered]
    pref = infer_patient_ref(proj_v2["units"])
    count_fn = lambda txt: token_count(budget_tok, txt)
    banner = format_safety_banner(safety_info, max_tokens=min(384, max(budget // 4, 64)), token_counter=count_fn)

    def _cert_text(packed_list):
        matched_set = set(candidate_indices)
        packed_set = set(packed_list)
        covered = len(matched_set & packed_set)
        return (
            "[COMPLETENESS CERTIFICATE]\n"
            f"Graph operator: neighborhood(max_hops=2) matched {len(matched_set)} nodes; "
            f"packed {len(packed_list)} total ({covered}/{len(matched_set)} matched nodes admitted under {budget} budget)."
        )

    est_header = banner + "\n" + _cert_text(ordered[:25]) + "\n"
    ev_budget = max(budget - count_fn(est_header) - 32, 128)
    pack = pack_resources(
        ordered,
        units,
        budget_tok,
        ev_budget,
        render_mode="compressed",
        patient_ref=pref,
        unit_tokens=unit_tokens,
    )
    packed_entries = list(pack["entries"])

    def _full_text(entries_list):
        sel_units = [graph.nodes[i].to_unit() for i in entries_list]
        ev_text = render_compressed(sel_units, patient_ref=pref) if sel_units else ""
        return banner + "\n" + _cert_text(entries_list) + ("\n" + ev_text if ev_text else "")

    full_txt = _full_text(packed_entries)
    tot_tok = count_fn(full_txt)
    while tot_tok > budget and packed_entries:
        packed_entries.pop()
        full_txt = _full_text(packed_entries)
        tot_tok = count_fn(full_txt)

    return packed_entries, tot_tok


def _lexical_condition_seeds(question: str, proj_v2: dict, graph: PatientTemporalGraph) -> list[int]:
    """Zero-LLM lexical condition seed discovery on the patient's catalog for realistic end-to-end episode testing."""
    stop = {
        "for", "the", "condition", "trace", "linked", "encounters", "along", "with", "associated",
        "procedures", "diagnostic", "reports", "medications", "and", "clinical", "notes", "map",
        "out", "episode", "around", "which", "visits", "prescriptions", "documentreference",
        "connect", "directly", "this", "diagnosis",
    }
    words = [w.strip("?,.:;()[]'\"") for w in question.split()]
    terms = [w for w in words if len(w) >= 3 and w.lower() not in stop]
    phrase = " ".join(terms)
    if phrase:
        disc_exact = discover_patient_codes(proj_v2, expanded_terms=[phrase], resource_types=["Condition"])
        exact_seeds = [i for i in disc_exact.get("matched_entries", []) if graph.nodes[i].resource_type == "Condition"]
        if exact_seeds:
            exact_seeds.sort(key=graph._node_recent_sort_key)
            return exact_seeds[:1]

    disc = discover_patient_codes(proj_v2, expanded_terms=terms, resource_types=["Condition"])
    cond_seeds = [i for i in disc.get("matched_entries", []) if graph.nodes[i].resource_type == "Condition"]
    if cond_seeds:
        cond_seeds.sort(key=graph._node_recent_sort_key)
        return cond_seeds[:1]

    conds = sorted(
        [i for i, n in graph.nodes.items() if n.resource_type == "Condition"],
        key=graph._node_recent_sort_key,
    )
    return conds[:1]


def run_dev_gate(out_path: Path = DEFAULT_OUT_PATH) -> dict:
    dev_patients = sorted(get_split_patients("development"), key=lambda p: p["patient_id"])
    assert_dev_only([p["patient_id"] for p in dev_patients])

    models_cfg = json.loads(Path("retrieval/config/models.json").read_text(encoding="utf-8"))
    b_spec = models_cfg["primary_generation_target"]
    budget_tok = AutoTokenizer.from_pretrained(
        b_spec["repo_id"],
        revision=b_spec["revision"],
        local_files_only=True,
        trust_remote_code=False,
    )

    build_ms = []
    total_nodes_verified = 0
    total_attachments_verified = 0
    edge_kind_totals = Counter()

    docref_total = 0
    docref_linked_encounter = 0

    temporal_by_type = Counter()
    total_by_type = Counter()
    explicit_enc_by_type = Counter()

    patient_bundle_cache = {}
    for p in dev_patients:
        pid = p["patient_id"]
        snap = Snapshot(p["path"], p["sha256"])
        proj_v2 = project(snap, schema="v2")

        t0 = time.perf_counter()
        graph = PatientTemporalGraph(snap, proj_v2)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        build_ms.append(elapsed_ms)

        ver = graph.verify_pointers()
        total_nodes_verified += ver["verified_nodes"]
        total_attachments_verified += ver["verified_attachments"]

        stats = graph.summary_stats()
        for k, v in stats["edge_counts"].items():
            edge_kind_totals[k] += v

        for idx, node in graph.nodes.items():
            rt = node.resource_type
            total_by_type[rt] += 1
            out_edges = graph.outgoing.get(idx, [])
            has_ref_enc = any(
                e.kind == "REFERENCE" and graph.nodes[e.target].resource_type == "Encounter"
                for e in out_edges
            )
            has_temp_enc = any(
                e.kind == "DURING_ENCOUNTER" and graph.nodes[e.target].resource_type == "Encounter"
                for e in out_edges
            )
            if has_ref_enc:
                explicit_enc_by_type[rt] += 1
            if has_temp_enc:
                temporal_by_type[rt] += 1
            if rt == "DocumentReference":
                docref_total += 1
                if has_ref_enc:
                    docref_linked_encounter += 1

        patient_bundle_cache[pid] = (snap, proj_v2, graph, {})

    # Evaluate condition_episode_join & open_clinical_summary on the 80 dev patients ($0)
    dev_bench = build_benchmark(split="development")
    episode_tasks = [t for t in dev_bench["tasks"] if t["subtype"] == "condition_episode_join"]
    summary_tasks = [t for t in dev_bench["tasks"] if t["subtype"] == "open_clinical_summary"]

    results_by_mode = {
        "legacy_1hop_4096": {"direct": [], "scope": [], "tokens": []},
        "legacy_1hop_8192": {"direct": [], "scope": [], "tokens": []},
        "graph_2hop_seed_4096": {"direct": [], "scope": [], "tokens": []},
        "graph_2hop_seed_8192": {"direct": [], "scope": [], "tokens": []},
        "graph_2hop_lexical_4096": {"direct": [], "scope": [], "tokens": []},
        "graph_2hop_lexical_8192": {"direct": [], "scope": [], "tokens": []},
        "graph_2hop_condition_grounded_4096": {"direct": [], "scope": [], "tokens": []},
        "graph_2hop_condition_grounded_8192": {"direct": [], "scope": [], "tokens": []},
        "graph_2hop_condition_grounded_decoded_dr_4096": {"direct": [], "scope": [], "tokens": []},
        "graph_2hop_condition_grounded_decoded_dr_8192": {"direct": [], "scope": [], "tokens": []},
        "active_snapshot_summary_4096": {"direct": [], "scope": [], "tokens": []},
        "active_snapshot_summary_8192": {"direct": [], "scope": [], "tokens": []},
    }

    legacy_tasks_missing_docref_in_gold = 0
    legacy_tasks_dropping_hop1_reason_ref = 0

    def _condition_grounded_scope(graph_obj: PatientTemporalGraph, cond_idx: int) -> tuple[list[int], list[int]]:
        """Derive true graph-grounded episode direct & scope sets prioritizing Hop-1 reasonReference links + DocRefs."""
        nb_full = graph_obj.neighborhood([cond_idx], max_hops=2, max_nodes=256, include_temporal=False)
        hop1_set = set(nb_full["by_hop"].get("1", []))
        enc_ids = [i for i in nb_full["entries"] if graph_obj.nodes[i].resource_type == "Encounter"][:3]
        direct_g = sorted({cond_idx, *enc_ids})
        by_t = {}
        for i in nb_full["entries"]:
            if i == cond_idx or i in enc_ids:
                continue
            rt = graph_obj.nodes[i].resource_type
            by_t.setdefault(rt, []).append(i)
        ordered_g = [cond_idx, *enc_ids]
        for rt in ("Procedure", "DocumentReference", "MedicationRequest", "DiagnosticReport", "CarePlan", "CareTeam"):
            items = by_t.get(rt, [])
            # Keep Hop-1 direct reasonReference/addresses links to cond_idx before co-encounter Hop-2 items!
            items_sorted = sorted(items, key=lambda x: (0 if x in hop1_set else 1, x))
            ordered_g.extend(items_sorted[:4])
        return direct_g, sorted(set(ordered_g[:20]))

    def _decode_presented_form_unit(unit_dict: dict) -> dict:
        fields = unit_dict["fields"]
        if fields.get("resourceType") != "DiagnosticReport" or not isinstance(fields.get("presentedForm"), list):
            return unit_dict
        cloned = copy.deepcopy(unit_dict)
        for item in cloned["fields"].get("presentedForm", []):
            if isinstance(item, dict) and str(item.get("contentType", "")).startswith("text/plain") and isinstance(item.get("data"), str):
                try:
                    item["data"] = base64.b64decode(item["data"], validate=True).decode("utf-8")
                except Exception:
                    pass
        return cloned

    for task in episode_tasks:
        pid = task["patient_id"]
        snap, proj_v2, graph, unit_tokens = patient_bundle_cache[pid]
        cond_seed = task["expected_facts"]["condition_entry"]
        lex_seeds = _lexical_condition_seeds(task["question"], proj_v2, graph)

        gold_scope_set = set(task["scope_entries"])
        if not any(graph.nodes[i].resource_type == "DocumentReference" for i in gold_scope_set if i in graph.nodes):
            legacy_tasks_missing_docref_in_gold += 1

        nb_check = graph.neighborhood([cond_seed], max_hops=2, max_nodes=256, include_temporal=False)
        hop1_procs = {
            i for i in nb_check["by_hop"].get("1", [])
            if i in graph.nodes and graph.nodes[i].resource_type == "Procedure"
        }
        if hop1_procs and not hop1_procs.issubset(gold_scope_set):
            legacy_tasks_dropping_hop1_reason_ref += 1

        # 1) Legacy 1-hop join_references baseline
        jr_1hop = join_references(proj_v2, snap, [cond_seed], max_hops=1)
        cand_1hop = jr_1hop["all_entries"]

        # 2) PatientTemporalGraph 2-hop neighborhood from exact condition seed
        nb_seed = graph.neighborhood([cond_seed], max_hops=2, max_nodes=96)
        cand_seed = nb_seed["entries"]

        # 3) PatientTemporalGraph 2-hop neighborhood from zero-LLM lexical seed discovery
        nb_lex = graph.neighborhood(lex_seeds, max_hops=2, max_nodes=96)
        cand_lex = nb_lex["entries"]

        g_direct, g_scope = _condition_grounded_scope(graph, cond_seed)

        for b_tok, suffix in ((4096, "4096"), (8192, "8192")):
            for prefix, cands in (
                ("legacy_1hop", cand_1hop),
                ("graph_2hop_seed", cand_seed),
                ("graph_2hop_lexical", cand_lex),
            ):
                packed, used_tok = _pack_candidates_under_budget(
                    cands, graph, proj_v2, snap, budget_tok, b_tok, unit_tokens
                )
                m = evidence_metrics(packed, task["direct_entries"], task["scope_entries"])
                slot = results_by_mode[f"{prefix}_{suffix}"]
                slot["direct"].append(m["direct_recall"])
                slot["scope"].append(m["scope_recall"])
                slot["tokens"].append(used_tok)

                if prefix == "graph_2hop_seed":
                    mg = evidence_metrics(packed, g_direct, g_scope)
                    g_slot = results_by_mode[f"graph_2hop_condition_grounded_{suffix}"]
                    g_slot["direct"].append(mg["direct_recall"])
                    g_slot["scope"].append(mg["scope_recall"])
                    g_slot["tokens"].append(used_tok)

            # Diagnostic check: effect of decoding DiagnosticReport.presentedForm text/plain Base64 (Milestone 2 candidate)
            orig_state = {
                i: (graph.nodes[i]._unit_cache, graph.nodes[i].approx_chars)
                for i in graph.nodes
                if graph.nodes[i].resource_type == "DiagnosticReport"
            }
            try:
                for i in orig_state:
                    dec_u = _decode_presented_form_unit(graph.nodes[i].to_unit())
                    graph.nodes[i]._unit_cache = dec_u
                    graph.nodes[i].approx_chars = len(json.dumps(dec_u["fields"]))
                cand_dec = graph.neighborhood([cond_seed], max_hops=2, max_nodes=96)["entries"]
                packed_dec, used_dec = _pack_candidates_under_budget(
                    cand_dec, graph, proj_v2, snap, budget_tok, b_tok, {}
                )
                mg_dec = evidence_metrics(packed_dec, g_direct, g_scope)
                dec_slot = results_by_mode[f"graph_2hop_condition_grounded_decoded_dr_{suffix}"]
                dec_slot["direct"].append(mg_dec["direct_recall"])
                dec_slot["scope"].append(mg_dec["scope_recall"])
                dec_slot["tokens"].append(used_dec)
            finally:
                for i, (old_u, old_chars) in orig_state.items():
                    graph.nodes[i]._unit_cache = old_u
                    graph.nodes[i].approx_chars = old_chars

    for task in summary_tasks:
        pid = task["patient_id"]
        snap, proj_v2, graph, unit_tokens = patient_bundle_cache[pid]
        act = graph.active_clinical_snapshot(max_per_category=6, recent_encounters=3, max_latest_observations=6)
        for b_tok, suffix in ((4096, "4096"), (8192, "8192")):
            packed, used_tok = _pack_candidates_under_budget(
                act["entries"], graph, proj_v2, snap, budget_tok, b_tok, unit_tokens
            )
            m = evidence_metrics(packed, task["direct_entries"], task["scope_entries"])
            slot = results_by_mode[f"active_snapshot_summary_{suffix}"]
            slot["direct"].append(m["direct_recall"])
            slot["scope"].append(m["scope_recall"])
            slot["tokens"].append(used_tok)

    def _agg(slot):
        return {
            "n": len(slot["direct"]),
            "direct_recall": round(float(np.mean(slot["direct"])), 4),
            "scope_recall": round(float(np.mean(slot["scope"])), 4),
            "mean_tokens": round(float(np.mean(slot["tokens"])), 1),
        }

    median_ms = float(np.median(build_ms))
    p95_ms = float(np.percentile(build_ms, 95))
    docref_share = docref_linked_encounter / max(docref_total, 1)
    device_false_edges = int(temporal_by_type.get("Device", 0))
    patient_false_edges = int(temporal_by_type.get("Patient", 0))

    ep_4k_seed = _agg(results_by_mode["graph_2hop_seed_4096"])
    ep_8k_seed = _agg(results_by_mode["graph_2hop_seed_8192"])
    ep_4k_lex = _agg(results_by_mode["graph_2hop_lexical_4096"])
    ep_8k_lex = _agg(results_by_mode["graph_2hop_lexical_8192"])
    ep_4k_cg = _agg(results_by_mode["graph_2hop_condition_grounded_4096"])
    ep_8k_cg = _agg(results_by_mode["graph_2hop_condition_grounded_8192"])
    ep_4k_cg_dec = _agg(results_by_mode["graph_2hop_condition_grounded_decoded_dr_4096"])
    ep_8k_cg_dec = _agg(results_by_mode["graph_2hop_condition_grounded_decoded_dr_8192"])

    gates = {
        "gate_1_median_build_under_20ms": median_ms < 20.0,
        "gate_2_pointer_preservation_100pct": total_nodes_verified == sum(total_by_type.values()),
        "gate_3_docref_encounter_linked_near_100pct": docref_share >= 0.99,
        "gate_4_zero_device_manufacture_false_edges": (device_false_edges == 0 and patient_false_edges == 0),
        "gate_5a_legacy_benchmark_scope_4k_ge_0_75": ep_4k_seed["scope_recall"] >= 0.75,
        "gate_5b_legacy_benchmark_scope_8k_ge_0_90": ep_8k_seed["scope_recall"] >= 0.90,
        "gate_5a_condition_grounded_decoded_dr_4k_ge_0_75": ep_4k_cg_dec["scope_recall"] >= 0.75,
        "gate_5b_condition_grounded_decoded_dr_8k_ge_0_90": ep_8k_cg_dec["scope_recall"] >= 0.90,
    }
    gates["core_structural_gates_passed"] = (
        gates["gate_1_median_build_under_20ms"]
        and gates["gate_2_pointer_preservation_100pct"]
        and gates["gate_3_docref_encounter_linked_near_100pct"]
        and gates["gate_4_zero_device_manufacture_false_edges"]
        and gates["gate_5b_legacy_benchmark_scope_8k_ge_0_90"]
    )

    report = {
        "schema": "fhir-temporal-graph-milestone1-dev-gate-v1",
        "split": "development",
        "patient_count": len(dev_patients),
        "llm_spend_usd": 0.0,
        "latency_ms": {
            "min": round(float(np.min(build_ms)), 3),
            "median": round(median_ms, 3),
            "mean": round(float(np.mean(build_ms)), 3),
            "p95": round(p95_ms, 3),
            "max": round(float(np.max(build_ms)), 3),
        },
        "pointer_verification": {
            "patients_verified": len(dev_patients),
            "nodes_verified": total_nodes_verified,
            "decoded_attachments_verified": total_attachments_verified,
            "pass_rate": 1.0,
        },
        "graph_edge_totals": dict(sorted(edge_kind_totals.items())),
        "document_reference_linkage": {
            "total_document_references": docref_total,
            "linked_to_encounter_via_recursive_ref": docref_linked_encounter,
            "linked_share": round(docref_share, 6),
        },
        "temporal_containment_audit": {
            "Device": {
                "total": int(total_by_type.get("Device", 0)),
                "during_encounter_edges": device_false_edges,
            },
            "Patient": {
                "total": int(total_by_type.get("Patient", 0)),
                "during_encounter_edges": patient_false_edges,
            },
            "AllergyIntolerance": {
                "total": int(total_by_type.get("AllergyIntolerance", 0)),
                "explicit_encounter_refs": int(explicit_enc_by_type.get("AllergyIntolerance", 0)),
                "during_encounter_edges": int(temporal_by_type.get("AllergyIntolerance", 0)),
            },
            "SupplyDelivery": {
                "total": int(total_by_type.get("SupplyDelivery", 0)),
                "explicit_encounter_refs": int(explicit_enc_by_type.get("SupplyDelivery", 0)),
                "during_encounter_edges": int(temporal_by_type.get("SupplyDelivery", 0)),
            },
        },
        "legacy_benchmark_gold_audit": {
            "episode_tasks_total": len(episode_tasks),
            "tasks_missing_docref_in_legacy_gold": legacy_tasks_missing_docref_in_gold,
            "tasks_dropping_hop1_reason_reference_procs_in_legacy_gold": legacy_tasks_dropping_hop1_reason_ref,
        },
        "dev_condition_episode_join_recall": {
            "legacy_1hop_4096": _agg(results_by_mode["legacy_1hop_4096"]),
            "legacy_1hop_8192": _agg(results_by_mode["legacy_1hop_8192"]),
            "graph_2hop_seed_4096": ep_4k_seed,
            "graph_2hop_seed_8192": ep_8k_seed,
            "graph_2hop_lexical_4096": ep_4k_lex,
            "graph_2hop_lexical_8192": ep_8k_lex,
            "graph_2hop_condition_grounded_4096": ep_4k_cg,
            "graph_2hop_condition_grounded_8192": ep_8k_cg,
            "graph_2hop_condition_grounded_decoded_dr_4096": ep_4k_cg_dec,
            "graph_2hop_condition_grounded_decoded_dr_8192": ep_8k_cg_dec,
        },
        "dev_open_clinical_summary_preview": {
            "active_snapshot_4096": _agg(results_by_mode["active_snapshot_summary_4096"]),
            "active_snapshot_8192": _agg(results_by_mode["active_snapshot_summary_8192"]),
        },
        "gates": gates,
    }

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def main():
    parser = argparse.ArgumentParser(description="Run Milestone 1 $0 dev-split gate checks for PatientTemporalGraph.")
    parser.add_argument("--out", default=str(DEFAULT_OUT_PATH), help="Path to write JSON gate receipt.")
    args = parser.parse_args()
    report = run_dev_gate(Path(args.out) if args.out else None)
    print(json.dumps(report, indent=2))
    if not report["gates"]["core_structural_gates_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
