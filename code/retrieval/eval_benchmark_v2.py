import argparse
import json
from pathlib import Path

from data_eda.evidence import Snapshot
from data_eda.normalize import project
from data_eda.splits import assert_dev_only, get_split_patients
from retrieval.eval_benchmark import (
    _build_episode_join_task,
    _build_medication_allergy_task,
    _build_open_summary_task,
    _build_temporal_task,
    _build_unindexed_or_rare_task,
    summarize_benchmark,
)
from retrieval.fhir_graph import PatientTemporalGraph


def _build_episode_join_task_v2(pid: str, p_idx: int, proj_v2: dict, snap: Snapshot, graph: PatientTemporalGraph) -> dict:
    """Build v2 condition_episode_join task on the exact same episode question while fixing DocumentReference inclusion & Hop-1 reasonReference priority."""
    legacy = _build_episode_join_task(pid, p_idx, proj_v2, snap)
    cond_idx = legacy["expected_facts"]["condition_entry"]
    cond_short = legacy["expected_facts"]["condition_display"]
    units = proj_v2["units"]
    by_idx = {u["entry_index"]: u for u in units}

    nb = graph.neighborhood([cond_idx], max_hops=2, max_nodes=256, include_temporal=False)
    hop1_set = set(nb["by_hop"].get("1", []))
    joined = [i for i in nb["entries"] if i != cond_idx and i in by_idx]
    by_type = {}
    for idx in joined:
        rt = by_idx[idx]["fields"]["resourceType"]
        by_type.setdefault(rt, []).append(idx)

    enc_candidates = sorted(
        by_type.get("Encounter", []),
        key=lambda i: (0 if i in hop1_set else 1, i),
    )
    enc_ids = enc_candidates[:3]
    direct = sorted({cond_idx, *enc_ids})

    ordered_scope = [cond_idx, *enc_ids]
    for rt in ("Procedure", "DocumentReference", "MedicationRequest", "DiagnosticReport", "CarePlan", "CareTeam"):
        items = by_type.get(rt, [])
        # Prioritize Hop-1 explicit reasonReference / addresses links to cond_idx before Hop-2 co-encounter items
        items_sorted = sorted(items, key=lambda i: (0 if i in hop1_set else 1, i))
        ordered_scope.extend(items_sorted[:4])

    scope = sorted(set(ordered_scope[:20]))
    target_types = sorted({by_idx[i]["fields"]["resourceType"] for i in scope if i in by_idx})

    return {
        "task_id": legacy["task_id"],
        "patient_id": pid,
        "category": "condition_episode_join",
        "subtype": "condition_episode_join",
        "query_family": "condition_episode_join",
        "target_resource_types": target_types,
        "question": legacy["question"],
        "direct_entries": direct,
        "scope_entries": scope,
        "expected_facts": {
            "condition_display": cond_short,
            "condition_entry": cond_idx,
            "linked_type_counts": {k: len(v) for k, v in sorted(by_type.items())},
        },
    }


def build_benchmark_v2(split: str = "development", seed: int = 2026) -> dict:
    """Build v2 5-task-per-patient benchmark preserving legacy tasks on 4 families and fixing v2 episode gold."""
    if split not in {"development", "evaluation"}:
        raise ValueError(f"Unsupported split: {split}")
    patients = sorted(get_split_patients(split), key=lambda p: p["patient_id"])
    if split == "development":
        assert_dev_only([p["patient_id"] for p in patients])

    tasks = []
    for p_idx, p in enumerate(patients):
        pid = p["patient_id"]
        snap = Snapshot(p["path"], p["sha256"])
        proj_v2 = project(snap, schema="v2")
        graph = PatientTemporalGraph(snap, proj_v2)
        raw_lower = Path(p["path"]).read_text(encoding="utf-8").lower()
        patient_entry_idx = next(
            (u["entry_index"] for u in proj_v2["units"] if u["fields"].get("resourceType") == "Patient"),
            None,
        )
        allergy_entries = sorted(
            u["entry_index"] for u in proj_v2["units"] if u["fields"].get("resourceType") == "AllergyIntolerance"
        )
        tasks.append(_build_temporal_task(pid, p_idx, proj_v2, snap))
        tasks.append(_build_medication_allergy_task(pid, p_idx, proj_v2, snap, raw_lower, patient_entry_idx, allergy_entries))
        tasks.append(_build_episode_join_task_v2(pid, p_idx, proj_v2, snap, graph))
        tasks.append(_build_open_summary_task(pid, p_idx, proj_v2, patient_entry_idx, allergy_entries))
        tasks.append(_build_unindexed_or_rare_task(pid, p_idx, proj_v2, snap, patient_entry_idx))

    return {
        "schema": "seminar6-eval-benchmark-v2",
        "split": split,
        "seed": int(seed),
        "patient_count": len(patients),
        "task_count": len(tasks),
        "patients": patients,
        "tasks": tasks,
    }


def main():
    parser = argparse.ArgumentParser(description="Build & summarize v2 multi-family clinical benchmark.")
    parser.add_argument("--split", default="development", choices=["development", "evaluation"])
    args = parser.parse_args()
    bench = build_benchmark_v2(split=args.split)
    print(json.dumps(summarize_benchmark(bench), indent=2))


if __name__ == "__main__":
    main()
