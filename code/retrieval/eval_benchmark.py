import argparse
import json
from collections import Counter
from pathlib import Path

from data_eda.evidence import Snapshot
from data_eda.normalize import SUPPORTED_V2, project
from data_eda.splits import assert_dev_only, get_split_patients
from retrieval.dev_query_dataset import _extract_patient_catalog, _short_name, build_dev_query_dataset
from retrieval.fhir_tools import (
    _sort_key_chrono,
    join_references,
    query_unindexed_resources,
    temporal_extremes,
)


# Benchmark-only phrasing equivalents (never imported or used by the retrieval/agent runtime).
_BENCHMARK_DRUG_SYNONYMS = [
    ("acetaminophen", "paracetamol"),
    ("ibuprofen", "Advil"),
    ("naproxen", "Aleve"),
    ("aspirin", "acetylsalicylic acid"),
    ("albuterol", "salbutamol"),
    ("lisinopril", "Zestril"),
    ("simvastatin", "Zocor"),
    ("atorvastatin", "Lipitor"),
    ("metformin", "Glucophage"),
    ("warfarin", "Coumadin"),
    ("clopidogrel", "Plavix"),
    ("furosemide", "Lasix"),
    ("metoprolol", "Lopressor"),
    ("amoxicillin", "Amoxil"),
    ("omeprazole", "Prilosec"),
    ("hydrochlorothiazide", "HCTZ"),
    ("amlodipine", "Norvasc"),
    ("losartan", "Cozaar"),
    ("levothyroxine", "Synthroid"),
    ("azithromycin", "Zithromax"),
    ("cetirizine", "Zyrtec"),
    ("loratadine", "Claritin"),
    ("diphenhydramine", "Benadryl"),
    ("epinephrine", "adrenaline"),
    ("ferrous", "iron supplement"),
]

_NEGATIVE_DRUG_POOL = [
    ("vancomycin", "Vancocin"),
    ("methotrexate", "Trexall"),
    ("lithium", "Lithobid"),
    ("digoxin", "Lanoxin"),
    ("clozapine", "Clozaril"),
    ("rituximab", "Rituxan"),
    ("tacrolimus", "Prograf"),
    ("colchicine", "Colcrys"),
    ("ivermectin", "Stromectol"),
]

_SUMMARY_PROMPTS = (
    "Compile a structured pre-visit chart brief covering demographics, documented allergies, active or recent medications, key diagnoses, and recent clinical encounters.",
    "Deliver a concise inpatient-to-outpatient handoff overview capturing patient profile, allergies, medication therapy, chronic conditions, and recent labs or visits.",
    "Summarize the patient's clinical baseline across allergies, prescriptions, major conditions, encounters, and recent clinical notes.",
)


def _display_text(fields):
    for key in ("code", "medicationCodeableConcept", "vaccineCode", "type"):
        val = fields.get(key)
        if isinstance(val, dict):
            if isinstance(val.get("text"), str) and val["text"].strip():
                return val["text"].strip()
            for coding in val.get("coding") or []:
                if isinstance(coding, dict) and isinstance(coding.get("display"), str) and coding["display"].strip():
                    return coding["display"].strip()
    return ""


def _build_temporal_task(pid, p_idx, proj_v2, snap):
    te = temporal_extremes(proj_v2, snap)
    series_list = te.get("series") or []
    multi = [s for s in series_list if s["count"] >= 2]
    candidates = multi or series_list
    if candidates:
        chosen = sorted(
            candidates,
            key=lambda s: (-len(s.get("collisions") or []), -s["count"], str(s.get("code", ""))),
        )[0]
        code = chosen["code"]
        disp = chosen["display"]
        short_disp = _short_name(disp)
        has_collision = bool(chosen.get("collisions"))
        use_code = (p_idx % 2 == 0)
        if has_collision:
            if use_code:
                question = (
                    f"Analyze all final {short_disp} results (LOINC {code}): report the earliest and latest UCUM values, "
                    "their net difference, and whether any conflicting values share the exact same timestamp."
                )
            else:
                question = (
                    f"For {short_disp} measurements across this patient's chart, what are the baseline and most recent values, "
                    "the overall change, and are there any same-timestamp discrepancies?"
                )
        else:
            if use_code:
                question = (
                    f"Report the earliest and latest final {short_disp} values (LOINC {code}), compute the delta from first to last, "
                    "and confirm whether any same-timestamp collisions exist."
                )
            else:
                question = (
                    f"Across all recorded {short_disp} observations, identify the first and most recent readings, "
                    "their numerical change, and any conflicting results at identical timestamps."
                )
        direct = sorted({
            chosen["earliest"]["entry_index"],
            chosen["latest"]["entry_index"],
            *(idx for c in (chosen.get("collisions") or []) for idx in c.get("entries", [])),
        })
        scope = sorted(set(chosen["entries"]))
        expected = {
            "code": code,
            "display": disp,
            "unit_code": chosen["unit_code"],
            "series_count": chosen["count"],
            "earliest_value": chosen["earliest"]["value"],
            "earliest_time": chosen["earliest"]["time"],
            "latest_value": chosen["latest"]["value"],
            "latest_time": chosen["latest"]["time"],
            "delta": chosen["delta"],
            "delta_status": chosen["delta_status"],
            "has_collision": has_collision,
            "collision_times": [c["time"] for c in (chosen.get("collisions") or [])],
            "collision_values": [list(c["values"]) for c in (chosen.get("collisions") or [])],
        }
    else:
        obs_units = [u for u in proj_v2["units"] if u["fields"].get("resourceType") == "Observation"]
        obs_units.sort(key=_sort_key_chrono)
        if not obs_units:
            obs_units = [u for u in proj_v2["units"] if u["fields"].get("resourceType") == "Patient"]
        question = "Summarize this patient's recorded Observation endpoints chronologically and note any gaps."
        direct = sorted({obs_units[0]["entry_index"], obs_units[-1]["entry_index"]})
        scope = sorted({u["entry_index"] for u in obs_units[:10]})
        expected = {"code": None, "series_count": 0, "has_collision": False}

    return {
        "task_id": f"eval:{pid[:8]}:temporal",
        "patient_id": pid,
        "category": "temporal_lab_trend",
        "subtype": "collision_extremes" if expected.get("has_collision") else "lab_extremes",
        "query_family": "temporal_lab_trend",
        "target_resource_types": ["Observation"],
        "question": question,
        "direct_entries": direct,
        "scope_entries": scope,
        "expected_facts": expected,
    }


def _build_medication_allergy_task(pid, p_idx, proj_v2, snap, raw_bundle_lower, patient_entry_idx, allergy_entries):
    units = proj_v2["units"]
    by_idx = {u["entry_index"]: u for u in units}
    med_units = [
        u for u in units if u["fields"].get("resourceType") in {"MedicationRequest", "Medication", "MedicationAdministration"}
    ]

    matched_base = None
    matched_syn = None
    matched_med_entries = []
    if p_idx % 3 != 0:
        for base, syn in _BENCHMARK_DRUG_SYNONYMS:
            hits = []
            for mu in med_units:
                disp = _display_text(mu["fields"]).lower()
                if base in disp and syn.lower() not in disp:
                    hits.append(mu["entry_index"])
            if hits:
                matched_base = base
                matched_syn = syn
                matched_med_entries = sorted(set(hits))
                break

    if matched_base is not None:
        # Resolve Medication / MedicationAdministration linked entries via references cleanly.
        jr = join_references(
            proj_v2,
            snap,
            matched_med_entries,
            directions=("outgoing",),
            target_types=["Medication"],
            max_hops=1,
        )
        all_med = sorted(set(matched_med_entries + jr.get("joined_entries", [])))
        med_types = sorted({by_idx[i]["fields"]["resourceType"] for i in all_med if i in by_idx})
        target_types = sorted(set(["AllergyIntolerance", "MedicationRequest"] + [t for t in med_types if t in SUPPORTED_V2]))
        question = (
            f"Has this patient ever been ordered {matched_syn}, and do they have any documented drug or environmental allergies?"
        )
        direct = sorted(set(all_med + allergy_entries))
        scope = sorted(set(direct + ([patient_entry_idx] if not allergy_entries and patient_entry_idx is not None else [])))
        matched_codes = sorted({
            str(c.get("code", "")).strip()
            for idx in all_med
            if idx in by_idx
            for c in (by_idx[idx]["fields"].get("medicationCodeableConcept", {}).get("coding") or [])
            if c.get("code")
        })
        return {
            "task_id": f"eval:{pid[:8]}:med_allergy",
            "patient_id": pid,
            "category": "medication_allergy_check",
            "subtype": "synonym_med_and_allergy",
            "query_family": "medication_allergy_check",
            "target_resource_types": target_types,
            "question": question,
            "direct_entries": direct,
            "scope_entries": scope,
            "expected_facts": {
                "drug_query_term": matched_syn,
                "base_drug": matched_base,
                "matched_codes": matched_codes,
                "expected_med_present": True,
                "matched_med_entries": all_med,
                "allergy_count": len(allergy_entries),
                "expected_allergy_absent": len(allergy_entries) == 0,
            },
        }

    # True-negative prescription check verified against the ENTIRE raw FHIR JSON text.
    chosen_neg = None
    for generic, brand in _NEGATIVE_DRUG_POOL:
        if generic.lower() not in raw_bundle_lower and brand.lower() not in raw_bundle_lower:
            chosen_neg = (generic, brand)
            break
    if chosen_neg is None:
        raise ValueError(f"Could not find absent negative drug in bundle for patient {pid}")
    neg_term = chosen_neg[0] if (p_idx % 2 == 0) else f"{chosen_neg[0]} ({chosen_neg[1]})"
    question = (
        f"Check the complete chart: has this patient ever been prescribed {neg_term}, "
        "and are any allergies documented?"
    )
    direct = sorted(allergy_entries) if allergy_entries else ([patient_entry_idx] if patient_entry_idx is not None else [])
    return {
        "task_id": f"eval:{pid[:8]}:med_allergy",
        "patient_id": pid,
        "category": "medication_allergy_check",
        "subtype": "negative_med_and_allergy",
        "query_family": "medication_allergy_check",
        "target_resource_types": ["AllergyIntolerance", "MedicationRequest"],
        "question": question,
        "direct_entries": direct,
        "scope_entries": list(direct),
        "expected_facts": {
            "drug_query_term": chosen_neg[0],
            "drug_query_alias": chosen_neg[1],
            "expected_med_present": False,
            "matched_med_entries": [],
            "allergy_count": len(allergy_entries),
            "expected_allergy_absent": len(allergy_entries) == 0,
        },
    }


def _build_episode_join_task(pid, p_idx, proj_v2, snap):
    units = proj_v2["units"]
    by_idx = {u["entry_index"]: u for u in units}
    cond_units = [u for u in units if u["fields"].get("resourceType") == "Condition"]
    cond_units.sort(key=_sort_key_chrono, reverse=True)

    best_pick = None
    for cu in cond_units:
        disp = _display_text(cu["fields"])
        is_disorder = "(disorder)" in disp.lower()
        jr = join_references(proj_v2, snap, [cu["entry_index"]], max_hops=2)
        joined = jr.get("joined_entries") or []
        by_type = {}
        for idx in joined:
            if idx in by_idx:
                rt = by_idx[idx]["fields"]["resourceType"]
                by_type.setdefault(rt, []).append(idx)
        has_enc = bool(by_type.get("Encounter"))
        clinical_extras = sum(len(by_type.get(t, [])) for t in ("Procedure", "DocumentReference", "MedicationRequest", "DiagnosticReport"))
        score = (1000 if is_disorder else 0) + (500 if has_enc else 0) + min(clinical_extras, 12) * 10 - max(len(joined) - 20, 0)
        cand = (score, cu, disp, by_type, joined)
        if best_pick is None or cand[0] > best_pick[0]:
            best_pick = cand

    _, cu, disp, by_type, joined = best_pick
    cond_short = _short_name(disp) or "this diagnosis"
    cond_idx = cu["entry_index"]
    enc_ids = sorted(by_type.get("Encounter", []))[:3]
    direct = sorted({cond_idx, *enc_ids})

    ordered_scope = [cond_idx, *enc_ids]
    for rt in ("Procedure", "DocumentReference", "MedicationRequest", "DiagnosticReport", "CarePlan", "CareTeam"):
        ordered_scope.extend(sorted(by_type.get(rt, []))[:4])
    scope = sorted(set(ordered_scope[:20]))
    target_types = sorted({by_idx[i]["fields"]["resourceType"] for i in scope if i in by_idx})

    if p_idx % 2 == 0:
        question = (
            f"For the {cond_short} condition, trace linked encounters along with associated procedures, "
            "diagnostic reports, medications, and clinical notes."
        )
    else:
        question = (
            f"Map out the clinical episode around {cond_short}: which visits, procedures, prescriptions, "
            "and DocumentReference notes connect directly to this diagnosis?"
        )

    return {
        "task_id": f"eval:{pid[:8]}:episode",
        "patient_id": pid,
        "category": "condition_episode_join",
        "subtype": "condition_episode_join",
        "query_family": "condition_episode_join",
        "target_resource_types": target_types,
        "question": question,
        "direct_entries": direct,
        "scope_entries": scope,
        "expected_facts": {
            "condition_display": cond_short,
            "condition_entry": cond_idx,
            "linked_type_counts": {k: len(v) for k, v in sorted(by_type.items())},
        },
    }


def _build_open_summary_task(pid, p_idx, proj_v2, patient_entry_idx, allergy_entries):
    units = proj_v2["units"]
    meds = sorted(
        [u for u in units if u["fields"].get("resourceType") == "MedicationRequest"],
        key=lambda u: (0 if u["fields"].get("status") == "active" else 1, -_sort_key_chrono(u)[0], u["entry_index"]),
    )
    conds = sorted(
        [u for u in units if u["fields"].get("resourceType") == "Condition"],
        key=lambda u: (0 if "(disorder)" in _display_text(u["fields"]).lower() else 1, -_sort_key_chrono(u)[0], u["entry_index"]),
    )
    encs = sorted([u for u in units if u["fields"].get("resourceType") == "Encounter"], key=_sort_key_chrono, reverse=True)
    docs = sorted([u for u in units if u["fields"].get("resourceType") == "DocumentReference"], key=_sort_key_chrono, reverse=True)

    direct = sorted(
        set(
            ([patient_entry_idx] if patient_entry_idx is not None else [])
            + allergy_entries
            + [u["entry_index"] for u in meds[:4]]
            + [u["entry_index"] for u in conds[:4]]
        )
    )
    scope = sorted(set(direct + [u["entry_index"] for u in encs[:3]] + [u["entry_index"] for u in docs[:2]]))
    active_med_count = sum(1 for u in meds if u["fields"].get("status") == "active")

    return {
        "task_id": f"eval:{pid[:8]}:summary",
        "patient_id": pid,
        "category": "open_clinical_summary",
        "subtype": "open_clinical_summary",
        "query_family": "open_clinical_summary",
        "target_resource_types": ["AllergyIntolerance", "Condition", "Encounter", "MedicationRequest", "Observation", "Patient"],
        "question": _SUMMARY_PROMPTS[p_idx % len(_SUMMARY_PROMPTS)],
        "direct_entries": direct,
        "scope_entries": scope,
        "expected_facts": {
            "patient_entry": patient_entry_idx,
            "allergy_count": len(allergy_entries),
            "active_med_count": active_med_count,
            "total_med_count": len(meds),
            "total_condition_count": len(conds),
        },
    }


def _build_unindexed_or_rare_task(pid, p_idx, proj_v2, snap, patient_entry_idx):
    if p_idx % 2 == 0:
        rtype = "Claim" if ((p_idx // 2) % 2 == 0) else "ExplanationOfBenefit"
        res = query_unindexed_resources(snap, [rtype], max_entries=20)
        raw_count = res["raw_counts_by_type"][rtype]
        entries = list(res["entries"])
        if entries:
            direct = sorted({entries[0], entries[-1]})
            scope = sorted(entries)
        else:
            direct = [patient_entry_idx] if patient_entry_idx is not None else []
            scope = list(direct)
        question = (
            f"How many unindexed {rtype} billing records exist in the patient's raw FHIR bundle, "
            f"and what do the earliest and latest {rtype} entries report?"
        )
        return {
            "task_id": f"eval:{pid[:8]}:unindexed",
            "patient_id": pid,
            "category": "unindexed_or_rare_query",
            "subtype": "unindexed_billing_claim",
            "query_family": None,
            "target_resource_types": [rtype],
            "question": question,
            "direct_entries": direct,
            "scope_entries": scope,
            "expected_facts": {
                "resource_type": rtype,
                "raw_count": raw_count,
                "earliest_entry": entries[0] if entries else None,
                "latest_entry": entries[-1] if entries else None,
            },
        }

    # Odd patients: cycle over v2-expanded clinical types absent from Seminar 4 v1 projection.
    rare_cycle = ("Immunization", "ImagingStudy", "Device", "CarePlan", "DocumentReference")
    rotated = rare_cycle[(p_idx // 2) % len(rare_cycle) :] + rare_cycle[: (p_idx // 2) % len(rare_cycle)]
    chosen_type = None
    chosen_units = []
    for rt in rotated:
        matches = [u for u in proj_v2["units"] if u["fields"].get("resourceType") == rt]
        if matches:
            chosen_type = rt
            chosen_units = sorted(matches, key=_sort_key_chrono, reverse=True)
            break
    if chosen_type is None:
        chosen_type = "Observation"
        chosen_units = sorted(
            [u for u in proj_v2["units"] if u["fields"].get("resourceType") == "Observation"],
            key=_sort_key_chrono,
            reverse=True,
        )

    direct = sorted({u["entry_index"] for u in chosen_units[:5]})
    scope = sorted({u["entry_index"] for u in chosen_units[:15]})
    q_templates = {
        "Immunization": "List the patient's recorded Immunization history with vaccine names, statuses, and administration dates.",
        "ImagingStudy": "Review all ImagingStudy records for this patient, including modalities, procedure details, and study dates.",
        "Device": "Which medical Device records are documented in this chart, along with status and device identifiers?",
        "CarePlan": "Summarize this patient's documented CarePlan categories, statuses, and care periods.",
        "DocumentReference": "Inspect recent DocumentReference clinical notes and report key documented visit takeaways and dates.",
        "Observation": "Summarize the five most recent Observation records with values and dates.",
    }
    expected_family = "medication_allergy_check" if chosen_type == "Immunization" else "condition_episode_join"
    return {
        "task_id": f"eval:{pid[:8]}:rare_v2",
        "patient_id": pid,
        "category": "unindexed_or_rare_query",
        "subtype": "v2_rare_clinical",
        "query_family": expected_family,
        "target_resource_types": [chosen_type],
        "question": q_templates[chosen_type],
        "direct_entries": direct,
        "scope_entries": scope,
        "expected_facts": {
            "resource_type": chosen_type,
            "total_count": len(chosen_units),
        },
    }


def build_benchmark(split="development", seed=2026):
    """Build deterministic 5-task-per-patient benchmark for either 'development' or 'evaluation' split."""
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
        tasks.append(_build_episode_join_task(pid, p_idx, proj_v2, snap))
        tasks.append(_build_open_summary_task(pid, p_idx, proj_v2, patient_entry_idx, allergy_entries))
        tasks.append(_build_unindexed_or_rare_task(pid, p_idx, proj_v2, snap, patient_entry_idx))

    return {
        "schema": "seminar6-eval-benchmark-v1",
        "split": split,
        "seed": int(seed),
        "patient_count": len(patients),
        "task_count": len(tasks),
        "patients": patients,
        "tasks": tasks,
    }


def summarize_benchmark(benchmark):
    tasks = benchmark["tasks"]
    by_cat = Counter(t["category"] for t in tasks)
    by_sub = Counter(t["subtype"] for t in tasks)
    return {
        "split": benchmark["split"],
        "patient_count": benchmark["patient_count"],
        "task_count": benchmark["task_count"],
        "categories": dict(sorted(by_cat.items())),
        "subtypes": dict(sorted(by_sub.items())),
        "empty_direct_count": sum(1 for t in tasks if not t["direct_entries"]),
        "empty_scope_count": sum(1 for t in tasks if not t["scope_entries"]),
    }


def main():
    parser = argparse.ArgumentParser(description="Build & validate Seminar 6 multi-family clinical benchmark.")
    parser.add_argument("--split", default="development", choices=["development", "evaluation"])
    parser.add_argument("--verify-router", action="store_true", help="Evaluate System One QueryRouter on split clinical tasks.")
    args = parser.parse_args()

    bench = build_benchmark(split=args.split)
    summary = summarize_benchmark(bench)
    dev_questions = {ex["question"] for ex in build_dev_query_dataset()}
    overlap = sum(1 for t in bench["tasks"] if t["question"] in dev_questions)
    summary["dev_template_exact_overlap"] = overlap
    print(json.dumps(summary, indent=2))

    if args.verify_router:
        import numpy as np
        from sklearn.metrics import accuracy_score, f1_score
        from transformers import AutoTokenizer
        from retrieval.embeddings import EmbeddingModel
        from retrieval.router import QueryRouter

        models_cfg = json.loads(Path("retrieval/config/models.json").read_text())
        retrieval_cfg = json.loads(Path("retrieval/config/retrieval.json").read_text())
        spec = models_cfg["dense_retriever"]
        tok = AutoTokenizer.from_pretrained(spec["repo_id"], revision=spec["revision"], trust_remote_code=False)
        enc = EmbeddingModel(spec, tok, "qwen", retrieval_cfg)
        router = QueryRouter.load("data/router/system1_router.joblib")

        clinical = [t for t in bench["tasks"] if t["query_family"] is not None]
        fmt = spec["query_format"]
        instr = spec["query_instruction"]
        texts = [fmt.format(instruction=instr, question=t["question"]) for t in clinical]
        vecs, _ = enc.encode(texts)
        preds = [router.predict(t["question"], v) for t, v in zip(clinical, vecs)]
        y_true = [t["query_family"] for t in clinical]
        y_pred = [p["query_family"] for p in preds]
        report = {
            "clinical_task_count": len(clinical),
            "family_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "family_macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
            "fallback_rate": round(float(np.mean([p["fallback_to_hybrid"] for p in preds])), 4),
            "median_inference_ms": round(float(np.median([p["inference_ms"] for p in preds])), 4),
        }
        print("Router validation:", json.dumps(report, indent=2))
        enc.close()


if __name__ == "__main__":
    main()
