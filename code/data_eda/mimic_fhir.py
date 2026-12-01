import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import time
import urllib.request

from data_eda.evidence import Snapshot
from data_eda.normalize import project
from retrieval.fhir_graph import PatientTemporalGraph, _extract_concept_label, _iter_reference_links


PHYSIONET_MIMIC_FHIR_BASE = "https://physionet.org/files/mimic-iv-fhir-demo/2.1.0/"
DEFAULT_MIMIC_RAW_DIR = Path("data/mimic-iv-fhir-demo/raw")
DEFAULT_MIMIC_BUNDLES_DIR = Path("data/mimic-iv-fhir-demo/bundles")

# Shared hospital-wide catalog files whose entries are attached selectively when referenced by a patient.
_CATALOG_FILES = frozenset({
    "MimicMedication.ndjson.gz",
    "MimicMedicationMix.ndjson.gz",
    "MimicLocation.ndjson.gz",
    "MimicOrganization.ndjson.gz",
})

# Negative medication pool for verifiable absence checks against raw MIMIC-IV bundles (checked dynamically against raw text).
_MIMIC_NEGATIVE_DRUG_POOL = (
    ("clozapine", "Clozaril"),
    ("ivermectin", "Stromectol"),
    ("rituximab", "Rituxan"),
    ("thalidomide", "Thalomid"),
    ("isotretinoin", "Accutane"),
    ("methotrexate", "Trexall"),
    ("colchicine", "Colcrys"),
    ("disulfiram", "Antabuse"),
    ("dapsone", "Aczone"),
    ("pimozide", "Orap"),
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_mimic_fhir_demo(
    dest_dir: Path = DEFAULT_MIMIC_RAW_DIR,
    base_url: str = PHYSIONET_MIMIC_FHIR_BASE,
    include_chartevents: bool = True,
) -> dict:
    """Download MIMIC-IV Clinical Database Demo on FHIR v2.1.0 from PhysioNet and verify every file via SHA256SUMS.txt."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    sums_path = dest_dir / "SHA256SUMS.txt"

    if not sums_path.exists():
        urllib.request.urlretrieve(base_url + "SHA256SUMS.txt", sums_path)

    expected_hashes = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        sha, rel = line.split(None, 1)
        expected_hashes[rel.strip()] = sha.strip().lower()

    downloaded = 0
    reused = 0
    verified = 0
    total_bytes = 0

    for rel, expected_sha in sorted(expected_hashes.items()):
        if not include_chartevents and rel.endswith("MimicObservationChartevents.ndjson.gz"):
            continue
        out_path = dest_dir / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists() and _sha256_file(out_path) == expected_sha:
            reused += 1
        else:
            tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
            urllib.request.urlretrieve(base_url + rel, tmp_path)
            actual_sha = _sha256_file(tmp_path)
            if actual_sha != expected_sha:
                tmp_path.unlink(missing_ok=True)
                raise ValueError(f"SHA-256 mismatch for {rel}: expected {expected_sha}, got {actual_sha}")
            tmp_path.replace(out_path)
            downloaded += 1
        verified += 1
        total_bytes += out_path.stat().st_size

    return {
        "dest_dir": str(dest_dir),
        "files_verified": verified,
        "files_downloaded": downloaded,
        "files_reused": reused,
        "total_bytes": total_bytes,
    }


def _extract_patient_id_from_resource(res: dict) -> str | None:
    """Extract canonical Patient ID from a FHIR R4 resource's subject/patient reference."""
    rt = res.get("resourceType")
    if rt == "Patient":
        rid = res.get("id")
        return str(rid) if rid else None
    for key in ("subject", "patient"):
        ref_obj = res.get(key)
        if isinstance(ref_obj, dict):
            ref = ref_obj.get("reference")
            if isinstance(ref, str) and ref:
                if ref.startswith("Patient/"):
                    return ref.split("/", 1)[1].split("/")[0]
                if "/Patient/" in ref:
                    return ref.split("/Patient/", 1)[1].split("/")[0]
    return None


def _iter_ndjson_gz(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def build_mimic_patient_bundles(
    raw_dir: Path = DEFAULT_MIMIC_RAW_DIR,
    bundles_dir: Path = DEFAULT_MIMIC_BUNDLES_DIR,
    include_chartevents: bool = True,
    max_chartevents_per_patient: int | None = None,
) -> dict:
    """Group MIMIC-IV-on-FHIR NDJSON streams by Patient reference into self-contained FHIR R4 Bundle JSON files."""
    raw_dir = Path(raw_dir)
    fhir_dir = raw_dir / "fhir"
    bundles_dir = Path(bundles_dir)
    bundles_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    patients_by_id: dict[str, dict] = {}
    for res in _iter_ndjson_gz(fhir_dir / "MimicPatient.ndjson.gz"):
        pid = str(res["id"])
        patients_by_id[pid] = res

    # Index shared catalog resources (Medication, MedicationMix, Location, Organization) by "ResourceType/id"
    catalog: dict[str, dict] = {}
    for cname in sorted(_CATALOG_FILES):
        cpath = fhir_dir / cname
        if not cpath.exists():
            continue
        for res in _iter_ndjson_gz(cpath):
            rt = res.get("resourceType")
            rid = res.get("id")
            if rt and rid:
                catalog[f"{rt}/{rid}"] = res

    # Bucket all patient-linked clinical resources per patient_id
    buckets: dict[str, list[dict]] = {pid: [pat_res] for pid, pat_res in patients_by_id.items()}
    source_file_counts = Counter()
    unmatched_patient_refs = 0

    ndjson_files = sorted(fhir_dir.glob("*.ndjson.gz"))
    for fpath in ndjson_files:
        fname = fpath.name
        if fname == "MimicPatient.ndjson.gz" or fname in _CATALOG_FILES:
            continue
        if not include_chartevents and fname == "MimicObservationChartevents.ndjson.gz":
            continue
        is_chart = fname == "MimicObservationChartevents.ndjson.gz"
        chart_counts = Counter()
        for res in _iter_ndjson_gz(fpath):
            pid = _extract_patient_id_from_resource(res)
            if pid not in buckets:
                unmatched_patient_refs += 1
                continue
            if is_chart and max_chartevents_per_patient is not None:
                if chart_counts[pid] >= max_chartevents_per_patient:
                    continue
                chart_counts[pid] += 1
            buckets[pid].append(res)
            source_file_counts[fname] += 1

    # Write deterministic FHIR R4 Bundle JSON per patient, attaching referenced catalog Medication resources
    manifest_patients = []
    total_resources = 0
    rtype_totals = Counter()

    for pid in sorted(buckets.keys()):
        res_list = buckets[pid]
        seen_keys = {f"{r.get('resourceType')}/{r.get('id')}" for r in res_list if r.get("resourceType") and r.get("id")}
        attached_catalog = []
        for r in res_list:
            for _, ref_str in _iter_reference_links(r):
                if ref_str in catalog and ref_str not in seen_keys:
                    # Attach referenced Medication definitions so medicationReference resolves in-bundle
                    if catalog[ref_str].get("resourceType") == "Medication":
                        seen_keys.add(ref_str)
                        attached_catalog.append(catalog[ref_str])
        combined = res_list + attached_catalog

        entries = []
        per_type = Counter()
        for r in combined:
            rt = r.get("resourceType", "Unknown")
            rid = r.get("id", "")
            full_url = f"{rt}/{rid}" if rid else ""
            entry = {"resource": r}
            if full_url:
                entry["fullUrl"] = full_url
            entries.append(entry)
            per_type[rt] += 1
            rtype_totals[rt] += 1

        bundle_doc = {
            "resourceType": "Bundle",
            "id": f"mimic-iv-demo-{pid}",
            "type": "collection",
            "entry": entries,
        }
        out_file = bundles_dir / f"{pid}.json"
        raw_bytes = (json.dumps(bundle_doc, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        out_file.write_bytes(raw_bytes)
        sha = hashlib.sha256(raw_bytes).hexdigest()
        total_resources += len(entries)
        manifest_patients.append({
            "patient_id": pid,
            "path": str(out_file),
            "sha256": sha,
            "entry_count": len(entries),
            "resource_type_counts": dict(sorted(per_type.items())),
        })

    manifest = {
        "schema": "mimic-iv-fhir-demo-bundles-v1",
        "source_version": "2.1.0",
        "include_chartevents": include_chartevents,
        "max_chartevents_per_patient": max_chartevents_per_patient,
        "patient_count": len(manifest_patients),
        "total_resources": total_resources,
        "unmatched_patient_refs": unmatched_patient_refs,
        "resource_type_totals": dict(sorted(rtype_totals.items())),
        "build_seconds": round(time.perf_counter() - t0, 2),
        "patients": manifest_patients,
    }
    manifest_path = bundles_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _clean_label(raw: str) -> str:
    txt = " ".join((raw or "").split()).strip()
    if len(txt) > 90:
        txt = txt[:90].rsplit(" ", 1)[0]
    return txt


def _med_display(fields: dict, graph: PatientTemporalGraph, idx: int) -> str:
    for key in ("medicationCodeableConcept", "code"):
        lbl = _extract_concept_label(fields.get(key))
        if lbl:
            return lbl
    for edge in graph.outgoing.get(idx, ()):
        if edge.kind == "REFERENCE" and "medicationReference" in edge.path:
            tgt = graph.nodes[edge.target].fields
            lbl = _extract_concept_label(tgt.get("code")) or _extract_concept_label(tgt)
            if lbl:
                return lbl
    return ""


def build_mimic_clinical_benchmark(
    manifest_path: Path = DEFAULT_MIMIC_BUNDLES_DIR / "manifest.json",
    max_patients: int = 100,
) -> dict:
    """Build a deterministic real-world ICU QA validation suite directly from MIMIC-IV-on-FHIR bundles."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    patients = manifest["patients"][:max_patients]

    tasks = []
    # Build 2 diverse tasks per patient across 4 ICU clinical families (up to 200 tasks across 100 real ICU patients;
    # or 4 tasks on first 40 patients -> let's build 1–2 tasks across all 100 patients so EVERY single patient is tested!)
    for p_idx, p in enumerate(patients):
        pid = p["patient_id"]
        snap = Snapshot(p["path"], p["sha256"])
        proj_v2 = project(snap, schema="v2")
        graph = PatientTemporalGraph(snap, proj_v2)
        patient_entry = graph._patient_indices[0] if graph._patient_indices else 0

        # Family 1 (every even patient = 50 tasks): ICU Lab / Vital Temporal Trend
        if p_idx % 2 == 0:
            multi_series = [s for s in graph.series_list if s["count"] >= 2 and s.get("display")]
            if multi_series:
                # Pick a rich numeric ICU series (prefer laboratory/non-trivial series with 3..25 readings)
                ranked = sorted(
                    multi_series,
                    key=lambda s: (
                        0 if 3 <= s["count"] <= 25 else 1,
                        -len(s.get("collisions") or []),
                        -min(s["count"], 20),
                        str(s.get("code", "")),
                    ),
                )
                chosen = ranked[0]
                code = str(chosen["code"])
                disp = _clean_label(chosen["display"])
                use_code = (p_idx % 4 == 0)
                if use_code:
                    question = (
                        f"Analyze all final {disp} observations (code {code}): report the earliest and latest values, "
                        "their net change, and whether any conflicting values share the exact same timestamp."
                    )
                else:
                    question = (
                        f"Across this patient's ICU chart, identify the earliest and most recent {disp} measurements, "
                        "the overall numerical change, and any same-timestamp discrepancies."
                    )
                direct = sorted({
                    chosen["earliest"]["entry_index"],
                    chosen["latest"]["entry_index"],
                    *(idx for c in (chosen.get("collisions") or []) for idx in c.get("entries", [])),
                })
                scope = sorted(set(chosen["entries"][:15] + direct))
                tasks.append({
                    "task_id": f"mimic:{pid[:8]}:lab_trend",
                    "patient_id": pid,
                    "category": "icu_lab_trend",
                    "subtype": "icu_lab_trend",
                    "question": question,
                    "direct_entries": direct,
                    "scope_entries": scope,
                    "expected_facts": {
                        "code": code,
                        "display": disp,
                        "count": chosen["count"],
                        "earliest": chosen["earliest"]["value"],
                        "latest": chosen["latest"]["value"],
                        "delta": chosen["delta"],
                    },
                })

        # Family 2 (p_idx % 3 == 0 -> ~34 tasks): Multi-hop ICU Diagnosis Episode Join
        if p_idx % 3 == 0:
            cond_idxs = [i for i, n in graph.nodes.items() if n.resource_type == "Condition"]
            best = None
            for c_idx in cond_idxs:
                lbl = _clean_label(_extract_concept_label(graph.nodes[c_idx].fields.get("code")))
                if not lbl or len(lbl) < 4:
                    continue
                nb = graph.neighborhood(
                    [c_idx],
                    max_hops=2,
                    exclude_types={"Observation", "Practitioner", "Organization", "Location"},
                    max_nodes=128,
                    include_temporal=False,
                )
                hop1 = set(nb["by_hop"].get("1", []))
                by_t = defaultdict(list)
                for idx in nb["entries"]:
                    if idx != c_idx:
                        by_t[graph.nodes[idx].resource_type].append(idx)
                has_enc = bool(by_t.get("Encounter"))
                extras = sum(
                    len(by_t.get(t, []))
                    for t in ("Procedure", "MedicationRequest", "MedicationAdministration", "MedicationDispense", "Specimen")
                )
                if not has_enc:
                    continue
                score = (500 if has_enc else 0) + min(extras, 12) * 10 - max(len(nb["entries"]) - 24, 0)
                cand = (score, c_idx, lbl, by_t, hop1)
                if best is None or cand[0] > best[0]:
                    best = cand
            if best is not None:
                _, c_idx, lbl, by_t, hop1 = best
                enc_ids = sorted(by_t.get("Encounter", []), key=lambda i: (0 if i in hop1 else 1, i))[:3]
                direct = sorted({c_idx, *enc_ids})
                ordered_scope = [c_idx, *enc_ids]
                for rt in ("Procedure", "MedicationRequest", "MedicationAdministration", "MedicationDispense", "Specimen"):
                    items = sorted(by_t.get(rt, []), key=lambda i: (0 if i in hop1 else 1, i))
                    ordered_scope.extend(items[:3])
                scope = sorted(set(ordered_scope[:16]))
                question = (
                    f"Map out the clinical episode around {lbl}: trace linked encounters along with associated "
                    "procedures and medications."
                )
                tasks.append({
                    "task_id": f"mimic:{pid[:8]}:episode",
                    "patient_id": pid,
                    "category": "icu_episode_join",
                    "subtype": "icu_episode_join",
                    "question": question,
                    "direct_entries": direct,
                    "scope_entries": scope,
                    "expected_facts": {"condition_display": lbl, "condition_entry": c_idx},
                })

        # Family 3 (p_idx % 3 == 1 -> ~33 tasks): Hospital Medication Check (Positive & Verified-Absence Negative)
        if p_idx % 3 == 1:
            med_types = {"MedicationRequest", "MedicationAdministration", "MedicationDispense", "MedicationStatement"}
            med_nodes = sorted(
                [i for i, n in graph.nodes.items() if n.resource_type in med_types],
                key=graph._node_recent_sort_key,
            )
            if p_idx % 2 == 1 and med_nodes:
                # Positive medication check using a real drug name documented in the patient's chart
                chosen_drug = None
                matched_m = []
                for m_idx in med_nodes:
                    disp = _med_display(graph.nodes[m_idx].fields, graph, m_idx)
                    # Extract clean leading drug name token (>= 5 alpha chars)
                    toks = [t.strip(".,;:()[]/-") for t in disp.split() if len(t.strip(".,;:()[]/-")) >= 5 and t.strip(".,;:()[]/-").isalpha()]
                    if not toks:
                        continue
                    drug_tok = toks[0]
                    if drug_tok.lower() in {"sodium", "chloride", "dextrose", "water", "normal", "saline", "potassium", "calcium", "magnesium", "sterile", "solution"}:
                        continue
                    hits = [
                        j for j in med_nodes
                        if drug_tok.lower() in _med_display(graph.nodes[j].fields, graph, j).lower()
                    ]
                    if 1 <= len(hits) <= 12:
                        chosen_drug = drug_tok
                        matched_m = sorted(hits)
                        break
                if chosen_drug is not None:
                    question = (
                        f"Has this patient ever been ordered or administered {chosen_drug}, "
                        "and do they have any documented allergies?"
                    )
                    direct = sorted(set(matched_m[:6]))
                    scope = sorted(set(matched_m[:10]))
                    tasks.append({
                        "task_id": f"mimic:{pid[:8]}:med_pos",
                        "patient_id": pid,
                        "category": "icu_medication_check",
                        "subtype": "icu_med_positive",
                        "question": question,
                        "direct_entries": direct,
                        "scope_entries": scope,
                        "expected_facts": {"drug": chosen_drug, "expected_present": True},
                    })
            else:
                # True-negative absent-drug check verified against the ENTIRE raw FHIR bundle JSON text
                raw_lower = Path(p["path"]).read_text(encoding="utf-8").lower()
                neg = next(
                    (pair for pair in _MIMIC_NEGATIVE_DRUG_POOL if pair[0] not in raw_lower and pair[1].lower() not in raw_lower),
                    None,
                )
                if neg is not None:
                    question = (
                        f"Check the complete chart: has this patient ever been prescribed {neg[0]}, "
                        "and are any allergies documented?"
                    )
                    tasks.append({
                        "task_id": f"mimic:{pid[:8]}:med_neg",
                        "patient_id": pid,
                        "category": "icu_medication_check",
                        "subtype": "icu_med_negative",
                        "question": question,
                        "direct_entries": [patient_entry],
                        "scope_entries": [patient_entry],
                        "expected_facts": {"drug": neg[0], "expected_present": False},
                    })

        # Family 4 (p_idx % 3 == 2 -> ~33 tasks): ICU Active/Recent Chart Brief
        if p_idx % 3 == 2:
            conds = sorted(
                [i for i, n in graph.nodes.items() if n.resource_type == "Condition"],
                key=graph._node_recent_sort_key,
            )
            meds = sorted(
                [i for i, n in graph.nodes.items() if n.resource_type in {"MedicationRequest", "MedicationStatement", "MedicationDispense"}],
                key=graph._node_recent_sort_key,
            )
            encs = sorted(
                [i for i, n in graph.nodes.items() if n.resource_type == "Encounter"],
                key=graph._node_recent_sort_key,
            )
            direct = sorted(set([patient_entry] + conds[:4] + meds[:4]))
            scope = sorted(set(direct + encs[:3]))
            question = (
                "Compile a structured clinical handoff brief covering patient demographics, documented allergies, "
                "active or recent medications, key diagnoses, and recent encounters."
            )
            tasks.append({
                "task_id": f"mimic:{pid[:8]}:summary",
                "patient_id": pid,
                "category": "icu_active_summary",
                "subtype": "icu_active_summary",
                "question": question,
                "direct_entries": direct,
                "scope_entries": scope,
                "expected_facts": {"patient_entry": patient_entry},
            })

    return {
        "schema": "mimic-iv-fhir-demo-benchmark-v1",
        "source_version": "2.1.0",
        "patient_count": len(patients),
        "task_count": len(tasks),
        "category_counts": dict(sorted(Counter(t["category"] for t in tasks).items())),
        "subtype_counts": dict(sorted(Counter(t["subtype"] for t in tasks).items())),
        "patients": patients,
        "tasks": tasks,
    }


def main():
    parser = argparse.ArgumentParser(description="Download and prepare MIMIC-IV-on-FHIR Demo v2.1.0 bundles.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_MIMIC_RAW_DIR)
    parser.add_argument("--bundles-dir", type=Path, default=DEFAULT_MIMIC_BUNDLES_DIR)
    parser.add_argument("--skip-chartevents", action="store_true")
    parser.add_argument("--max-chartevents-per-patient", type=int, default=None)
    args = parser.parse_args()

    dl = download_mimic_fhir_demo(dest_dir=args.raw_dir, include_chartevents=not args.skip_chartevents)
    print("Download & SHA-256 verification:", json.dumps(dl, indent=2), flush=True)
    man = build_mimic_patient_bundles(
        raw_dir=args.raw_dir,
        bundles_dir=args.bundles_dir,
        include_chartevents=not args.skip_chartevents,
        max_chartevents_per_patient=args.max_chartevents_per_patient,
    )
    print("Bundle manifest summary:", json.dumps({k: v for k, v in man.items() if k != "patients"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
