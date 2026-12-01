import base64
import csv
import hashlib
import importlib.metadata
import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tiktoken


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "eda"
META = ROOT / ".context" / "datasets" / "synthea-sample"
ENCODING = "cl100k_base"


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def dated(value):
    """Accept full timezone-aware instants; partial dates are not imputed."""
    if not isinstance(value, str) or "T" not in value:
        return None
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return result.astimezone(timezone.utc) if result.tzinfo else None
    except ValueError:
        return None


def references(value):
    if isinstance(value, dict):
        if isinstance(value.get("reference"), str):
            yield value["reference"]
        for child in value.values():
            yield from references(child)
    elif isinstance(value, list):
        for child in value:
            yield from references(child)


def distribution(values):
    values = sorted(values)
    return {"min": values[0], "median": statistics.median(values),
            "p90_nearest_rank": values[max(0, (9 * len(values) + 9) // 10 - 1)], "max": values[-1]}


def analyze_patient(document, count_tokens):
    entries = document["entry"]
    urls = Counter(e.get("fullUrl") for e in entries if e.get("fullUrl"))
    counts, type_tokens, quality, refs, codes = Counter(), Counter(), Counter(), Counter(), {}
    statuses = defaultdict(Counter)
    days, groups = set(), defaultdict(list)
    note_tokens = 0
    for i, entry in enumerate(entries):
        r = entry["resource"]
        kind = r["resourceType"]
        counts[kind] += 1
        type_tokens[kind] += count_tokens(compact(r))
        for ref in references(r):
            category = ("unique_local_fullUrl" if urls[ref] == 1 else
                        "ambiguous_local_fullUrl" if urls[ref] > 1 else
                        "conditional_reference" if "?" in ref else
                        "contained_reference" if ref.startswith("#") else "other_not_local_fullUrl")
            refs[category] += 1
        if kind == "DocumentReference":
            for item in r.get("content", []):
                attachment = item.get("attachment", {})
                if "data" in attachment and attachment.get("contentType", "").startswith("text/plain"):
                    try:
                        text = base64.b64decode(attachment["data"], validate=True).decode("utf-8")
                    except (ValueError, UnicodeError):
                        quality["invalid_plaintext_attachment"] += 1
                    else:
                        quality["decoded_plaintext_attachments"] += 1
                        note_tokens += count_tokens(text)
        if kind in ("MedicationRequest", "Observation", "Encounter"):
            statuses[kind][r.get("status", "<missing>")] += 1
        if kind == "Encounter":
            start = dated(r.get("period", {}).get("start"))
            if start:
                days.add(start.date())
            else:
                quality["encounter_without_full_start_instant"] += 1
        if kind != "Observation":
            continue
        time = dated(r.get("effectiveDateTime"))
        q = r.get("valueQuantity", {})
        codings = {(c.get("system", ""), c.get("code", "")): c.get("display", "")
                   for c in r.get("code", {}).get("coding", []) if c.get("code")}
        quality["observations"] += 1
        quality["observation_without_coded_concept"] += not bool(codings)
        quality["observation_without_full_effectiveDateTime"] += time is None
        quality["observation_with_components"] += bool(r.get("component"))
        quality["observation_without_top_level_valueQuantity"] += "valueQuantity" not in r
        for field in ("subject", "encounter"):
            ref = r.get(field, {}).get("reference")
            quality[f"observation_{field}_not_unique_local_fullUrl"] += urls.get(ref, 0) != 1
        if "valueQuantity" in r:
            quality["quantity_observations"] += 1
            quality["quantity_without_ucum_code"] += (q.get("system") != "http://unitsofmeasure.org" or not q.get("code"))
            quality["quantity_with_comparator"] += "comparator" in q
        numeric = isinstance(q.get("value"), (float, int)) and not isinstance(q.get("value"), bool)
        for code, display in codings.items():
            item = codes.setdefault(code, {"display": display, "count": 0, "times": set()})
            item["count"] += 1
            if time:
                item["times"].add(time)
        if numeric and time and codings:
            # Candidate collisions, not a clinical equivalence or duplicate diagnosis.
            key = (r.get("subject", {}).get("reference"), r.get("encounter", {}).get("reference"),
                   tuple(sorted(codings)), time.isoformat(), r.get("status"),
                   q.get("system"), q.get("code"), q.get("comparator"),
                   compact({k: r.get(k) for k in ("method", "specimen", "bodySite")}))
            groups[key].append({"entry": i, "value": q["value"]})
    collisions = []
    for key, observations in groups.items():
        if len(observations) > 1:
            collisions.append({"kind": "different_values" if len({o['value'] for o in observations}) > 1 else "same_value",
                               "time": key[3], "codings": key[2], "observations": observations})
    ordered_days = sorted(days)
    gaps = [(b - a).days for a, b in zip(ordered_days, ordered_days[1:])]
    return {
        "resources": dict(counts), "resource_tokens": dict(type_tokens), "quality": dict(quality),
        "references": dict(refs), "statuses": {k: dict(v) for k, v in statuses.items()},
        "codes": codes, "collisions": collisions, "decoded_note_tokens": note_tokens,
        "encounter_days": len(days), "encounter_span_days": (ordered_days[-1] - ordered_days[0]).days if days else 0,
        "max_encounter_gap_days": max(gaps) if gaps else None,
    }


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tokenizer = tiktoken.get_encoding(ENCODING)
    count_tokens = lambda text: len(tokenizer.encode_ordinary(text))
    manifest = json.loads((META / "manifest.json").read_text())
    patients = {p["path"]: p for p in json.loads((META / "patients.json").read_text())}
    total_resources, total_tokens, quality, refs = Counter(), Counter(), Counter(), Counter()
    statuses, codes = defaultdict(Counter), {}
    rows, collisions = [], []
    for info in manifest["files"]:
        path = ROOT / info["path"]
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != info["sha256"]:
            raise ValueError(f"Source hash mismatch: {path}")
        if info["path"] not in patients:
            continue
        document = json.loads(raw)
        result = analyze_patient(document, count_tokens)
        total_resources.update(result["resources"])
        total_tokens.update(result["resource_tokens"])
        quality.update(result["quality"])
        refs.update(result["references"])
        for kind, counts in result["statuses"].items():
            statuses[kind].update(counts)
        for (system, code), value in result["codes"].items():
            item = codes.setdefault((system, code), {"system": system, "code": code, "display": value["display"],
                                                     "observations": 0, "patients": 0, "patients_with_multiple_instants": 0})
            item["observations"] += value["count"]
            item["patients"] += 1
            item["patients_with_multiple_instants"] += len(value["times"]) >= 2
        collisions.extend({"path": info["path"], "sha256": info["sha256"], **c} for c in result["collisions"])
        rows.append({"patient_id": patients[info["path"]]["patient_ids"][0], "path": info["path"],
                     "sha256": info["sha256"], "resources": sum(result["resources"].values()),
                     "raw_tokens": count_tokens(raw.decode("utf-8")), "minified_tokens": count_tokens(compact(document)),
                     "decoded_note_tokens": result["decoded_note_tokens"],
                     **{k: result[k] for k in ("encounter_days", "encounter_span_days", "max_encounter_gap_days")},
                     "medication_requests": result["resources"].get("MedicationRequest", 0),
                     "allergies": result["resources"].get("AllergyIntolerance", 0),
                     "different_value_groups": sum(c["kind"] == "different_values" for c in result["collisions"])})
    rows.sort(key=lambda r: r["patient_id"])
    write_csv("patients.csv", rows)
    code_rows = sorted(codes.values(), key=lambda c: (-c["patients_with_multiple_instants"], c["system"], c["code"]))
    write_csv("observation-codes.csv", code_rows)
    resource_rows = [{"resource_type": k, "count": total_resources[k], "standalone_minified_tokens": total_tokens[k]}
                     for k in sorted(total_resources, key=lambda k: -total_tokens[k])]
    write_csv("resources.csv", resource_rows)
    summary = {
        "source_commit": manifest["source_commit"], "source_files_sha256_verified": len(manifest["files"]),
        "patient_bundles": len(rows), "patient_resource_occurrences": sum(total_resources.values()),
        "tokenizer": ENCODING,
        "tokenizer_mergeable_ranks_sha256": hashlib.sha256(compact([
            [token.hex(), rank] for token, rank in sorted(tokenizer._mergeable_ranks.items(), key=lambda x: x[1])
        ]).encode()).hexdigest(),
        "versions": {k: importlib.metadata.version(k) for k in ("tiktoken", "matplotlib")},
        "python": sys.version.split()[0], "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "distributions": {k: distribution([r[k] for r in rows]) for k in
                          ("resources", "raw_tokens", "minified_tokens", "encounter_days", "encounter_span_days")},
        "patients_exceeding_tokens": {str(b): {k: sum(r[k] > b for r in rows) for k in ("raw_tokens", "minified_tokens")}
                                      for b in (4096, 8192, 32768, 131072)},
        "resource_counts": dict(total_resources), "quality": dict(quality), "reference_forms": dict(refs),
        "statuses": {k: dict(v) for k, v in statuses.items()},
        "collision_groups": dict(Counter(c["kind"] for c in collisions)),
        "patients_with_different_value_groups": sum(r["different_value_groups"] > 0 for r in rows),
        "totals": {k: sum(r[k] for r in rows) for k in ("raw_tokens", "minified_tokens", "decoded_note_tokens")},
        "method": "Original UTF-8 JSON versus lossless minified JSON; all resource fields retained. encode_ordinary; no prompt overhead. Standalone resource/note counts are separate measurements, not additive parts of bundle tokens.",
        "scope": "Descriptive whole-cohort exploration, including Stanley used in development. No held-out performance claim. Provider/hospital files hash-checked but excluded from patient analyses.",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT / "collisions.json").write_text(json.dumps(collisions, indent=2) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for key, label in (("raw_tokens", "Original JSON"), ("minified_tokens", "Minified JSON")):
        values = sorted(r[key] for r in rows)
        axes[0].plot(values, [(i + 1) / len(values) for i in range(len(values))], label=label)
    axes[0].set(xscale="log", xlabel=f"Tokens ({ENCODING}, log scale)", ylabel="Fraction of patients", title="Patient bundle size")
    axes[0].legend()
    top = resource_rows[:8][::-1]
    axes[1].barh([r["resource_type"] for r in top], [r["standalone_minified_tokens"] / 1e6 for r in top])
    axes[1].set(xlabel="Sum of standalone resource tokens (millions)", title="Largest serialization contributors")
    fig.savefig(OUT / "token-distributions.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.scatter([r["encounter_span_days"] / 365.25 for r in rows], [r["encounter_days"] for r in rows], alpha=.65)
    ax.set(xlabel="First-to-last encounter span (years)", ylabel="Distinct encounter start days", title="Span is not continuous coverage")
    fig.savefig(OUT / "encounter-coverage.png", dpi=160)
    plt.close(fig)
    lines = ["# Synthea cohort EDA", "", f"Source commit: `{manifest['source_commit']}`. {len(rows)} patients; all 114 extracted file hashes verified.",
             "", "## Token and record distributions", "", "| Measure | Min | Median | P90 (nearest rank) | Max |", "|---|---:|---:|---:|---:|"]
    for key, values in summary["distributions"].items():
        lines.append(f"| {key} | " + " | ".join(f"{v:,.1f}" for v in values.values()) + " |")
    lines += ["", "![Token distributions](token-distributions.png)", "", "![Encounter coverage](encounter-coverage.png)",
              "", "## Quality and scope", "", f"- Different-value candidate collision groups: {summary['collision_groups'].get('different_values', 0)} across {summary['patients_with_different_value_groups']} patients.",
              "- Collision grouping: same subject, encounter, coding set, instant, status, unit/comparator, and recorded method/specimen/bodySite. These are review candidates, not proven contradictions or duplicate errors.",
              "- Missing top-level valueQuantity can be valid categorical/component data. Missing full effectiveDateTime can be an alternate FHIR timing representation. These counts identify reader coverage gaps, not conformance failures.",
              "- Reference forms are classified, not fully resolved. Conditional references are not counted as broken links.",
              "- Decoded note tokens include only inline text/plain DocumentReference attachments, not all narrative fields. They overlap content encoded in raw JSON and cannot be added to bundle totals.",
              "- Minification preserves all fields but is not clinical normalization or evidence compression. Token counts exclude instructions, query, chat framing, and output reserve; context-window overflow requires those additional budgets.",
              "- Whole-cohort exploratory analysis is disclosed; future patient splits are not untouched external validation.",
              "", "## Common longitudinal observation candidates", "", "| Code | Display | Patients | Patients with ≥2 distinct instants |", "|---|---|---:|---:|"]
    for c in code_rows[:20]:
        lines.append(f"| {c['code']} | {c['display']} | {c['patients']} | {c['patients_with_multiple_instants']} |")
    lines += ["", "Counts alone do not establish clinical comparability or answerability. Review statuses, units, scope, and source fields before labeling questions.",
              "", "## Reproduction", "", "```sh", "python -m data_eda.eda", "```", "",
              "See summary.json for tokenizer, package versions, source/script hashes, denominators, statuses, and threshold counts; patients.csv, resources.csv, observation-codes.csv, and collisions.json provide drill-down data.", ""]
    (OUT / "README.md").write_text("\n".join(lines))
    print(json.dumps(summary, indent=2))
    print(f"EDA artifacts: {OUT}")


if __name__ == "__main__":
    main()
