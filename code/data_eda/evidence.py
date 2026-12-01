import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime
from decimal import Decimal
from pathlib import Path


def pointer_get(document, pointer):
    """Resolve RFC 6901 pointers; reject malformed escapes and array indices."""
    if pointer == "":
        return document
    if not pointer.startswith("/"):
        raise ValueError("JSON Pointer must start with /")
    for token in pointer[1:].split("/"):
        if re.search(r"~(?![01])", token):
            raise ValueError("Invalid JSON Pointer escape")
        token = token.replace("~1", "/").replace("~0", "~")
        if isinstance(document, list):
            if not re.fullmatch(r"0|[1-9][0-9]*", token):
                raise ValueError("Invalid JSON Pointer array index")
            document = document[int(token)]
        else:
            document = document[token]
    return document


def instant(value):
    if not isinstance(value, str) or "T" not in value:
        raise ValueError("A complete effectiveDateTime is required")
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("effectiveDateTime must include a timezone")
    return result


class Snapshot:
    def __init__(self, path, expected_sha256):
        self.path = str(path)
        raw = Path(path).read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        if self.sha256 != expected_sha256:
            raise ValueError("Source snapshot SHA-256 mismatch")
        self.document = json.loads(raw)
        if self.document.get("resourceType") != "Bundle":
            raise ValueError("Expected a FHIR Bundle")
        self.entries = self.document.get("entry", [])
        self.by_url = defaultdict(list)
        for i, entry in enumerate(self.entries):
            if entry.get("fullUrl"):
                self.by_url[entry["fullUrl"]].append(i)

    def resolve(self, reference, resource_type):
        indices = self.by_url.get(reference, [])
        if len(indices) != 1:
            raise ValueError("Missing, unsupported, or ambiguous fullUrl reference")
        i = indices[0]
        if self.entries[i]["resource"]["resourceType"] != resource_type:
            raise ValueError("Reference target has incorrect resource type")
        return i

    def locator(self, i, field):
        pointer = f"/entry/{i}/resource/{field}"
        return {"pointer": pointer, "value": pointer_get(self.document, pointer)}


def extract_observations(snapshot, query):
    """Keep every eligible exact-code occurrence; record every exclusion."""
    patient_i = snapshot.resolve(query["patient_full_url"], "Patient")
    evidence, excluded = [], []
    for i, entry in enumerate(snapshot.entries):
        r = entry["resource"]
        if r["resourceType"] != "Observation":
            continue
        codings = r.get("code", {}).get("coding", [])
        matches = [j for j, c in enumerate(codings)
                   if (c.get("system"), c.get("code")) == (query["system"], query["code"])]
        if not matches:
            continue
        try:
            if snapshot.resolve(r.get("subject", {}).get("reference"), "Patient") != patient_i:
                raise ValueError("Observation belongs to a different patient")
            if r.get("status") != "final":
                raise ValueError("Only final observations supported in this milestone")
            instant(r.get("effectiveDateTime"))
            q = r.get("valueQuantity", {})
            value = q.get("value")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("Exact numeric valueQuantity required")
            if not Decimal(str(value)).is_finite() or "comparator" in q:
                raise ValueError("Censored or nonfinite quantities cannot be subtracted")
            if q.get("system") != "http://unitsofmeasure.org" or not q.get("code"):
                raise ValueError("UCUM quantity code required")
            encounter_i = snapshot.resolve(r.get("encounter", {}).get("reference"), "Encounter")
            encounter = snapshot.entries[encounter_i]["resource"]
            if snapshot.resolve(encounter.get("subject", {}).get("reference"), "Patient") != patient_i:
                raise ValueError("Encounter belongs to a different patient")
        except ValueError as error:
            excluded.append({"pointer": f"/entry/{i}/resource", "reason": str(error)})
            continue
        fields = ["id", "status", f"code/coding/{matches[0]}/system",
                  f"code/coding/{matches[0]}/code", "subject/reference", "encounter/reference",
                  "effectiveDateTime", "valueQuantity/value", "valueQuantity/system", "valueQuantity/code"]
        for field in ("valueQuantity/unit", "meta/versionId", "method", "specimen", "bodySite"):
            try:
                snapshot.locator(i, field)
            except (KeyError, TypeError):
                continue
            fields.append(field)
        evidence.append({
            "id": f"e{i}", "entry_index": i, "resource_id": r["id"], "full_url": entry["fullUrl"],
            "patient_entry": patient_i, "encounter_entry": encounter_i,
            "system": query["system"], "code": query["code"],
            "value": str(value), "unit_system": q["system"], "unit_code": q["code"],
            "time": r["effectiveDateTime"], "status": r["status"],
            "comparison_context": {k: r.get(k) for k in ("method", "specimen", "bodySite")},
            "fields": {field: snapshot.locator(i, field) for field in fields},
        })
    evidence.sort(key=lambda e: (instant(e["time"]), e["entry_index"]))
    return evidence, excluded


def compare(evidence):
    """Subtract only unique endpoints in one strictly matching recorded series."""
    if len(evidence) < 2:
        return {"status": "insufficient", "reason": "Fewer than two eligible observations"}
    signatures = {(e["patient_entry"], e["system"], e["code"], e["unit_system"], e["unit_code"],
                   json.dumps(e["comparison_context"], sort_keys=True)) for e in evidence}
    if len(signatures) != 1:
        return {"status": "insufficient", "reason": "Mixed patient, code, unit, or recorded measurement context"}
    ordered = sorted(evidence, key=lambda e: instant(e["time"]))
    first, last = ordered[0], ordered[-1]
    for endpoint in (first, last):
        if sum(instant(e["time"]) == instant(endpoint["time"]) for e in evidence) != 1:
            return {"status": "insufficient", "reason": "Endpoint timestamp is not unique"}
    delta = Decimal(last["value"]) - Decimal(first["value"])
    return {"id": "c_endpoint", "status": "computed", "operation": "last_minus_first_v1",
            "evidence_ids": [first["id"], last["id"]],
            "selection_evidence_ids": [e["id"] for e in ordered],
            "delta": str(delta), "unit_code": first["unit_code"],
            "text": (f"Recorded values for {first['system']}|{first['code']}: "
                     f"{first['value']} {first['unit_code']} at {first['time']} [{first['id']}] and "
                     f"{last['value']} {last['unit_code']} at {last['time']} [{last['id']}]. "
                     f"Latest minus earliest = {delta} {first['unit_code']}.")}


def discrepancies(evidence):
    groups = defaultdict(list)
    for e in evidence:
        key = (instant(e["time"]), e["patient_entry"], e["encounter_entry"],
               e["system"], e["code"], e["unit_system"], e["unit_code"],
               json.dumps(e["comparison_context"], sort_keys=True))
        groups[key].append(e)
    return [{"id": f"c_discrepancy_{i}", "kind": "same_time_different_values",
             "time": group[0]["time"], "evidence_ids": [e["id"] for e in group],
             "text": "Different recorded values at the same time and encounter; retained without reconciliation."}
            for i, group in enumerate(groups.values())
            if len({Decimal(e["value"]) for e in group}) > 1]


def make_graph(snapshot, evidence, claim, conflicts):
    nodes, edges = {}, []
    for e in evidence:
        nodes[e["id"]] = {"id": e["id"], "kind": "evidence", "label": f"{e['value']} {e['unit_code']} at {e['time']}"}
        for i in (e["entry_index"], e["patient_entry"], e["encounter_entry"]):
            r = snapshot.entries[i]["resource"]
            nodes[f"r{i}"] = {"id": f"r{i}", "kind": "source_resource",
                              "label": f"{r['resourceType']}/{r['id']}",
                              "pointer": f"/entry/{i}/resource"}
        edges.append({"source": e["id"], "target": f"r{e['entry_index']}", "type": "extracted_from"})
        for field, target in (("subject", e["patient_entry"]), ("encounter", e["encounter_entry"])):
            edges.append({"source": f"r{e['entry_index']}", "target": f"r{target}",
                          "type": field, "locator": e["fields"][f"{field}/reference"]})
        edges.append({"source": f"r{e['encounter_entry']}", "target": f"r{e['patient_entry']}",
                      "type": "subject", "locator": snapshot.locator(e["encounter_entry"], "subject/reference")})
    for c in ([claim] if claim["status"] == "computed" else []) + conflicts:
        nodes[c["id"]] = {"id": c["id"], "kind": "claim", "label": c["text"]}
        edges.extend({"source": c["id"], "target": e, "type": "derived_from"} for e in c["evidence_ids"])
        edges.extend({"source": c["id"], "target": e, "type": "selection_scope"}
                     for e in c.get("selection_evidence_ids", []))
    unique_edges = {json.dumps(e, sort_keys=True): e for e in edges}
    return {"nodes": list(nodes.values()), "edges": list(unique_edges.values())}


def build_pack(snapshot, query):
    evidence, excluded = extract_observations(snapshot, query)
    claim = compare(evidence)
    conflicts = discrepancies(evidence)
    return {
        "schema_version": "icr-evidence-v1",
        "source": {"path": snapshot.path, "sha256": snapshot.sha256}, "query": query,
        "coverage": {"bundle_entries_scanned": len(snapshot.entries),
                     "eligible_observations": len(evidence), "excluded_matching_observations": excluded,
                     "scope": "All exact-code observations in this snapshot; final exact quantities with resolved patient/encounter only"},
        "evidence": evidence, "endpoint_comparison": claim, "discrepancies": conflicts,
        "limitations": ["Endpoint arithmetic does not establish a monotonic trend, diagnosis, or cause.",
                        "Matching recorded codes/units/context does not establish clinical interchangeability; absent method/specimen is unknown.",
                        "All eligible measurements are retained; no token-budget routing or compression has been evaluated."],
        "graph": make_graph(snapshot, evidence, claim, conflicts),
    }


def verify_pack(pack, source_path=None):
    """Check the pinned bytes and reproduce all evidence, claims, and graph edges."""
    snapshot = Snapshot(source_path or pack["source"]["path"], pack["source"]["sha256"])
    snapshot.path = pack["source"]["path"]
    for e in pack["evidence"]:
        for field in e["fields"].values():
            if pointer_get(snapshot.document, field["pointer"]) != field["value"]:
                raise ValueError("Source field mismatch")
    if build_pack(snapshot, pack["query"]) != pack:
        raise ValueError("Evidence pack does not reproduce from the source and query")
    return {"status": "passed", "source_sha256": snapshot.sha256,
            "observations_verified": len(pack["evidence"]),
            "field_locators_verified": sum(len(e["fields"]) for e in pack["evidence"]),
            "scope": "Snapshot integrity, deterministic extraction/selection/arithmetic/graph; not clinical validation"}


def render_markdown(pack):
    claim = pack["endpoint_comparison"]
    lines = ["# Source-grounded observation comparison", "", pack["query"]["question"], "",
             claim.get("text", "Comparison unavailable: " + claim.get("reason", "")), "",
             "## Recorded series", "", "| Evidence | Time | Value | Exact value pointer |",
             "|---|---|---|---|"]
    for e in pack["evidence"]:
        lines.append(f"| {e['id']} | {e['time']} | {e['value']} {e['unit_code']} | `{e['fields']['valueQuantity/value']['pointer']}` |")
    lines.extend(["", "## Discrepancies", ""])
    for c in pack["discrepancies"]:
        lines.append(f"- {c['time']}: {c['text']} [{', '.join(c['evidence_ids'])}]")
    if not pack["discrepancies"]:
        lines.append("No same-time/different-value groups detected among eligible observations.")
    lines.extend(["", "## Scope", "", json.dumps(pack["coverage"], indent=2), ""])
    lines.extend(f"- {text}" for text in pack["limitations"])
    lines.extend(["", f"Source: `{pack['source']['path']}`", f"SHA-256: `{pack['source']['sha256']}`", "",
                  "## Evidence graph", "", "```mermaid", "flowchart TD"])
    for node in pack["graph"]["nodes"]:
        label = node["label"].replace('"', "'").replace("\n", " ")
        lines.append(f'  {node["id"]}["{label}"]')
    for edge in pack["graph"]["edges"]:
        lines.append(f"  {edge['source']} -->|{edge['type']}| {edge['target']}")
    lines.extend(["```", ""])
    return "\n".join(lines)
