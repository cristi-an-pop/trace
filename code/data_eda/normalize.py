import base64
import copy
import json
from collections import Counter

from .evidence import pointer_get


SUPPORTED = {
    "Patient",
    "Encounter",
    "Observation",
    "Condition",
    "MedicationRequest",
    "Medication",
    "AllergyIntolerance",
}
SUPPORTED_V1 = SUPPORTED
BILLING_ADMIN_TYPES = {"ExplanationOfBenefit", "Claim", "Provenance"}
SUPPORTED_V2 = SUPPORTED_V1 | {
    "Procedure",
    "DiagnosticReport",
    "MedicationAdministration",
    "Immunization",
    "CarePlan",
    "DocumentReference",
    "ImagingStudy",
    "Device",
    "CareTeam",
    "SupplyDelivery",
}
OMITTED_FIELDS = {"meta", "text"}
URI_HOIST_FIELDS = frozenset({"system", "url", "profile"})
MAX_DECODED_ATTACHMENT_BYTES = 512 * 1024

URI_PREFIXES = {
    "cond_clin": "http://terminology.hl7.org/CodeSystem/condition-clinical",
    "cond_ver": "http://terminology.hl7.org/CodeSystem/condition-ver-status",
    "cond_cat": "http://terminology.hl7.org/CodeSystem/condition-category",
    "obs_cat": "http://terminology.hl7.org/CodeSystem/observation-category",
    "allergy_clin": "http://terminology.hl7.org/CodeSystem/allergyintolerance-clinical",
    "allergy_ver": "http://terminology.hl7.org/CodeSystem/allergyintolerance-verification",
    "v3_act": "http://terminology.hl7.org/CodeSystem/v3-ActCode",
    "diag_cat": "http://terminology.hl7.org/CodeSystem/v2-0074",
    "hl7cs": "http://terminology.hl7.org/CodeSystem/",
    "rxnorm": "http://www.nlm.nih.gov/research/umls/rxnorm",
    "loinc": "http://loinc.org",
    "snomed": "http://snomed.info/sct",
    "ucum": "http://unitsofmeasure.org",
    "cvx": "http://hl7.org/fhir/sid/cvx",
    "icd10": "http://hl7.org/fhir/sid/icd-10-cm",
    "npi": "http://hl7.org/fhir/sid/us-npi",
    "uscore": "http://hl7.org/fhir/us/core/",
    "fhir": "http://hl7.org/fhir/",
}
_URI_ITEMS_BY_LEN = sorted(URI_PREFIXES.items(), key=lambda item: -len(item[1]))


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _escape_pointer_token(token):
    return token.replace("~", "~0").replace("/", "~1")


def _is_safe_text_content_type(content_type):
    return isinstance(content_type, str) and content_type.strip().lower().startswith("text/")


def _decode_single_attachment(attachment, rel_field, base, decoded, invalid):
    if not isinstance(attachment, dict) or "data" not in attachment:
        return
    content_type = attachment.get("contentType", "")
    if not _is_safe_text_content_type(content_type):
        return
    pointer = f"{base}/{rel_field}"
    try:
        raw_bytes = base64.b64decode(attachment["data"], validate=True)
        if len(raw_bytes) > MAX_DECODED_ATTACHMENT_BYTES:
            invalid.append({"pointer": pointer, "reason": "Decoded attachment exceeds 512 KiB limit"})
            return
        text = raw_bytes.decode("utf-8")
    except (ValueError, UnicodeError, TypeError):
        invalid.append({"pointer": pointer, "reason": "Invalid base64/UTF-8 text/* attachment"})
    else:
        decoded.append({
            "field": rel_field,
            "pointer": pointer,
            "contentType": content_type,
            "text": text,
        })


def _decode_text_attachments(resource, base):
    """Losslessly decode UTF-8 text/* Base64 FHIR Attachment payloads while preserving raw RFC 6901 pointers."""
    decoded, invalid = [], []
    content = resource.get("content")
    if isinstance(content, list):
        for k, item in enumerate(content):
            if isinstance(item, dict):
                _decode_single_attachment(
                    item.get("attachment"),
                    f"content/{k}/attachment/data",
                    base,
                    decoded,
                    invalid,
                )
    elif isinstance(content, dict):
        _decode_single_attachment(content, "content/data", base, decoded, invalid)

    presented = resource.get("presentedForm")
    if isinstance(presented, list):
        for k, item in enumerate(presented):
            _decode_single_attachment(item, f"presentedForm/{k}/data", base, decoded, invalid)
    return decoded, invalid


# Backward-compatible alias used by external callers.
_decode_docref_attachments = _decode_text_attachments


def project(snapshot, schema="v1", supported_types=None):
    if schema not in {"v1", "v2"}:
        raise ValueError(f"Unsupported projection schema: {schema}")
    is_v1_default = schema == "v1" and supported_types is None
    active_types = (
        set(supported_types)
        if supported_types is not None
        else (SUPPORTED_V2 if schema == "v2" else SUPPORTED_V1)
    )
    units, excluded, omitted = [], [], []
    raw_type_counts = Counter()
    for i, entry in enumerate(snapshot.entries):
        resource = entry["resource"]
        rtype = resource["resourceType"]
        raw_type_counts[rtype] += 1
        base = f"/entry/{i}/resource"
        if rtype not in active_types:
            excluded.append({"pointer": base, "resource_type": rtype})
            continue
        fields = {k: v for k, v in resource.items() if k not in OMITTED_FIELDS}
        locators = {
            k: {"pointer": base + "/" + _escape_pointer_token(k), "value": v}
            for k, v in fields.items()
        }
        unit = {
            "id": f"e{i}",
            "entry_index": i,
            "full_url": entry.get("fullUrl"),
            "resource_version": resource.get("meta", {}).get("versionId"),
            "fields": fields,
            "locators": locators,
        }
        if schema == "v2":
            decoded, invalid = _decode_text_attachments(resource, base)
            if decoded:
                unit["decoded_attachments"] = decoded
            omitted.extend(invalid)
        units.append(unit)
        omitted.extend(
            {"pointer": base + "/" + k, "reason": "Excluded from structured view; available in original snapshot"}
            for k in sorted(OMITTED_FIELDS & resource.keys())
        )
    coverage = {
        "supported_types": sorted(active_types),
        "included_counts": dict(Counter(u["fields"]["resourceType"] for u in units)),
        "excluded_resources": excluded,
        "omitted_fields": omitted,
        "scope": "Structured view only. Excluded resource types and narrative can contain relevant evidence. References are preserved, not universally resolved.",
    }
    if not is_v1_default:
        coverage["raw_bundle_type_counts"] = dict(raw_type_counts)
        coverage["excluded_counts"] = dict(Counter(e["resource_type"] for e in excluded))
        coverage["decoded_attachments_count"] = sum(len(u.get("decoded_attachments", [])) for u in units)
    return {
        "schema": "structured-projection-v1" if is_v1_default else "structured-projection-v2",
        "source": {"path": snapshot.path, "sha256": snapshot.sha256},
        "units": units,
        "coverage": coverage,
    }


def render_units(units):
    """Stable IDs and explicit fields are part of the model-facing token cost."""
    return "\n".join(compact({"evidence_id": u["id"], **u["fields"]}) for u in units)


def hoist_uris(value, used_prefixes, field_key=None):
    """Losslessly shorten known FHIR/clinical code-system URIs without mutating inputs."""
    if isinstance(value, str):
        if field_key in URI_HOIST_FIELDS:
            for alias, uri in _URI_ITEMS_BY_LEN:
                if value == uri:
                    used_prefixes.add(alias)
                    return f"{alias}:"
                if uri.endswith("/") and value.startswith(uri):
                    used_prefixes.add(alias)
                    return f"{alias}:{value[len(uri):]}"
        return value
    if isinstance(value, list):
        return [hoist_uris(item, used_prefixes, field_key=field_key) for item in value]
    if isinstance(value, dict):
        return {k: hoist_uris(v, used_prefixes, field_key=k) for k, v in value.items()}
    return value


def expand_uris(value, prefix_map, field_key=None):
    """Exact inverse of hoist_uris for round-trip verification."""
    if isinstance(value, str):
        if field_key in URI_HOIST_FIELDS and ":" in value:
            alias, rest = value.split(":", 1)
            if alias in prefix_map:
                uri = prefix_map[alias]
                if rest == "":
                    return uri
                if uri.endswith("/"):
                    return uri + rest
        return value
    if isinstance(value, list):
        return [expand_uris(item, prefix_map, field_key=field_key) for item in value]
    if isinstance(value, dict):
        return {k: expand_uris(v, prefix_map, field_key=k) for k, v in value.items()}
    return value


def infer_patient_ref(units):
    """Identify the single shared patient reference across units when unambiguous."""
    for unit in units:
        if unit["fields"].get("resourceType") == "Patient" and unit.get("full_url"):
            return unit["full_url"]
    refs = set()
    for unit in units:
        subject = unit["fields"].get("subject")
        if isinstance(subject, dict) and isinstance(subject.get("reference"), str):
            refs.add(subject["reference"])
    if len(refs) == 1:
        return next(iter(refs))
    return None


def _set_relative_field(container, rel_field, new_value):
    parts = rel_field.split("/")
    cur = container
    for token in parts[:-1]:
        if isinstance(cur, list):
            cur = cur[int(token)]
        elif isinstance(cur, dict):
            cur = cur[token]
        else:
            return
    last = parts[-1]
    if isinstance(cur, list):
        cur[int(last)] = new_value
    elif isinstance(cur, dict):
        cur[last] = new_value


def render_compressed_unit(unit, patient_ref=None):
    """Render one unit losslessly with URI hoisting, optional patient hoisting, and decoded notes."""
    fields = copy.deepcopy(unit["fields"])
    rtype = fields.pop("resourceType")
    hoisted_subject = False
    if patient_ref is not None and fields.get("subject") == {"reference": patient_ref}:
        fields.pop("subject")
        hoisted_subject = True
    for att in unit.get("decoded_attachments", []):
        _set_relative_field(fields, att["field"], att["text"])
    used_prefixes = set()
    compressed = hoist_uris(fields, used_prefixes)
    return rtype, f"{unit['id']}|{compact(compressed)}", used_prefixes, hoisted_subject


def render_compressed(units, patient_ref=None):
    """Render units using lossless prefix/patient hoisting and typed section headers."""
    if not units:
        return ""
    resolved_patient = patient_ref if patient_ref is not None else infer_patient_ref(units)
    used_prefixes = set()
    any_subject_hoisted = False
    grouped = {}
    for unit in units:
        rtype, line, unit_prefixes, subject_hoisted = render_compressed_unit(unit, resolved_patient)
        used_prefixes.update(unit_prefixes)
        any_subject_hoisted = any_subject_hoisted or subject_hoisted
        grouped.setdefault(rtype, []).append(line)
    lines = []
    if used_prefixes:
        prefix_pairs = ";".join(f"{alias}={URI_PREFIXES[alias]}" for alias in sorted(used_prefixes))
        lines.append(f"@prefixes {prefix_pairs}")
    if any_subject_hoisted and resolved_patient is not None:
        lines.append(f"@patient {resolved_patient}")
    for rtype, type_lines in grouped.items():
        lines.append(f"## {rtype}")
        lines.extend(type_lines)
    return "\n".join(lines)


def expand_compressed(text):
    """Parse render_compressed output back into expanded per-unit dictionaries."""
    if not text.strip():
        return {"prefixes": {}, "patient_ref": None, "units": []}
    prefix_map = {}
    patient_ref = None
    current_type = None
    units = []
    for raw_line in text.splitlines():
        if raw_line.startswith("@prefixes "):
            for pair in raw_line[len("@prefixes "):].split(";"):
                if "=" in pair:
                    alias, uri = pair.split("=", 1)
                    prefix_map[alias] = uri
        elif raw_line.startswith("@patient "):
            patient_ref = raw_line[len("@patient "):]
        elif raw_line.startswith("## "):
            current_type = raw_line[len("## "):]
        elif raw_line:
            if current_type is None or "|" not in raw_line:
                raise ValueError(f"Malformed compressed evidence line: {raw_line[:80]}")
            eid, payload = raw_line.split("|", 1)
            fields = expand_uris(json.loads(payload), prefix_map)
            restored = {"resourceType": current_type, **fields}
            units.append({"id": eid, "fields": restored})
    return {"prefixes": prefix_map, "patient_ref": patient_ref, "units": units}


def verify_projection(snapshot, projection):
    for unit in projection["units"]:
        for locator in unit["locators"].values():
            if pointer_get(snapshot.document, locator["pointer"]) != locator["value"]:
                raise ValueError("Projection source mismatch")
        for att in unit.get("decoded_attachments", []):
            raw_b64 = pointer_get(snapshot.document, att["pointer"])
            decoded = base64.b64decode(raw_b64, validate=True).decode("utf-8")
            if decoded != att["text"]:
                raise ValueError("Decoded attachment source mismatch")
    schema = "v2" if projection.get("schema") == "structured-projection-v2" else "v1"
    default_types = SUPPORTED_V2 if schema == "v2" else SUPPORTED_V1
    supported = set(projection["coverage"]["supported_types"])
    supported_arg = None if supported == default_types else supported
    if project(snapshot, schema=schema, supported_types=supported_arg) != projection:
        raise ValueError("Projection or coverage ledger does not reproduce")
    return sum(len(u["locators"]) for u in projection["units"])
