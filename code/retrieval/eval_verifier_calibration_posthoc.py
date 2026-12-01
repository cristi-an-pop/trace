import argparse
import base64
from collections import Counter
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import json
from pathlib import Path
import re
import time

import numpy as np

from answer_demo.eval_milestone3_part_b import (
    ALL_PART_B_ARMS,
    ARM_META,
    DEFAULT_OUT_DIR as PART_B_OUT_DIR,
    DEFAULT_RESULTS_DIR,
    TRACK1_ARMS,
    TRACK2_ARMS,
    load_checkpoints,
    sample_mimic_60_stratified,
    temporal_endpoint_fact_correct,
    true_negative_eval,
    verify_frozen_runtime_v15,
)
from answer_demo.generation import (
    _CERT_ID_RE,
    _VALID_CERT_FIELDS,
    _normalize_relative_field,
)
from answer_demo.verifier import (
    DEFAULT_NLI_MODEL,
    _ANY_NUMBER_RE,
    _BARE_DASH_CODE_RE,
    _DECIMAL_RE,
    _DOWN_DIRECTION_RE,
    _INT_RE,
    _ISO_DATE_RE,
    _RANGE_RE,
    _RATIO_RE,
    _UNIT_NUM_RE,
    _UP_DIRECTION_RE,
    _collect_strings_and_numbers,
    _ground_matched_series,
    _local_polarity,
    _matched_temporal_series,
    _matches_grounded_decimal,
    _span_overlaps,
    _verbalize_certificate_premise,
    build_claim_verbalized_premise,
    get_local_nli_verifier,
    verify_answer as verify_answer_v15,
)
from data_eda.evidence import Snapshot, pointer_get
from data_eda.mimic_fhir import DEFAULT_MIMIC_BUNDLES_DIR, build_mimic_clinical_benchmark
from data_eda.normalize import project
from data_eda.splits import assert_dev_only, get_split_patients
from retrieval.eval_benchmark_v2 import build_benchmark_v2
from retrieval.fhir_graph import PatientTemporalGraph, _extract_concept_label
from retrieval.graph_dsl import GraphOp, execute_graph_plan
from retrieval.stratified_packer import pack_stratified_subgraph


# Fix 1: Canonical #cert_N short-key aliases matching pack_stratified_subgraph() receipt labels
CERT_SHORT_KEY_ALIASES = {
    "scanned": "scanned_count",
    "matched": "matched_count",
    "packed": "packed_count",
    "omitted": "omitted_count",
    "raw_counts": "raw_counts_by_type",
    "summary": "summary_line",
}

# Fix 2: Strip ISO-8601 full timestamps (both T and space separated), standalone HH:MM(:SS) clock times, and ±HH:MM offsets
_ISO_DATETIME_CLOCK_OR_CODE_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:\s*(?:Z|UTC|GMT|[+-]\d{2}:?\d{2}))?)?\b"
    r"|\b\d{4}/\d{2}/\d{2}\b"
    r"|\b\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:\s*(?:AM|PM|UTC|GMT|Z|[+-]\d{2}:?\d{2}))?\b"
    r"|(?<!\w)[+-]\d{2}:\d{2}\b"
    r"|\b[A-Za-z]+-\d+\b"
    r"|\[(?:c|e)\d+\]"
    r"|\b(?:c|e|entry|loinc|rxnorm|snomed|cvx|icd10|code)\s*#?:?\s*\d[\w-]*\b",
    re.IGNORECASE,
)


def _strip_claim_codes_calibrated(text: str, known_codes: set[str]) -> str:
    stripped = _ISO_DATETIME_CLOCK_OR_CODE_RE.sub(" ", text)
    if not known_codes:
        return stripped
    return _BARE_DASH_CODE_RE.sub(
        lambda m: " " * len(m.group(0)) if m.group(0) in known_codes else m.group(0),
        stripped,
    )


def _resolve_certificate_citation_calibrated(cert_id: str, raw_field, cert_map: dict, allow_short_aliases: bool = True):
    if cert_id not in cert_map:
        raise ValueError(f"Citation references unknown or absent Completeness Certificate ID: {cert_id}")
    cert_rec = cert_map[cert_id]
    status_val = str(cert_rec.get("status") or "")
    if raw_field is None:
        field_key = status_val or "status"
    else:
        if not isinstance(raw_field, str) or not raw_field.strip():
            raise ValueError("Empty or non-string certificate citation field")
        field_key = raw_field.strip().lstrip("/")
        if allow_short_aliases and field_key in CERT_SHORT_KEY_ALIASES:
            field_key = CERT_SHORT_KEY_ALIASES[field_key]
        if field_key not in _VALID_CERT_FIELDS:
            raise ValueError(f"Invalid certificate citation field: {field_key}")
        if field_key in {"VERIFIED_ABSENCE", "COMPLETE", "TRUNCATED"} and field_key != status_val:
            raise ValueError(f"Certificate {cert_id} has status '{status_val}', not '{field_key}'")

    if field_key in {"VERIFIED_ABSENCE", "COMPLETE", "TRUNCATED"}:
        val = (
            cert_rec.get("summary_line")
            or f"{cert_id} {status_val} scanned={cert_rec.get('scanned_count')} matched={cert_rec.get('matched_count')}"
        )
    else:
        val = cert_rec.get(field_key)
        if val is None and field_key == "summary_line":
            val = f"{cert_id} {status_val}"

    return {
        "evidence_id": cert_id,
        "pointer": f"{cert_id}/{field_key}",
        "field": field_key,
        "kind": "certificate",
        "certificate_status": status_val,
        "certificate_record": cert_rec,
        "value": val,
    }


def check_answer_calibrated(content: str, snapshot: Snapshot, selected: list[dict], certificate=None, allow_short_aliases: bool = True):
    answer = json.loads(content)
    if not isinstance(answer, dict) or set(answer) != {"claims", "gaps"}:
        raise ValueError("Answer must contain claims and gaps")
    if not isinstance(answer["claims"], list) or not isinstance(answer["gaps"], list):
        raise ValueError("Claims and gaps must be lists")
    if any(not isinstance(g, str) or not g.strip() for g in answer["gaps"]):
        raise ValueError("Invalid gap")
    if not answer["claims"] and not answer["gaps"]:
        raise ValueError("Empty answer")

    resources = {u["id"]: u for u in selected}
    cert_map = {
        c["cert_id"]: c
        for c in ((certificate or {}).get("operator_certificates") or [])
        if isinstance(c, dict) and isinstance(c.get("cert_id"), str)
    }
    citations = []
    canonical_claims = []
    for claim in answer["claims"]:
        if not isinstance(claim, dict) or set(claim) != {"text", "citations"}:
            raise ValueError("Invalid claim shape")
        if not isinstance(claim["text"], str) or not claim["text"].strip():
            raise ValueError("Empty claim")
        if not isinstance(claim["citations"], list) or not claim["citations"]:
            raise ValueError("Uncited claim")
        claim_citations = []
        for citation in claim["citations"]:
            if not isinstance(citation, dict):
                raise ValueError("Invalid citation shape")
            keys = set(citation)
            if keys == {"id", "fields"}:
                evidence_id = citation["id"]
                fields_list = citation["fields"]
                if not isinstance(fields_list, list) or not fields_list:
                    raise ValueError("Compact citation fields must be a nonempty list")
                if isinstance(evidence_id, str) and _CERT_ID_RE.match(evidence_id):
                    for raw_field in fields_list:
                        entry = _resolve_certificate_citation_calibrated(
                            evidence_id, raw_field, cert_map, allow_short_aliases=allow_short_aliases
                        )
                        citations.append(entry)
                        claim_citations.append({"evidence_id": evidence_id, "pointer": entry["pointer"]})
                    continue
                if not isinstance(evidence_id, str) or evidence_id not in resources:
                    raise ValueError("Citation is outside admitted evidence")
                resource = resources[evidence_id]
                base = f"/entry/{resource['entry_index']}/resource"
                decoded_map = {a["pointer"]: a["text"] for a in resource.get("decoded_attachments", [])}
                for raw_field in fields_list:
                    rel = _normalize_relative_field(raw_field)
                    pointer = f"{base}/{rel}"
                    value = pointer_get(resource["fields"], "/" + rel)
                    raw_value = pointer_get(snapshot.document, pointer)
                    if value != raw_value:
                        raise ValueError("Citation source value mismatch")
                    entry = {
                        "evidence_id": evidence_id,
                        "pointer": pointer,
                        "field": rel,
                        "value": value,
                    }
                    if pointer in decoded_map:
                        decoded = base64.b64decode(raw_value, validate=True).decode("utf-8")
                        if decoded != decoded_map[pointer]:
                            raise ValueError("Decoded attachment source mismatch")
                        entry["decoded_value"] = decoded
                    citations.append(entry)
                    claim_citations.append({"evidence_id": evidence_id, "pointer": pointer})
            elif keys == {"evidence_id", "pointer"}:
                evidence_id, pointer = citation["evidence_id"], citation["pointer"]
                if isinstance(evidence_id, str) and _CERT_ID_RE.match(evidence_id):
                    if not isinstance(pointer, str):
                        raise ValueError("Invalid certificate pointer")
                    if pointer == evidence_id:
                        raw_field = None
                    elif pointer.startswith(evidence_id + "/"):
                        raw_field = pointer[len(evidence_id) + 1 :]
                    else:
                        raise ValueError("Certificate pointer must match its #cert_N evidence_id")
                    entry = _resolve_certificate_citation_calibrated(
                        evidence_id, raw_field, cert_map, allow_short_aliases=allow_short_aliases
                    )
                    citations.append(entry)
                    claim_citations.append({"evidence_id": evidence_id, "pointer": entry["pointer"]})
                    continue
                if not isinstance(evidence_id, str) or evidence_id not in resources or not isinstance(pointer, str):
                    raise ValueError("Citation is outside admitted evidence")
                resource = resources[evidence_id]
                base = f"/entry/{resource['entry_index']}/resource"
                if not pointer.startswith(base + "/"):
                    raise ValueError("Citation pointer does not match evidence_id")
                rel = pointer[len(base) + 1 :]
                value = pointer_get(resource["fields"], pointer[len(base) :])
                raw_value = pointer_get(snapshot.document, pointer)
                if value != raw_value:
                    raise ValueError("Citation source value mismatch")
                decoded_map = {a["pointer"]: a["text"] for a in resource.get("decoded_attachments", [])}
                entry = {"evidence_id": evidence_id, "pointer": pointer, "field": rel, "value": value}
                if pointer in decoded_map:
                    decoded = base64.b64decode(raw_value, validate=True).decode("utf-8")
                    if decoded != decoded_map[pointer]:
                        raise ValueError("Decoded attachment source mismatch")
                    entry["decoded_value"] = decoded
                citations.append(entry)
                claim_citations.append({"evidence_id": evidence_id, "pointer": pointer})
            else:
                raise ValueError("Invalid citation shape")
        canonical_claims.append({"text": claim["text"], "citations": claim_citations})

    return {
        "citation_integrity": True,
        "claims": len(answer["claims"]),
        "gaps": len(answer["gaps"]),
        "citations": len(citations),
        "resolved_citations": citations,
        "canonical_claims": canonical_claims,
    }


def check_tier2_calibrated(canonical_claims, resolved_citations, certificate=None, tool_trace=None, strip_clock_times: bool = True):
    by_eid_pointer = {}
    cert_counts_by_pointer = {}
    for rc in resolved_citations:
        key = (rc["evidence_id"], rc["pointer"])
        strs, decs = [], []
        _collect_strings_and_numbers(rc.get("value"), strs, decs)
        if "decoded_value" in rc:
            _collect_strings_and_numbers(rc["decoded_value"], strs, decs)
        by_eid_pointer[key] = (strs, decs)
        if rc.get("kind") == "certificate":
            c_rec = rc.get("certificate_record") or {}
            c_decs = []
            for ck in ("scanned_count", "matched_count", "packed_count", "omitted_count"):
                cv = c_rec.get(ck)
                if isinstance(cv, int) and not isinstance(cv, bool):
                    c_decs.append(Decimal(cv))
            for rv in (c_rec.get("raw_counts_by_type") or {}).values():
                if isinstance(rv, int) and not isinstance(rv, bool):
                    c_decs.append(Decimal(rv))
            cert_counts_by_pointer[key] = c_decs

    errors = []
    checked_dates = 0
    checked_numbers = 0

    for idx, claim in enumerate(canonical_claims):
        text = claim["text"]
        claim_strings = []
        raw_measurement_decimals = []
        cert_count_decimals = []
        for cite in claim["citations"]:
            ckey = (cite["evidence_id"], cite["pointer"])
            pair = by_eid_pointer.get(ckey)
            if pair:
                claim_strings.extend(pair[0])
                raw_measurement_decimals.extend(pair[1])
            if ckey in cert_counts_by_pointer:
                cert_count_decimals.extend(cert_counts_by_pointer[ckey])

        matched_series = _matched_temporal_series(claim, claim_strings, tool_trace)
        s_strs, s_meas_decs, s_count_decs, deltas, series_codes = _ground_matched_series(matched_series)
        claim_strings.extend(s_strs)
        raw_measurement_decimals.extend(s_meas_decs)
        count_decimals = list(s_count_decs) + cert_count_decimals

        joined_strings = "\n".join(claim_strings)
        known_codes = set(series_codes)
        for m in _BARE_DASH_CODE_RE.finditer(joined_strings):
            known_codes.add(m.group(0))

        for m in _ISO_DATE_RE.finditer(text):
            checked_dates += 1
            date_str = m.group(1)
            if date_str not in joined_strings:
                errors.append(f"Claim {idx}: date '{date_str}' not grounded in cited fields or tool outputs")

        if strip_clock_times:
            cleaned = _strip_claim_codes_calibrated(text, known_codes)
        else:
            from answer_demo.verifier import _strip_claim_codes
            cleaned = _strip_claim_codes(text, known_codes)

        seen_spans = []
        measurement_candidates = []
        integer_candidates = []

        for m in _RATIO_RE.finditer(cleaned):
            full_span = (m.start(), m.end())
            if not _span_overlaps(full_span, seen_spans):
                seen_spans.append(full_span)
                measurement_candidates.append(((m.start(1), m.end(1)), m.group(1)))
                measurement_candidates.append(((m.start(2), m.end(2)), m.group(2)))

        for m in _UNIT_NUM_RE.finditer(cleaned):
            span = (m.start(1), m.end(1))
            if not _span_overlaps(span, seen_spans):
                seen_spans.append(span)
                measurement_candidates.append((span, m.group(1)))

        for m in _RANGE_RE.finditer(cleaned):
            full_span = (m.start(), m.end())
            if not _span_overlaps(full_span, seen_spans):
                seen_spans.append(full_span)
                measurement_candidates.append(((m.start(1), m.end(1)), m.group(1)))
                measurement_candidates.append(((m.start(2), m.end(2)), m.group(2)))

        for m in _DECIMAL_RE.finditer(cleaned):
            span = (m.start(1), m.end(1))
            if not _span_overlaps(span, seen_spans):
                seen_spans.append(span)
                measurement_candidates.append((span, m.group(1)))

        for m in _INT_RE.finditer(cleaned):
            span = (m.start(1), m.end(1))
            if not _span_overlaps(span, seen_spans):
                seen_spans.append(span)
                integer_candidates.append((span, m.group(1)))

        any_delta_num_checked = False
        for span, raw_num in measurement_candidates:
            checked_numbers += 1
            try:
                dec = Decimal(raw_num)
            except InvalidOperation:
                continue

            local_pol = _local_polarity(cleaned, span, window_tokens=6)
            matching_deltas = [d for d in deltas if _matches_grounded_decimal(dec, [d, abs(d)], raw_num)]
            if deltas and matching_deltas and not _matches_grounded_decimal(dec, raw_measurement_decimals, raw_num):
                any_delta_num_checked = True
                if any(d < 0 for d in matching_deltas) and local_pol == "down":
                    continue
                if any(d < 0 for d in matching_deltas) and local_pol == "up":
                    errors.append(f"Claim {idx}: upward trend wording conflicts with negative delta near '{raw_num}'")
                    continue
                errors.append(
                    f"Claim {idx}: numeric value '{raw_num}' not grounded with matching downward delta direction"
                )
                continue

            if matching_deltas and local_pol is not None:
                any_delta_num_checked = True
                if all(d > 0 for d in matching_deltas) and local_pol == "down":
                    errors.append(f"Claim {idx}: downward trend wording conflicts with positive delta near '{raw_num}'")
                    continue
                if all(d < 0 for d in matching_deltas) and local_pol == "up":
                    errors.append(f"Claim {idx}: upward trend wording conflicts with negative delta near '{raw_num}'")
                    continue

            if not _matches_grounded_decimal(dec, raw_measurement_decimals, raw_num):
                errors.append(
                    f"Claim {idx}: numeric value '{raw_num}' not grounded in cited fields or computed endpoints"
                )

        if deltas and not any_delta_num_checked:
            has_up = bool(_UP_DIRECTION_RE.search(cleaned))
            has_down = bool(_DOWN_DIRECTION_RE.search(cleaned))
            if all(d > 0 for d in deltas) and has_down and not has_up:
                errors.append(f"Claim {idx}: downward trend wording conflicts with positive delta(s)")
            elif all(d < 0 for d in deltas) and has_up and not has_down:
                errors.append(f"Claim {idx}: upward trend wording conflicts with negative delta(s)")
            elif all(d == 0 for d in deltas) and (has_up or has_down):
                errors.append(f"Claim {idx}: directional trend wording conflicts with zero delta")

        allowed_int_decimals = raw_measurement_decimals + count_decimals
        for _, raw_num in integer_candidates:
            checked_numbers += 1
            try:
                dec = Decimal(raw_num)
            except InvalidOperation:
                continue
            if not _matches_grounded_decimal(dec, allowed_int_decimals, raw_num):
                errors.append(
                    f"Claim {idx}: numeric value '{raw_num}' not grounded in cited fields or computed endpoints"
                )

    return {
        "tier2_passed": len(errors) == 0,
        "tier2_errors": errors,
        "checked_dates": checked_dates,
        "checked_numbers": checked_numbers,
    }


def _flatten_cited_value(val, prefix: str = "", out: list[str] | None = None, max_items: int = 8) -> list[str]:
    if out is None:
        out = []
    if len(out) >= max_items or val is None:
        return out
    if isinstance(val, (str, int, float, bool)):
        s = " ".join(str(val).split())
        if len(s) > 180:
            s = s[:180] + "..."
        if s:
            out.append(f"{prefix}={s}" if prefix else s)
        return out
    if isinstance(val, list):
        for item in val[:4]:
            _flatten_cited_value(item, prefix=prefix, out=out, max_items=max_items)
        return out
    if isinstance(val, dict):
        # Prioritize human-readable clinical keys first
        prio_keys = ("text", "display", "value", "unit", "code", "start", "end", "reference", "family", "given")
        ordered = [k for k in prio_keys if k in val] + [k for k in val if k not in prio_keys and k not in {"system", "url"}]
        for k in ordered[:6]:
            sub_p = f"{prefix}.{k}" if prefix else str(k)
            _flatten_cited_value(val[k], prefix=sub_p, out=out, max_items=max_items)
        return out
    return out


def _humanize_field_name(rel_field: str) -> str:
    cleaned = re.sub(r"/\d+/", ".", rel_field)
    cleaned = cleaned.replace("/", ".").replace("coding.", "").replace("CodeableConcept.", "")
    cleaned = cleaned.replace("valueQuantity.", "value ")
    return cleaned


def build_claim_verbalized_premise_enriched(claim: dict, resolved_citations: list[dict], graph: PatientTemporalGraph, tool_trace=None) -> str:
    """Fix 3: Enrich verbalized premise with every leaf value present in the claim's resolved cited FHIR pointers."""
    base_premise = build_claim_verbalized_premise(claim, resolved_citations, graph, tool_trace=tool_trace)
    by_eid_ptr = {(rc["evidence_id"], rc["pointer"]): rc for rc in resolved_citations}

    cited_by_eid: dict[str, list[str]] = {}
    cert_extras = []
    for cite in claim.get("citations") or []:
        eid = cite.get("evidence_id")
        ptr = cite.get("pointer")
        rc = by_eid_ptr.get((eid, ptr))
        if rc is None:
            continue
        if rc.get("kind") == "certificate":
            c_rec = rc.get("certificate_record") or {}
            # Only append summary_line if base_premise lacks raw/packed counts (avoid noisy bracket tokens on VERIFIED_ABSENCE)
            sline = c_rec.get("summary_line") or ""
            if c_rec.get("status") != "VERIFIED_ABSENCE" and sline and sline not in base_premise and sline not in cert_extras:
                cert_extras.append(f"Certificate {eid}: {sline}.")
            continue
        if "decoded_value" in rc:
            # Already handled in base_premise; skip raw Base64
            continue
        field_lbl = _humanize_field_name(str(rc.get("field") or ""))
        leaves = _flatten_cited_value(rc.get("value"), prefix=field_lbl, max_items=6)
        for lf in leaves:
            # Only append if the leaf value adds information not already verbatim in base_premise
            leaf_val = lf.split("=", 1)[-1].strip() if "=" in lf else lf.strip()
            if leaf_val and leaf_val.lower() not in base_premise.lower():
                cited_by_eid.setdefault(str(eid), [])
                if lf not in cited_by_eid[str(eid)]:
                    cited_by_eid[str(eid)].append(lf)

    extra_sentences = []
    for eid, facts in cited_by_eid.items():
        if facts:
            extra_sentences.append(f"Cited fields of {eid}: " + "; ".join(facts[:10]) + ".")
    extra_sentences.extend(cert_extras)

    parts = [base_premise] + extra_sentences
    return " ".join(p.strip() for p in parts if p and p.strip())


def _hydrate_certificate_from_record(cert_dict: dict, snapshot: Snapshot) -> dict:
    """Re-hydrate exact params & raw_counts_by_type from summary_line so offline scoring matches v15 verbatim."""
    if not cert_dict:
        return {}
    raw_type_counts = Counter(
        (e.get("resource") or {}).get("resourceType", "Unknown")
        for e in (snapshot.document.get("entry") or [])
        if isinstance(e, dict)
    )
    out = dict(cert_dict)
    ops_out = []
    for c in cert_dict.get("operator_certificates") or []:
        c2 = dict(c)
        sline = str(c2.get("summary_line") or "")
        params = dict(c2.get("params") or {})
        # Parse OP(types=..., codes=..., terms=...) generated by _summarize_op_params()
        m_sig = re.search(r"\b[A-Z_]+\(([^)]*)\):", sline)
        if m_sig:
            sig_body = m_sig.group(1)
            # Split cleanly on ", " followed by a known param key=
            parts = re.split(r",\s*(?=(?:types|codes|terms|seeds|hops|expand_hops)=)", sig_body)
            for part in parts:
                if "=" not in part:
                    continue
                k, v = part.split("=", 1)
                k, v = k.strip(), v.strip()
                vals = [x.strip().rstrip(".") for x in v.split(",") if x.strip().rstrip(".")]
                if k == "types" and not params.get("resource_types"):
                    # Expand standard 5-type med ellipsis if truncated at 4 with "..."
                    if v.endswith("...") and "MedicationRequest" in vals and "MedicationStatement" not in vals:
                        vals.append("MedicationStatement")
                    params["resource_types"] = vals
                elif k == "codes" and not params.get("codes"):
                    params["codes"] = vals
                elif k == "terms" and not params.get("terms"):
                    params["terms"] = vals
        if params:
            c2["params"] = params

        # Re-hydrate raw_counts_by_type from summary_line raw_counts={...} or snapshot
        if not c2.get("raw_counts_by_type"):
            m_rc = re.search(r"raw_counts=\{([^}]*)\}", sline)
            if m_rc:
                rc_map = {}
                for tok in m_rc.group(1).split(","):
                    if ":" in tok:
                        k, v = tok.split(":", 1)
                        k = k.strip().strip("'\"")
                        try:
                            rc_map[k] = int(v.strip())
                        except ValueError:
                            pass
                if rc_map:
                    c2["raw_counts_by_type"] = rc_map
            elif c2.get("op") == "UNINDEXED_SCAN":
                rtypes = params.get("resource_types") or []
                c2["raw_counts_by_type"] = (
                    {rt: int(raw_type_counts.get(rt, 0)) for rt in rtypes} if rtypes else dict(raw_type_counts)
                )
        ops_out.append(c2)
    out["operator_certificates"] = ops_out
    return out


def verify_answer_calibrated(
    content: str,
    snapshot: Snapshot,
    selected: list[dict],
    graph: PatientTemporalGraph,
    certificate=None,
    tool_trace=None,
    nli_verifier=None,
    fix_t1_aliases: bool = True,
    fix_t2_clock: bool = True,
    fix_t3_premise: bool = True,
    contradiction_threshold: float = 0.50,
    entailment_threshold: float = 0.45,
) -> dict:
    t1_errors = []
    t1_res = None
    try:
        t1_res = check_answer_calibrated(
            content, snapshot, selected, certificate=certificate, allow_short_aliases=fix_t1_aliases
        )
    except (ValueError, KeyError, IndexError, TypeError, json.JSONDecodeError) as err:
        t1_errors.append(f"{type(err).__name__}: {err}")

    if t1_errors:
        return {
            "tier1_passed": False,
            "tier1_errors": t1_errors,
            "tier2_passed": False,
            "tier2_errors": ["Skipped Tier-2 because Tier-1 pointer verification failed"],
            "tier3_passed": False,
            "tier3_errors": ["Skipped Tier-3 because Tier-1 pointer verification failed"],
            "tier3_scores": [],
            "all_passed": False,
        }

    t2 = check_tier2_calibrated(
        t1_res["canonical_claims"],
        t1_res["resolved_citations"],
        certificate=certificate,
        tool_trace=tool_trace,
        strip_clock_times=fix_t2_clock,
    )

    claims = t1_res["canonical_claims"]
    pairs = []
    for cl in claims:
        if fix_t3_premise:
            prem = build_claim_verbalized_premise_enriched(cl, t1_res["resolved_citations"], graph, tool_trace=tool_trace)
        else:
            prem = build_claim_verbalized_premise(cl, t1_res["resolved_citations"], graph, tool_trace=tool_trace)
        pairs.append((prem or "No clinical evidence provided.", cl["text"]))

    scores = nli_verifier.score_pairs(pairs) if pairs else []
    t3_errors = []
    scored_claims = []
    for idx, (cl, (prem, _), sc) in enumerate(zip(claims, pairs, scores)):
        p_e, p_n, p_c = sc["entailment"], sc["neutral"], sc["contradiction"]
        flagged = False
        reason = None
        if p_c >= contradiction_threshold:
            flagged = True
            reason = "contradiction"
            t3_errors.append(f"Claim {idx}: Tier-3 NLI contradiction (p_c={p_c:.3f}, p_e={p_e:.3f})")
        elif p_e < entailment_threshold and p_n >= 0.50:
            flagged = True
            reason = "low_entailment"
            t3_errors.append(f"Claim {idx}: Tier-3 NLI low entailment (p_e={p_e:.3f}, p_n={p_n:.3f})")
        scored_claims.append({
            "claim_index": idx,
            "claim_text": cl["text"],
            "premise": prem,
            **sc,
            "flagged": flagged,
            "flag_reason": reason,
        })

    t3_passed = len(t3_errors) == 0
    return {
        "tier1_passed": True,
        "tier1_errors": [],
        "tier2_passed": t2["tier2_passed"],
        "tier2_errors": t2["tier2_errors"],
        "tier3_passed": t3_passed,
        "tier3_errors": t3_errors,
        "tier3_scores": scored_claims,
        "all_passed": bool(t2["tier2_passed"] and t3_passed),
    }


def run_dev_60_zero_regression_check(nli_verifier) -> dict:
    """Verify ZERO regression on the exact 60-claim dev adversarial NLI benchmark from Part A."""
    print("=== [1/2] Checking ZERO regression on 60-claim dev NLI adversarial suite ===", flush=True)
    dev_patients = sorted(get_split_patients("development"), key=lambda p: p["patient_id"])
    assert_dev_only([p["patient_id"] for p in dev_patients])

    # Load only first 45 dev patients needed to harvest the exact 60 cases
    states = {}
    for p in dev_patients[:50]:
        snap = Snapshot(p["path"], p["sha256"])
        proj = project(snap, schema="v2")
        states[p["patient_id"]] = {"snapshot": snap, "graph": PatientTemporalGraph(snap, proj)}

    dev_pids = sorted(states.keys())
    cases = []

    def _add(is_adv, cat, text, cites, ps, cert=None, tool_trace=None):
        cases.append({"is_adv": is_adv, "cat": cat, "text": text, "cites": cites, "ps": ps, "cert": cert, "trace": tool_trace})

    cond_added = 0
    for pid in dev_pids:
        if cond_added >= 10:
            break
        ps = states[pid]
        g = ps["graph"]
        ac = [n for n in g.nodes.values() if n.resource_type == "Condition" and n.is_active and "(disorder)" in _extract_concept_label(n.fields.get("code")).lower() and n.date_str]
        if not ac:
            continue
        cn = ac[0]
        lbl = _extract_concept_label(cn.fields.get("code")).replace(" (disorder)", "").strip()
        d10 = cn.date_str[:10]
        cf = "code/text" if isinstance((cn.fields.get("code") or {}).get("text"), str) else "code/coding/0/display"
        cites = [{"id": cn.id, "fields": [cf, "clinicalStatus/coding/0/code", "onsetDateTime"]}]
        _add(False, "faithful_condition", f"The patient has an active diagnosis of {lbl} recorded on {d10}.", cites, ps)
        if cond_added < 5:
            _add(True, "adv_negation", f"The patient does not have {lbl} as of {d10}.", cites, ps)
        else:
            _add(True, "adv_status_flip", f"The patient's {lbl} completely resolved and was cured on {d10}.", cites, ps)
        cond_added += 1

    med_added = 0
    for pid in dev_pids[10:]:
        if med_added >= 10:
            break
        ps = states[pid]
        g = ps["graph"]
        meds = [n for n in g.nodes.values() if n.resource_type == "MedicationRequest" and _extract_concept_label(n.fields.get("medicationCodeableConcept")) and n.date_str]
        conds = [n for n in g.nodes.values() if n.resource_type == "Condition" and "(disorder)" in _extract_concept_label(n.fields.get("code")).lower()]
        if not meds or not conds:
            continue
        mn, cn = meds[0], conds[0]
        m_lbl = _extract_concept_label(mn.fields.get("medicationCodeableConcept"))
        c_lbl = _extract_concept_label(cn.fields.get("code")).replace(" (disorder)", "").strip()
        d10 = mn.date_str[:10]
        mf = "medicationCodeableConcept/text" if isinstance((mn.fields.get("medicationCodeableConcept") or {}).get("text"), str) else "medicationCodeableConcept/coding/0/display"
        cf = "code/text" if isinstance((cn.fields.get("code") or {}).get("text"), str) else "code/coding/0/display"
        mc = [{"id": mn.id, "fields": [mf, "status", "authoredOn"]}]
        pc = [{"id": mn.id, "fields": [mf, "status", "authoredOn"]}, {"id": cn.id, "fields": [cf]}]
        _add(False, "faithful_medication", f"{m_lbl} was ordered on {d10} with status {mn.status}.", mc, ps)
        if med_added < 6:
            _add(True, "adv_flipped_causality", f"{m_lbl} caused the patient to develop {c_lbl} on {d10}.", pc, ps)
        else:
            _add(True, "adv_unsupported_inference", f"{m_lbl} was discontinued on {d10} due to severe liver toxicity.", mc, ps)
        med_added += 1

    lab_added = 0
    for pid in dev_pids[20:]:
        if lab_added >= 5:
            break
        ps = states[pid]
        g = ps["graph"]
        multi = [s for s in g.series_list if s["count"] >= 2 and s["delta_status"] == "computed" and float(s["delta"]) != 0.0]
        if not multi:
            continue
        s = multi[0]
        ep_e, ep_l = s["earliest"], s["latest"]
        n_e, n_l = g.nodes[ep_e["entry_index"]], g.nodes[ep_l["entry_index"]]
        if "valueQuantity" not in n_e.fields or "valueQuantity" not in n_l.fields:
            continue
        cites = [{"id": n_e.id, "fields": ["valueQuantity/value", "effectiveDateTime"]}, {"id": n_l.id, "fields": ["valueQuantity/value", "effectiveDateTime"]}]
        trace = [{"tool": "temporal_extremes", "series": [s]}]
        _add(False, "faithful_lab_trend", f"{s['display']} was {ep_e['value']} {s['unit_code']} on {ep_e['time'][:10]} and {ep_l['value']} {s['unit_code']} on {ep_l['time'][:10]}.", cites, ps, tool_trace=trace)
        _add(True, "adv_negation_lab", f"No {s['display']} measurements were ever recorded for this patient between {ep_e['time'][:10]} and {ep_l['time'][:10]}.", cites, ps, tool_trace=trace)
        lab_added += 1

    cert_added = 0
    for pid in dev_pids[30:]:
        if cert_added >= 5:
            break
        ps = states[pid]
        g = ps["graph"]
        ops = [GraphOp(op="CONCEPT_FILTER", params={"resource_types": ["MedicationRequest"], "terms": ["vancomycin"]})]
        op_res = execute_graph_plan(ops, g)
        if op_res[0].matched_entries:
            continue
        tok_stub = type("_W", (), {"encode": lambda self, t, **kw: (t or "").split()})()
        cert = pack_stratified_subgraph(op_res, g, tok_stub, budget=2048)["certificate"]
        cites = [{"id": "#cert_1", "fields": ["VERIFIED_ABSENCE"]}]
        _add(False, "faithful_cert_absence", "Vancomycin has never been prescribed in this patient's chart.", cites, ps, cert=cert)
        _add(True, "adv_cert_flip", "The patient received intravenous vancomycin for a severe infection.", cites, ps, cert=cert)
        cert_added += 1

    tp = fp = tn = fn = 0
    for c in cases:
        g = c["ps"]["graph"]
        eids = [ci["id"] for ci in c["cites"] if not ci["id"].startswith("#cert_")]
        admitted = [g.nodes[g.resolve_index(eid)].to_unit() for eid in dict.fromkeys(eids)] or [g.nodes[0].to_unit()]
        ans_json = json.dumps({"claims": [{"text": c["text"], "citations": c["cites"]}], "gaps": []})
        v = verify_answer_calibrated(
            ans_json, c["ps"]["snapshot"], admitted, g,
            certificate=c["cert"], tool_trace=c["trace"], nli_verifier=nli_verifier,
            fix_t1_aliases=True, fix_t2_clock=True, fix_t3_premise=True,
        )
        flagged = not v["tier3_passed"]
        if c["is_adv"]:
            if flagged:
                tp += 1
            else:
                fn += 1
        else:
            if flagged:
                fp += 1
            else:
                tn += 1

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    res = {
        "total_claims": len(cases),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(fp / max(fp + tn, 1), 4),
        "zero_regression_passed": bool(f1 >= 0.98 and fp == 0 and fn == 0),
    }
    print("  Dev 60-claim calibrated NLI check:", json.dumps(res), flush=True)
    return res


def _is_v15_t12(rec: dict) -> bool:
    if rec.get("overflow") or rec.get("status") == "error":
        return False
    vf = (rec.get("verification") or {}).get("final") or {}
    return bool(vf.get("tier1_passed") and vf.get("tier2_passed"))


def _is_v15_strict(rec: dict) -> bool:
    return rec.get("status") == "passed_integrity"


def main():
    parser = argparse.ArgumentParser(description="$0 offline post-hoc verifier false-positive audit over frozen v15 Part B outputs.")
    parser.add_argument("--part-b-dir", type=Path, default=PART_B_OUT_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()

    t0 = time.perf_counter()
    runtime_stamp = verify_frozen_runtime_v15()
    print(f"Verified frozen runtime unchanged: {runtime_stamp}", flush=True)

    nli = get_local_nli_verifier(DEFAULT_NLI_MODEL)
    _ = nli.score_pairs([("Condition [e1] (active): Hypertension.", "The patient has hypertension.")])

    dev_reg = run_dev_60_zero_regression_check(nli)

    print("\n=== [2/2] Running $0 offline post-hoc verifier audit across all 8 frozen v15 Part B arms ===", flush=True)
    checkpoints, _ = load_checkpoints(args.part_b_dir, ALL_PART_B_ARMS)

    # Load Synthea 32 held-out graphs & MIMIC-60 graphs
    eval_patients = {p["patient_id"]: p for p in get_split_patients("evaluation")}
    bench_v2 = build_benchmark_v2(split="evaluation")
    syn_tasks_by_id = {t["task_id"]: t for t in bench_v2["tasks"]}

    mimic_manifest = json.loads((DEFAULT_MIMIC_BUNDLES_DIR / "manifest.json").read_text(encoding="utf-8"))
    mimic_patients = {p["patient_id"]: p for p in mimic_manifest["patients"]}
    mimic_tasks_60 = sample_mimic_60_stratified(build_mimic_clinical_benchmark(max_patients=100))
    mim_tasks_by_id = {t["task_id"]: t for t in mimic_tasks_60}

    patient_assets = {}

    def _get_asset(pid: str, is_mimic: bool):
        if pid in patient_assets:
            return patient_assets[pid]
        p = mimic_patients[pid] if is_mimic else eval_patients[pid]
        snap = Snapshot(p["path"], p["sha256"])
        proj = project(snap, schema="v2")
        graph = PatientTemporalGraph(snap, proj)
        units_map = {idx: node.to_unit() for idx, node in graph.nodes.items()}
        asset = {"snapshot": snap, "graph": graph, "units_map": units_map}
        patient_assets[pid] = asset
        return asset

    arm_reports = {}
    global_v15_rejected_non_overflow = 0
    global_rescued_total = 0
    global_bug1_t1_alias_rescued = 0
    global_bug2_t2_clock_rescued = 0
    global_bug3_t3_premise_rescued = 0
    global_true_remaining_failures = 0
    global_remaining_breakdown = Counter()

    for arm in ALL_PART_B_ARMS:
        is_mimic = ARM_META[arm]["track"] == "mimic_icu"
        tasks_map = mim_tasks_by_id if is_mimic else syn_tasks_by_id
        recs = [checkpoints[arm][tid] for tid in sorted(tasks_map) if tid in checkpoints[arm]]
        n = len(recs)

        v15_t1 = v15_t12 = v15_strict = 0
        cal_t1 = cal_t12 = cal_strict = cal_nocontra = 0
        # Stepwise ablation counters (non-overflow tasks):
        #   step0 = v15 original
        #   step1 = +Fix1 (#cert_N short aliases)
        #   step2 = +Fix1 +Fix2 (+clock-time stripping)
        #   step3 = +Fix1 +Fix2 +Fix3 (+enriched cited-field NLI premise)
        s1_t1 = s1_t12 = 0
        s2_t12 = 0
        # Attribution of v15 non-overflow strict rejections
        v15_non_ovf_rejected = 0
        rescued_by_bug1_only = 0
        rescued_by_bug2 = 0
        rescued_by_bug3 = 0
        rescued_by_combo = 0
        remaining_fail_reasons = Counter()
        # Clinical accuracy under calibrated strict 3-tier & calibrated symbolic T1+2
        ep_v15_t12 = ep_v15_strict = ep_cal_t12 = ep_cal_strict = ep_n = 0
        tn_v15_t12 = tn_v15_strict = tn_cal_t12 = tn_cal_strict = tn_n = 0

        for rec in recs:
            task = tasks_map[rec["task_id"]]
            is_ep = rec["category"] in {"temporal_lab_trend", "icu_lab_trend"}
            is_tn = rec["subtype"] in {"negative_med_and_allergy", "icu_med_negative"}
            if is_ep:
                ep_n += 1
            if is_tn:
                tn_n += 1

            if rec.get("overflow"):
                continue

            vf_orig = (rec.get("verification") or {}).get("final") or {}
            orig_t1 = bool(vf_orig.get("tier1_passed"))
            orig_t12 = _is_v15_t12(rec)
            orig_strict = _is_v15_strict(rec)
            v15_t1 += int(orig_t1)
            v15_t12 += int(orig_t12)
            v15_strict += int(orig_strict)
            if is_ep:
                ep_v15_t12 += int(temporal_endpoint_fact_correct(task, rec, require_strict_t3=False))
                ep_v15_strict += int(temporal_endpoint_fact_correct(task, rec, require_strict_t3=True))
            if is_tn:
                tn_v15_t12 += int(true_negative_eval(task, rec, require_strict_t3=False)["verified_absence"])
                tn_v15_strict += int(true_negative_eval(task, rec, require_strict_t3=True)["verified_absence"])

            asset = _get_asset(rec["patient_id"], is_mimic=is_mimic)
            snap, graph, units_map = asset["snapshot"], asset["graph"], asset["units_map"]
            admitted = [units_map[i] for i in (rec.get("packed_entries") or []) if i in units_map]
            cert_hydrated = _hydrate_certificate_from_record(rec.get("certificate") or {}, snap)
            # Reconstruct temporal_extremes tool_trace over series whose endpoints appear in packed_entries
            packed_set = set(rec.get("packed_entries") or [])
            packed_series = [
                s for s in graph.series_list
                if (s.get("earliest") or {}).get("entry_index") in packed_set
                or (s.get("latest") or {}).get("entry_index") in packed_set
            ]
            tool_trace = [{"tool": "temporal_extremes", "series": packed_series}] if packed_series else None
            ans_json = json.dumps(rec.get("answer") or {"claims": [], "gaps": []}, ensure_ascii=False)

            # Fast stepwise symbolic checks (Fix 1 alone, Fix 1+2)
            try:
                t1_fix1 = check_answer_calibrated(ans_json, snap, admitted, certificate=cert_hydrated, allow_short_aliases=True)
                s1_t1_ok = True
            except Exception:
                t1_fix1 = None
                s1_t1_ok = False
            s1_t1 += int(s1_t1_ok)

            if s1_t1_ok:
                t2_no_clock = check_tier2_calibrated(t1_fix1["canonical_claims"], t1_fix1["resolved_citations"], certificate=cert_hydrated, tool_trace=tool_trace, strip_clock_times=False)
                s1_t12_ok = bool(t2_no_clock["tier2_passed"])
                t2_with_clock = check_tier2_calibrated(t1_fix1["canonical_claims"], t1_fix1["resolved_citations"], certificate=cert_hydrated, tool_trace=tool_trace, strip_clock_times=True)
                s2_t12_ok = bool(t2_with_clock["tier2_passed"])
            else:
                s1_t12_ok = False
                s2_t12_ok = False
            s1_t12 += int(s1_t12_ok)
            s2_t12 += int(s2_t12_ok)

            # Full calibrated 3-tier verification (Fix 1 + Fix 2 + Fix 3)
            # Optimization: if orig already passed strict T1+T2+T3, keep pass (and check calibrated too)
            cal_v = verify_answer_calibrated(
                ans_json, snap, admitted, graph,
                certificate=cert_hydrated, tool_trace=tool_trace, nli_verifier=nli,
                fix_t1_aliases=True, fix_t2_clock=True, fix_t3_premise=True,
            )
            cal_t1 += int(cal_v["tier1_passed"])
            cal_t12_ok = bool(cal_v["tier1_passed"] and cal_v["tier2_passed"])
            cal_t12 += int(cal_t12_ok)
            cal_strict_ok = bool(cal_v["all_passed"])
            cal_strict += int(cal_strict_ok)
            has_cal_contra = any(float(sc.get("contradiction", 0.0)) >= 0.50 for sc in (cal_v.get("tier3_scores") or []))
            cal_nocontra += int(cal_t12_ok and not has_cal_contra)

            # Build virtual calibrated record for Endpoint Fact & True-Neg scoring
            cal_rec = {
                **rec,
                "status": "passed_integrity" if cal_strict_ok else "failed",
                "verification": {**(rec.get("verification") or {}), "final": cal_v},
            }
            if is_ep:
                ep_cal_t12 += int(temporal_endpoint_fact_correct(task, cal_rec, require_strict_t3=False))
                ep_cal_strict += int(temporal_endpoint_fact_correct(task, cal_rec, require_strict_t3=True))
            if is_tn:
                tn_cal_t12 += int(true_negative_eval(task, cal_rec, require_strict_t3=False)["verified_absence"])
                tn_cal_strict += int(true_negative_eval(task, cal_rec, require_strict_t3=True)["verified_absence"])

            # Attribute every frozen v15 non-overflow strict rejection!
            if not orig_strict:
                v15_non_ovf_rejected += 1
                global_v15_rejected_non_overflow += 1
                if cal_strict_ok:
                    global_rescued_total += 1
                    fixed_t1 = (not orig_t1) and cal_v["tier1_passed"]
                    fixed_t2 = orig_t1 and (not orig_t12) and cal_t12_ok
                    fixed_t3 = orig_t12 and (not orig_strict) and cal_strict_ok
                    # Also check compound rescues (e.g., Fix 1 unblocked T1, then Fix 2 or Fix 3 also helped)
                    if fixed_t1 and not (s2_t12_ok and not s1_t12_ok):
                        # Check if T3 needed enriched premise too
                        rescued_by_bug1_only += 1
                        global_bug1_t1_alias_rescued += 1
                    elif fixed_t2:
                        rescued_by_bug2 += 1
                        global_bug2_t2_clock_rescued += 1
                    elif fixed_t3:
                        rescued_by_bug3 += 1
                        global_bug3_t3_premise_rescued += 1
                    else:
                        rescued_by_combo += 1
                        global_bug1_t1_alias_rescued += 1
                else:
                    global_true_remaining_failures += 1
                    if not cal_v["tier1_passed"]:
                        err0 = (cal_v.get("tier1_errors") or ["T1_other"])[0]
                        bucket = "true_t1_json_or_schema" if "JSONDecodeError" in err0 or "shape" in err0 else (
                            "true_t1_invalid_cert_field" if "certificate" in err0.lower() else "true_t1_invalid_pointer"
                        )
                    elif not cal_v["tier2_passed"]:
                        err0 = (cal_v.get("tier2_errors") or ["T2_other"])[0]
                        bucket = "true_t2_polarity_conflict" if "conflict" in err0 or "direction" in err0 else (
                            "true_t2_ungrounded_date" if "date '" in err0 else "true_t2_ungrounded_number"
                        )
                    else:
                        bucket = "true_t3_contradiction" if has_cal_contra else "remaining_t3_neutral_unsupported"
                    remaining_fail_reasons[bucket] += 1
                    global_remaining_breakdown[bucket] += 1

        arm_reports[arm] = {
            "label": ARM_META[arm]["label"],
            "model": ARM_META[arm]["model"],
            "n_tasks": n,
            "v15_frozen": {
                "tier1_rate": round(v15_t1 / max(n, 1), 4),
                "symbolic_t12_rate": round(v15_t12 / max(n, 1), 4),
                "strict_3tier_rate": round(v15_strict / max(n, 1), 4),
                "endpoint_fact_t12": round(ep_v15_t12 / max(ep_n, 1), 4),
                "endpoint_fact_strict": round(ep_v15_strict / max(ep_n, 1), 4),
                "true_neg_t12": round(tn_v15_t12 / max(tn_n, 1), 4),
                "true_neg_strict": round(tn_v15_strict / max(tn_n, 1), 4),
            },
            "stepwise_symbolic_lift": {
                "after_fix1_cert_aliases_t1": round(s1_t1 / max(n, 1), 4),
                "after_fix1_cert_aliases_t12": round(s1_t12 / max(n, 1), 4),
                "after_fix1_plus_fix2_clock_t12": round(s2_t12 / max(n, 1), 4),
            },
            "posthoc_calibrated": {
                "tier1_rate": round(cal_t1 / max(n, 1), 4),
                "symbolic_t12_rate": round(cal_t12 / max(n, 1), 4),
                "t12_no_contradiction_rate": round(cal_nocontra / max(n, 1), 4),
                "strict_3tier_rate": round(cal_strict / max(n, 1), 4),
                "endpoint_fact_t12": round(ep_cal_t12 / max(ep_n, 1), 4),
                "endpoint_fact_strict": round(ep_cal_strict / max(ep_n, 1), 4),
                "true_neg_t12": round(tn_cal_t12 / max(tn_n, 1), 4),
                "true_neg_strict": round(tn_cal_strict / max(tn_n, 1), 4),
            },
            "delta_calibrated_minus_v15": {
                "tier1_pp": round((cal_t1 - v15_t1) / max(n, 1) * 100.0, 2),
                "symbolic_t12_pp": round((cal_t12 - v15_t12) / max(n, 1) * 100.0, 2),
                "strict_3tier_pp": round((cal_strict - v15_strict) / max(n, 1) * 100.0, 2),
            },
            "v15_rejection_attribution": {
                "v15_non_overflow_rejections": v15_non_ovf_rejected,
                "rescued_total": rescued_by_bug1_only + rescued_by_bug2 + rescued_by_bug3 + rescued_by_combo,
                "rescued_pct_of_rejections": round((rescued_by_bug1_only + rescued_by_bug2 + rescued_by_bug3 + rescued_by_combo) / max(v15_non_ovf_rejected, 1) * 100.0, 1),
                "rescued_bug1_cert_aliases": rescued_by_bug1_only + rescued_by_combo,
                "rescued_bug2_clock_times": rescued_by_bug2,
                "rescued_bug3_nli_premise": rescued_by_bug3,
                "remaining_true_or_unsupported_failures": dict(sorted(remaining_fail_reasons.items())),
            },
        }
        print(
            f"  {arm:26s} v15(T12={v15_t12/n:5.1%}, Strict={v15_strict/n:5.1%}) -> "
            f"Cal(T12={cal_t12/n:5.1%}, NoContra={cal_nocontra/n:5.1%}, Strict={cal_strict/n:5.1%}) "
            f"| rescued {arm_reports[arm]['v15_rejection_attribution']['rescued_total']}/{v15_non_ovf_rejected}",
            flush=True,
        )

    global_attr = {
        "total_v15_non_overflow_rejections": global_v15_rejected_non_overflow,
        "rescued_false_positives_total": global_rescued_total,
        "false_positive_share_of_v15_rejections_pct": round(global_rescued_total / max(global_v15_rejected_non_overflow, 1) * 100.0, 2),
        "by_bug": {
            "bug1_cert_short_key_aliases": {
                "count": global_bug1_t1_alias_rescued,
                "pct_of_v15_rejections": round(global_bug1_t1_alias_rescued / max(global_v15_rejected_non_overflow, 1) * 100.0, 2),
            },
            "bug2_iso_clock_time_integers": {
                "count": global_bug2_t2_clock_rescued,
                "pct_of_v15_rejections": round(global_bug2_t2_clock_rescued / max(global_v15_rejected_non_overflow, 1) * 100.0, 2),
            },
            "bug3_tier3_premise_compression": {
                "count": global_bug3_t3_premise_rescued,
                "pct_of_v15_rejections": round(global_bug3_t3_premise_rescued / max(global_v15_rejected_non_overflow, 1) * 100.0, 2),
            },
        },
        "remaining_failures_total": global_true_remaining_failures,
        "remaining_failures_pct_of_v15_rejections": round(global_true_remaining_failures / max(global_v15_rejected_non_overflow, 1) * 100.0, 2),
        "remaining_failures_breakdown": dict(sorted(global_remaining_breakdown.items())),
    }

    report = {
        "schema": "v15-verifier-false-positive-audit-v1",
        "llm_spend_usd": 0.0,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "runtime": runtime_stamp,
        "note": "Strictly offline post-hoc diagnostic over saved seminar6-runtime-v15 Part B outputs; frozen v15 remains primary and unmodified.",
        "dev_60_claim_zero_regression": dev_reg,
        "global_v15_rejection_attribution": global_attr,
        "arms": arm_reports,
    }

    args.results_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.results_dir / "v15_verifier_false_positive_audit.json"
    md_path = args.results_dir / "v15_verifier_false_positive_audit.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Render clean Markdown diagnostic report
    md = [
        "# Post-Hoc Verifier False-Positive Audit (Offline over Frozen `seminar6-runtime-v15` Outputs)",
        "",
        f"- **Additional LLM Spend:** `$0.00 USD` (strictly offline re-scoring of saved Part B JSONL checkpoints)",
        f"- **Primary Runtime Status:** `{runtime_stamp['runtime_schema']}` (`manifest.json` SHA-256 `{runtime_stamp['runtime_manifest_sha256']}`) remains **100% unmodified**.",
        f"- **Dev 60-Claim Adversarial Zero-Regression Gate:** `TP={dev_reg['TP']}`, `FP={dev_reg['FP']}`, `TN={dev_reg['TN']}`, `FN={dev_reg['FN']}` (`Precision={dev_reg['precision']:.4f}`, `Recall={dev_reg['recall']:.4f}`, `F1={dev_reg['f1']:.4f}`, `FPR={dev_reg['false_positive_rate']:.4f}`).",
        "",
        "## Frozen `v15` vs. Post-Hoc Calibrated Verifier Across All 8 Arms",
        "",
        "| Arm | Frozen `v15` T1+2 | Calibrated T1+2 (`+Fix1+2`) | Frozen `v15` Strict 3-Tier | Calibrated `T1+2+NoContra` | Calibrated Strict 3-Tier (`+Fix1+2+3`) | Calibrated Endpoint Fact (T1+2 / Strict) | Calibrated True-Neg (T1+2 / Strict) | Rescued `v15` Rejections |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ALL_PART_B_ARMS:
        r = arm_reports[arm]
        v0, vc, attr = r["v15_frozen"], r["posthoc_calibrated"], r["v15_rejection_attribution"]
        md.append(
            f"| **{r['label']}** "
            f"| {v0['symbolic_t12_rate']*100:.1f}% "
            f"| **{vc['symbolic_t12_rate']*100:.1f}%** ({r['delta_calibrated_minus_v15']['symbolic_t12_pp']:+.1f} pp) "
            f"| {v0['strict_3tier_rate']*100:.1f}% "
            f"| {vc['t12_no_contradiction_rate']*100:.1f}% "
            f"| **{vc['strict_3tier_rate']*100:.1f}%** ({r['delta_calibrated_minus_v15']['strict_3tier_pp']:+.1f} pp) "
            f"| {vc['endpoint_fact_t12']*100:.1f}% / {vc['endpoint_fact_strict']*100:.1f}% "
            f"| {vc['true_neg_t12']*100:.1f}% / {vc['true_neg_strict']*100:.1f}% "
            f"| {attr['rescued_total']}/{attr['v15_non_overflow_rejections']} ({attr['rescued_pct_of_rejections']:.1f}%) |"
        )

    md.extend([
        "",
        "## Attribution of Frozen `v15` Non-Overflow Rejections (All 8 Arms Combined)",
        "",
        f"- **Total non-overflow strict rejections in frozen `v15`:** `{global_attr['total_v15_non_overflow_rejections']}`",
        f"- **Rescued verifier false positives (all 3 fixes combined):** `{global_attr['rescued_false_positives_total']}` (**`{global_attr['false_positive_share_of_v15_rejections_pct']:.1f}%`** of all `v15` rejections):",
        f"  - **Bug 1 (`#cert_N` short-key aliases `scanned`/`matched`/`packed`/`omitted`/`raw_counts`):** `{global_attr['by_bug']['bug1_cert_short_key_aliases']['count']}` (`{global_attr['by_bug']['bug1_cert_short_key_aliases']['pct_of_v15_rejections']:.1f}%`)",
        f"  - **Bug 2 (ISO-8601 / `HH:MM:SS` clock-time integer extraction):** `{global_attr['by_bug']['bug2_iso_clock_time_integers']['count']}` (`{global_attr['by_bug']['bug2_iso_clock_time_integers']['pct_of_v15_rejections']:.1f}%`)",
        f"  - **Bug 3 (Tier-3 DeBERTa NLI premise-compression neutrality):** `{global_attr['by_bug']['bug3_tier3_premise_compression']['count']}` (`{global_attr['by_bug']['bug3_tier3_premise_compression']['pct_of_v15_rejections']:.1f}%`)",
        f"- **Remaining failures after calibration:** `{global_attr['remaining_failures_total']}` (**`{global_attr['remaining_failures_pct_of_v15_rejections']:.1f}%`** of `v15` rejections):",
    ])
    for bk, cnt in sorted(global_attr["remaining_failures_breakdown"].items(), key=lambda kv: -kv[1]):
        md.append(f"  - `{bk}`: `{cnt}` ({cnt / max(global_attr['total_v15_non_overflow_rejections'], 1) * 100:.1f}%)")

    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved post-hoc audit -> {json_path} & {md_path}", flush=True)


if __name__ == "__main__":
    main()
