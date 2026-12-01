import json
import re
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation

from data_eda.evidence import instant
from data_eda.normalize import compact, render_units
from retrieval.retrieval import BM25, rank_resources, reciprocal_rank_fusion


CLINICAL_DATE_FIELDS = (
    "effectiveDateTime",
    "authoredOn",
    "onsetDateTime",
    "abatementDateTime",
    "occurrenceDateTime",
    "created",
    "recorded",
    "date",
    "started",
    "issued",
)

CLINICAL_PERIOD_FIELDS = ("period", "effectivePeriod", "performedPeriod", "onsetPeriod", "billablePeriod")

ACTIVE_CLINICAL_STATUSES = {"active", "in-progress", "confirmed"}

OUTGOING_REF_FIELDS = (
    "encounter",
    "medicationReference",
    "result",
    "reasonReference",
    "context",
    "careTeam",
    "addresses",
    "basedOn",
    "partOf",
)


def _first_display(concept):
    if not isinstance(concept, dict):
        return None
    if isinstance(concept.get("text"), str) and concept["text"].strip():
        return concept["text"].strip()
    for coding in concept.get("coding", []) or []:
        if isinstance(coding, dict) and isinstance(coding.get("display"), str) and coding["display"].strip():
            return coding["display"].strip()
    return None


def _extract_codings(concept):
    if not isinstance(concept, dict):
        return []
    text = concept.get("text") if isinstance(concept.get("text"), str) else ""
    codings = []
    for c in concept.get("coding", []) or []:
        if not isinstance(c, dict):
            continue
        code = str(c.get("code", "")).strip()
        system = str(c.get("system", "")).strip()
        display = str(c.get("display", "") or text).strip()
        if code or display:
            codings.append((system, code, display))
    if not codings and text.strip():
        codings.append(("", "", text.strip()))
    return codings


def _unit_concept_entries(fields):
    items = []
    for key in ("code", "medicationCodeableConcept", "vaccineCode", "type", "valueCodeableConcept"):
        if key in fields:
            items.extend(_extract_codings(fields[key]))
    for key in ("category", "reasonCode", "procedureCode"):
        val = fields.get(key)
        if isinstance(val, list):
            for elem in val:
                items.extend(_extract_codings(elem))
        elif isinstance(val, dict):
            items.extend(_extract_codings(val))
    supplied = fields.get("suppliedItem")
    if isinstance(supplied, dict) and "itemCodeableConcept" in supplied:
        items.extend(_extract_codings(supplied["itemCodeableConcept"]))
    for dev in fields.get("deviceName", []) or []:
        if isinstance(dev, dict) and isinstance(dev.get("name"), str) and dev["name"].strip():
            items.append(("", "", dev["name"].strip()))
    for ser in fields.get("series", []) or []:
        if isinstance(ser, dict) and isinstance(ser.get("modality"), dict):
            m = ser["modality"]
            items.append((str(m.get("system", "")), str(m.get("code", "")), str(m.get("display", ""))))
    for comp in fields.get("component") or []:
        if isinstance(comp, dict) and "code" in comp:
            items.extend(_extract_codings(comp["code"]))
    return items


def _resource_status(fields):
    if isinstance(fields.get("status"), str):
        return fields["status"].strip().lower()
    cs = fields.get("clinicalStatus")
    if isinstance(cs, dict):
        for c in cs.get("coding", []) or []:
            if isinstance(c, dict) and isinstance(c.get("code"), str):
                return c["code"].strip().lower()
    return None


def _resource_dates(fields):
    dates = []
    for f in CLINICAL_DATE_FIELDS:
        val = fields.get(f)
        if isinstance(val, str) and len(val) >= 10:
            dates.append(val)
    for pf in CLINICAL_PERIOD_FIELDS:
        val = fields.get(pf)
        if isinstance(val, dict):
            for boundary in ("start", "end"):
                d = val.get(boundary)
                if isinstance(d, str) and len(d) >= 10:
                    dates.append(d)
    return dates


def _extract_unit_timestamp(unit):
    dates = _resource_dates(unit["fields"])
    for raw in dates:
        try:
            return instant(raw).timestamp()
        except ValueError:
            if len(raw) >= 10:
                try:
                    from datetime import datetime, timezone

                    return datetime.fromisoformat(raw[:10]).replace(tzinfo=timezone.utc).timestamp()
                except ValueError:
                    continue
    return None


def _sort_key_chrono(unit):
    ts = _extract_unit_timestamp(unit)
    return (ts if ts is not None else float("-inf"), unit["entry_index"])


def _sort_key_recent_first(unit):
    status_rank = 0 if _resource_status(unit["fields"]) in ACTIVE_CLINICAL_STATUSES else 1
    ts = _extract_unit_timestamp(unit)
    if ts is None:
        return (status_rank, 1, 0.0, -unit["entry_index"])
    return (status_rank, 0, -ts, -unit["entry_index"])


def _compile_word_boundary_patterns(terms):
    return [
        re.compile(rf"(?<!\w){re.escape(str(t).strip())}(?!\w)", re.IGNORECASE)
        for t in (terms or [])
        if str(t).strip()
    ]


def _iter_string_values(obj, parent_key=None):
    """Yield clinical/display leaf strings while skipping dict keys and URI/UUID boilerplate."""
    if isinstance(obj, str):
        if parent_key in {"system", "url", "profile", "reference"}:
            return
        if obj.startswith(("http://", "https://", "urn:uuid:")):
            return
        if obj.strip():
            yield obj
        return
    if isinstance(obj, list):
        for item in obj:
            yield from _iter_string_values(item, parent_key=parent_key)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _iter_string_values(v, parent_key=k)


def _matches_word_boundary_values(resource_obj, compiled_patterns):
    """Return True when any compiled word-boundary pattern matches a leaf string value."""
    if not compiled_patterns:
        return True
    if isinstance(resource_obj, dict) and "fields" in resource_obj and isinstance(resource_obj["fields"], dict):
        sources = [_iter_string_values(resource_obj["fields"])]
        atts = resource_obj.get("decoded_attachments") or []
        if atts:
            sources.append(att["text"] for att in atts if isinstance(att, dict) and isinstance(att.get("text"), str))
    else:
        sources = [_iter_string_values(resource_obj)]
    for gen in sources:
        for val in gen:
            for pat in compiled_patterns:
                if pat.search(val):
                    return True
    return False


def safety_context(projection, snapshot=None):
    """Always-on patient demographics and AllergyIntolerance safety banner."""
    units = projection["units"]
    patient_units = [u for u in units if u["fields"].get("resourceType") == "Patient"]
    allergy_units = [u for u in units if u["fields"].get("resourceType") == "AllergyIntolerance"]
    raw_counts = projection.get("coverage", {}).get("raw_bundle_type_counts", {})
    raw_allergy_count = raw_counts.get("AllergyIntolerance", len(allergy_units))

    patient_summaries = []
    for pu in patient_units:
        f = pu["fields"]
        names = f.get("name") or []
        full_name = ""
        if names and isinstance(names[0], dict):
            given = " ".join(names[0].get("given", []))
            family = names[0].get("family", "")
            full_name = f"{given} {family}".strip()
        gender = f.get("gender", "unknown")
        dob = f.get("birthDate", "unknown")
        dec = f.get("deceasedDateTime")
        dec_str = f", deceased={dec}" if dec else ""
        patient_summaries.append(f"{pu['id']} ({full_name or f.get('id', 'patient')}, {gender}, DOB {dob}{dec_str})")

    def _allergy_priority(au):
        f = au["fields"]
        st = _resource_status(f) or "unknown"
        crit = str(f.get("criticality") or "unspecified").lower()
        is_active = 0 if st in ACTIVE_CLINICAL_STATUSES else 1
        crit_rank = 0 if crit == "high" else (1 if crit == "low" else 2)
        return (is_active, crit_rank, _sort_key_recent_first(au))

    prioritized_allergies = sorted(allergy_units, key=_allergy_priority)
    allergy_summaries = []
    for au in prioritized_allergies:
        f = au["fields"]
        substance = _first_display(f.get("code")) or "unspecified substance"
        status = _resource_status(f) or "unknown"
        crit = f.get("criticality", "unspecified")
        allergy_summaries.append(f"{au['id']}: {substance} (status={status}, criticality={crit})")

    if allergy_summaries:
        allergy_line = f"Allergies ({len(allergy_units)}/{raw_allergy_count} in bundle): " + "; ".join(allergy_summaries)
    else:
        allergy_line = f"Allergies: 0/{raw_allergy_count} AllergyIntolerance resources recorded in bundle (verified)."

    patient_line = "Patient: " + (", ".join(patient_summaries) if patient_summaries else "not projected")
    banner_lines = [
        "[SAFETY CONTEXT]",
        patient_line,
        allergy_line,
    ]
    return {
        "tool": "safety_context",
        "patient_entries": [u["entry_index"] for u in patient_units],
        "allergy_entries": [u["entry_index"] for u in prioritized_allergies],
        "entries": [u["entry_index"] for u in patient_units + prioritized_allergies],
        "allergy_count": len(allergy_units),
        "raw_allergy_count": raw_allergy_count,
        "patient_line": patient_line,
        "allergy_summaries": allergy_summaries,
        "banner_text": "\n".join(banner_lines),
    }


def format_safety_banner(safety_info, max_tokens=None, token_counter=None):
    """Render [SAFETY CONTEXT] banner capped within max_tokens by summarizing excess allergies."""
    raw_banner = safety_info["banner_text"]
    if max_tokens is None or token_counter is None:
        return raw_banner
    if token_counter(raw_banner) <= max_tokens:
        return raw_banner

    summaries = list(safety_info.get("allergy_summaries") or [])
    allergy_cnt = int(safety_info.get("allergy_count", len(summaries)))
    raw_cnt = int(safety_info.get("raw_allergy_count", allergy_cnt))
    patient_line = safety_info.get("patient_line") or (
        raw_banner.splitlines()[1] if len(raw_banner.splitlines()) > 1 else "Patient: not projected"
    )
    if not summaries:
        return "\n".join(["[SAFETY CONTEXT]", patient_line, f"Allergies: 0/{raw_cnt} AllergyIntolerance resources recorded in bundle (verified)."])

    # Binary search largest top-K verbatim allergies fitting under max_tokens alongside summary suffix.
    def _build_k(k):
        kept = summaries[:k]
        rem = len(summaries) - len(kept)
        if rem > 0:
            suffix = f"... (+{rem} more active/historical allergies; inspect AllergyIntolerance resources)"
            body = ("; ".join(kept) + "; " + suffix) if kept else suffix
        else:
            body = "; ".join(kept)
        line = f"Allergies ({allergy_cnt}/{raw_cnt} in bundle): {body}"
        return "\n".join(["[SAFETY CONTEXT]", patient_line, line])

    lo, hi, best_k = 0, len(summaries), 0
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = _build_k(mid)
        if token_counter(cand) <= max_tokens:
            best_k = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return _build_k(best_k)


def build_patient_concept_catalog(projection, resource_types=None):
    """Index all unique coded concepts and display names in this patient's projection."""
    allowed = set(resource_types) if resource_types else None
    grouped = defaultdict(list)
    for unit in projection["units"]:
        rtype = unit["fields"].get("resourceType")
        if allowed is not None and rtype not in allowed:
            continue
        for system, code, display in _unit_concept_entries(unit["fields"]):
            grouped[(rtype, system, code, display)].append(unit["entry_index"])
    catalog = []
    for (rtype, system, code, display), entries in sorted(grouped.items()):
        unique_entries = sorted(set(entries))
        catalog.append({
            "resource_type": rtype,
            "system": system,
            "code": code,
            "display": display,
            "entry_count": len(unique_entries),
            "entries": unique_entries,
        })
    return catalog


def _rxnav_rxcuis(term, timeout=3.0):
    url = "https://rxnav.nlm.nih.gov/REST/rxcui.json?name=" + urllib.parse.quote(term)
    req = urllib.request.Request(url, headers={"User-Agent": "ICR-FHIR-Router/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return set(data.get("idGroup", {}).get("rxnormId") or [])


def _norm_tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def discover_patient_codes(
    projection,
    expanded_terms,
    resource_types=None,
    query_encoder=None,
    enable_rxnav=False,
    rxnav_timeout=3.0,
):
    """Ground planner-expanded clinical terms deterministically against this patient's bundle."""
    terms_clean = [str(t).strip() for t in (expanded_terms or []) if str(t).strip()]
    catalog = build_patient_concept_catalog(projection, resource_types=resource_types)
    matched_items = {}

    for term in terms_clean:
        term_l = term.lower()
        term_toks = _norm_tokens(term)
        term_re = re.compile(rf"(?<!\w){re.escape(term_l)}(?!\w)")
        term_hits = []
        for idx, item in enumerate(catalog):
            code_l = item["code"].lower()
            disp_l = item["display"].lower()
            disp_toks = _norm_tokens(item["display"])
            reason = None
            if code_l and term_l == code_l:
                reason = "exact_code"
            elif disp_l and len(term_l) >= 3 and term_re.search(disp_l):
                reason = "display_substring"
            elif term_toks and len(term_toks) >= 1 and term_toks <= disp_toks and any(len(t) >= 3 for t in term_toks):
                reason = "token_overlap"
            if reason is not None:
                term_hits.append((idx, reason))

        if not term_hits and enable_rxnav and len(term_l) >= 3:
            try:
                rxcuis = _rxnav_rxcuis(term, timeout=rxnav_timeout)
            except Exception:
                rxcuis = set()
            if rxcuis:
                for idx, item in enumerate(catalog):
                    if "rxnorm" in item["system"].lower() and item["code"] in rxcuis:
                        term_hits.append((idx, "rxnav_rxcui"))

        if not term_hits and query_encoder is not None and catalog:
            try:
                import numpy as np

                concept_texts = [f"{c['resource_type']}: {c['display']} ({c['code']})" for c in catalog]
                vecs = np.asarray(query_encoder([term] + concept_texts), dtype=np.float64)
                if vecs.shape[0] == 1 + len(catalog):
                    sims = vecs[1:] @ vecs[0]
                    for idx in np.where(sims >= 0.78)[0]:
                        term_hits.append((int(idx), f"dense_sim:{sims[idx]:.3f}"))
            except Exception:
                pass

        for idx, reason in term_hits:
            entry = matched_items.setdefault(idx, {**catalog[idx], "matched_by": []})
            entry["matched_by"].append({"term": term, "method": reason})

    by_index = {u["entry_index"]: u for u in projection["units"]}
    matches = [matched_items[idx] for idx in sorted(matched_items)]
    matched_codes = sorted({m["code"] for m in matches if m["code"]})
    matched_entries = sorted(
        {e for m in matches for e in m["entries"]},
        key=lambda idx: _sort_key_recent_first(by_index[idx]),
    )
    return {
        "tool": "discover_patient_codes",
        "expanded_terms": terms_clean,
        "resource_types": sorted(resource_types) if resource_types else None,
        "catalog_concepts_scanned": len(catalog),
        "matches": matches,
        "matched_codes": matched_codes,
        "matched_entries": matched_entries,
    }


def _date_in_range(unit, date_range):
    if not date_range:
        return True
    start = date_range.get("start")
    end = date_range.get("end")
    if not start and not end:
        return True
    dates = [d[:10] for d in _resource_dates(unit["fields"]) if len(d) >= 10]
    if not dates:
        return False
    for d in dates:
        if start and d < start[:10]:
            continue
        if end and d > end[:10]:
            continue
        return True
    return False


def filter_resources(
    projection,
    resource_types=None,
    codes=None,
    status=None,
    text_terms=None,
    date_range=None,
):
    """Deterministic resource scan with full scan-scope counts for Completeness Certificates."""
    allowed_types = set(resource_types) if resource_types else None
    code_set = {str(c).strip().lower() for c in (codes or []) if str(c).strip()}
    status_norm = status.strip().lower() if isinstance(status, str) and status.strip() else None
    terms_norm = [str(t).strip().lower() for t in (text_terms or []) if str(t).strip()]
    term_patterns = _compile_word_boundary_patterns(terms_norm)

    scanned_by_type = Counter()
    matched_by_type = Counter()
    matched_units = []

    for unit in projection["units"]:
        fields = unit["fields"]
        rtype = fields.get("resourceType")
        if allowed_types is not None and rtype not in allowed_types:
            continue
        scanned_by_type[rtype] += 1

        if code_set:
            unit_codes = {c.lower() for _, c, _ in _unit_concept_entries(fields) if c}
            if not (unit_codes & code_set):
                continue

        if status_norm is not None:
            if _resource_status(fields) != status_norm:
                continue

        if term_patterns and not _matches_word_boundary_values(unit, term_patterns):
            continue

        if not _date_in_range(unit, date_range):
            continue

        matched_by_type[rtype] += 1
        matched_units.append(unit)

    matched_units.sort(key=_sort_key_recent_first)
    return {
        "tool": "filter_resources",
        "entries": [u["entry_index"] for u in matched_units],
        "scanned_total": sum(scanned_by_type.values()),
        "matched_total": len(matched_units),
        "scanned_by_type": dict(sorted(scanned_by_type.items())),
        "matched_by_type": dict(sorted(matched_by_type.items())),
        "filters_applied": {
            "resource_types": sorted(allowed_types) if allowed_types is not None else None,
            "codes": sorted(code_set) if code_set else None,
            "status": status_norm,
            "text_terms": terms_norm if terms_norm else None,
            "date_range": date_range,
        },
    }


def _collect_reference_pairs(fields, include_subject=False):
    pairs = []
    ref_fields = list(OUTGOING_REF_FIELDS) + (["subject", "patient"] if include_subject else [])
    for field in ref_fields:
        val = fields.get(field)
        if isinstance(val, dict) and isinstance(val.get("reference"), str):
            pairs.append((field, val["reference"]))
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, dict) and isinstance(item.get("reference"), str):
                    pairs.append((field, item["reference"]))
    return pairs


def _patient_ref_of(fields):
    for key in ("subject", "patient"):
        val = fields.get(key)
        if isinstance(val, dict) and isinstance(val.get("reference"), str):
            return val["reference"]
    return None


def join_references(
    projection,
    snapshot,
    seed_entries,
    directions=("outgoing", "incoming"),
    target_types=None,
    max_hops=1,
):
    """Typed single-patient reference traversal (outgoing & incoming, bounded 1-2 hops)."""
    hops = min(max(int(max_hops), 1), 2)
    by_index = {u["entry_index"]: u for u in projection["units"]}
    url_to_index = {u["full_url"]: u["entry_index"] for u in projection["units"] if u.get("full_url")}
    allowed_targets = set(target_types) if target_types else None
    include_subject = allowed_targets is not None and "Patient" in allowed_targets
    dirs = set(directions or ("outgoing", "incoming"))

    incoming_map = defaultdict(list)
    if "incoming" in dirs:
        for u in projection["units"]:
            for field, ref in _collect_reference_pairs(u["fields"], include_subject=include_subject):
                if ref in url_to_index and len(snapshot.by_url.get(ref, [])) == 1:
                    incoming_map[url_to_index[ref]].append((u["entry_index"], field))

    seeds = [i for i in dict.fromkeys(seed_entries or []) if i in by_index]
    visited = set(seeds)
    frontier = list(seeds)
    joined = []
    edges = []
    invalid = []

    for _ in range(hops):
        next_frontier = []
        for src_idx in frontier:
            src_unit = by_index[src_idx]
            src_patient = _patient_ref_of(src_unit["fields"])
            if "outgoing" in dirs:
                for field, ref in _collect_reference_pairs(src_unit["fields"], include_subject=include_subject):
                    indices = snapshot.by_url.get(ref, [])
                    if len(indices) != 1:
                        invalid.append({"entry_index": src_idx, "field": field, "reference": ref, "reason": "Missing or ambiguous fullUrl"})
                        continue
                    tgt_idx = indices[0]
                    if tgt_idx not in by_index:
                        invalid.append({"entry_index": src_idx, "field": field, "reference": ref, "reason": "Target excluded from projection"})
                        continue
                    tgt_unit = by_index[tgt_idx]
                    tgt_rtype = tgt_unit["fields"].get("resourceType")
                    if allowed_targets is not None and tgt_rtype not in allowed_targets:
                        continue
                    tgt_patient = _patient_ref_of(tgt_unit["fields"])
                    if src_patient and tgt_patient and src_patient != tgt_patient:
                        invalid.append({"entry_index": src_idx, "field": field, "reference": ref, "reason": "Patient mismatch"})
                        continue
                    edges.append({"source": src_idx, "target": tgt_idx, "field": field, "direction": "outgoing"})
                    if tgt_idx not in visited:
                        visited.add(tgt_idx)
                        joined.append(tgt_idx)
                        next_frontier.append(tgt_idx)
            if "incoming" in dirs:
                for inc_idx, field in incoming_map.get(src_idx, []):
                    inc_unit = by_index[inc_idx]
                    inc_rtype = inc_unit["fields"].get("resourceType")
                    if allowed_targets is not None and inc_rtype not in allowed_targets:
                        continue
                    inc_patient = _patient_ref_of(inc_unit["fields"])
                    if src_patient and inc_patient and src_patient != inc_patient:
                        continue
                    edges.append({"source": inc_idx, "target": src_idx, "field": field, "direction": "incoming"})
                    if inc_idx not in visited:
                        visited.add(inc_idx)
                        joined.append(inc_idx)
                        next_frontier.append(inc_idx)
        frontier = next_frontier
        if not frontier:
            break

    return {
        "tool": "join_references",
        "seed_entries": seeds,
        "joined_entries": joined,
        "all_entries": seeds + joined,
        "edges": edges,
        "invalid_references": invalid,
    }


def _validate_ucum_quantity(q):
    if not isinstance(q, dict):
        raise ValueError("Missing numeric valueQuantity")
    val = q.get("value")
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError("Missing numeric valueQuantity")
    dec_val = Decimal(str(val))
    if not dec_val.is_finite() or "comparator" in q:
        raise ValueError("Censored or nonfinite valueQuantity")
    if q.get("system") != "http://unitsofmeasure.org" or not q.get("code"):
        raise ValueError("UCUM unit code required")
    return str(val), dec_val, q["code"]


def temporal_extremes(projection, snapshot=None, entries=None, code=None):
    """Exact endpoint & Decimal delta calculator with component flattening and collision preservation."""
    by_index = {u["entry_index"]: u for u in projection["units"]}
    if entries is not None:
        unique_entries = list(dict.fromkeys(entries))
        candidate_units = [by_index[i] for i in unique_entries if i in by_index]
    else:
        candidate_units = projection["units"]
    if isinstance(code, str) and code.strip():
        code_filter = {code.strip()}
    elif isinstance(code, (list, tuple, set)) and code:
        code_filter = {str(c).strip() for c in code if str(c).strip()}
    else:
        code_filter = None

    groups = defaultdict(list)
    excluded = []
    for unit in candidate_units:
        fields = unit["fields"]
        if fields.get("resourceType") != "Observation":
            continue
        codings = fields.get("code", {}).get("coding", []) or []
        parent_codings = [c for c in codings if c.get("code")]
        parent_matched = (
            any(str(c.get("code", "")).strip() in code_filter for c in codings)
            if code_filter is not None
            else bool(parent_codings)
        )
        has_top_vq = fields.get("valueQuantity") is not None
        components = fields.get("component") if isinstance(fields.get("component"), list) else []

        if has_top_vq:
            matched_codings = (
                [c for c in codings if str(c.get("code", "")).strip() in code_filter]
                if code_filter is not None
                else parent_codings
            )
            if not matched_codings:
                continue
            primary = matched_codings[0]
            try:
                if fields.get("status") != "final":
                    raise ValueError("Observation status is not final")
                dt = instant(fields.get("effectiveDateTime"))
                val_str, dec_val, unit_code = _validate_ucum_quantity(fields.get("valueQuantity"))
            except (ValueError, InvalidOperation) as err:
                excluded.append({"entry_index": unit["entry_index"], "id": unit["id"], "reason": str(err)})
                continue
            key = (
                primary.get("system", ""),
                primary.get("code", ""),
                unit_code,
                json.dumps({k: fields.get(k) for k in ("method", "specimen", "bodySite")}, sort_keys=True),
            )
            groups[key].append({
                "id": unit["id"],
                "entry_index": unit["entry_index"],
                "system": primary.get("system", ""),
                "code": primary.get("code", ""),
                "display": primary.get("display") or fields.get("code", {}).get("text") or primary.get("code", ""),
                "value": val_str,
                "decimal_value": dec_val,
                "unit_code": unit_code,
                "time": fields["effectiveDateTime"],
                "time_dt": dt,
                "encounter_ref": (fields.get("encounter") or {}).get("reference"),
            })
        elif components:
            try:
                if fields.get("status") != "final":
                    raise ValueError("Observation status is not final")
                dt = instant(fields.get("effectiveDateTime"))
            except ValueError as err:
                if code_filter is None or parent_matched:
                    excluded.append({"entry_index": unit["entry_index"], "id": unit["id"], "reason": str(err)})
                else:
                    for comp in components:
                        comp_codings = (comp.get("code") or {}).get("coding") or [] if isinstance(comp, dict) else []
                        if any(str(c.get("code", "")).strip() in code_filter for c in comp_codings):
                            excluded.append({"entry_index": unit["entry_index"], "id": unit["id"], "reason": str(err)})
                            break
                continue

            added_any = False
            saw_matching_comp = False
            last_comp_err = None
            meta_json = json.dumps({k: fields.get(k) for k in ("method", "specimen", "bodySite")}, sort_keys=True)
            for comp in components:
                if not isinstance(comp, dict):
                    continue
                comp_code_obj = comp.get("code") or {}
                comp_codings = comp_code_obj.get("coding") or []
                if code_filter is not None and not parent_matched:
                    comp_matched = [c for c in comp_codings if str(c.get("code", "")).strip() in code_filter]
                else:
                    comp_matched = [c for c in comp_codings if c.get("code")]
                if not comp_matched:
                    continue
                saw_matching_comp = True
                primary = comp_matched[0]
                try:
                    val_str, dec_val, unit_code = _validate_ucum_quantity(comp.get("valueQuantity"))
                except (ValueError, InvalidOperation) as err:
                    last_comp_err = str(err)
                    continue
                added_any = True
                key = (primary.get("system", ""), primary.get("code", ""), unit_code, meta_json)
                groups[key].append({
                    "id": unit["id"],
                    "entry_index": unit["entry_index"],
                    "system": primary.get("system", ""),
                    "code": primary.get("code", ""),
                    "display": primary.get("display") or comp_code_obj.get("text") or primary.get("code", ""),
                    "value": val_str,
                    "decimal_value": dec_val,
                    "unit_code": unit_code,
                    "time": fields["effectiveDateTime"],
                    "time_dt": dt,
                    "encounter_ref": (fields.get("encounter") or {}).get("reference"),
                })
            if not added_any and (saw_matching_comp or code_filter is None or parent_matched):
                excluded.append({
                    "entry_index": unit["entry_index"],
                    "id": unit["id"],
                    "reason": last_comp_err or "Missing numeric component valueQuantity",
                })
        else:
            if code_filter is None or parent_matched:
                excluded.append({"entry_index": unit["entry_index"], "id": unit["id"], "reason": "Missing numeric valueQuantity"})

    series_results = []
    all_entries = []
    endpoint_and_collision = []
    total_collisions = 0

    for key, raw_items in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0][1])):
        raw_items.sort(key=lambda x: (x["time_dt"], x["entry_index"]))
        # Deduplicate duplicate EHR messages sharing identical (code, time, exact decimal value).
        items = []
        seen_obs = set()
        for item in raw_items:
            obs_key = (item["code"], item["time_dt"], item["decimal_value"])
            if obs_key in seen_obs:
                continue
            seen_obs.add(obs_key)
            items.append(item)

        collision_buckets = defaultdict(list)
        for item in items:
            collision_buckets[(item["time_dt"], item["encounter_ref"])].append(item)

        collisions = []
        collision_entries = []
        for (_, _), bucket in collision_buckets.items():
            if len(bucket) > 1 and len({b["decimal_value"] for b in bucket}) > 1:
                collisions.append({
                    "kind": "same_time_different_values",
                    "time": bucket[0]["time"],
                    "evidence_ids": [b["id"] for b in bucket],
                    "entries": [b["entry_index"] for b in bucket],
                    "values": [b["value"] for b in bucket],
                    "unit_code": bucket[0]["unit_code"],
                })
                collision_entries.extend(b["entry_index"] for b in bucket)
        total_collisions += len(collisions)

        first = items[0]
        last = items[-1]
        first_distinct = len({x["decimal_value"] for x in items if x["time_dt"] == first["time_dt"]}) > 1
        last_distinct = len({x["decimal_value"] for x in items if x["time_dt"] == last["time_dt"]}) > 1
        if len(items) < 2:
            delta, delta_status = None, "insufficient_readings"
        elif first_distinct or last_distinct:
            delta, delta_status = None, "insufficient_endpoint_collision"
        else:
            delta = str(last["decimal_value"] - first["decimal_value"])
            delta_status = "computed"

        def _pub(item):
            return {
                "id": item["id"],
                "entry_index": item["entry_index"],
                "value": item["value"],
                "unit_code": item["unit_code"],
                "time": item["time"],
            }

        entry_list = [x["entry_index"] for x in items]
        all_entries.extend(entry_list)
        endpoint_and_collision.extend([first["entry_index"], last["entry_index"]] + collision_entries)
        series_results.append({
            "system": first["system"],
            "code": first["code"],
            "display": first["display"],
            "unit_code": first["unit_code"],
            "count": len(items),
            "earliest": _pub(first),
            "latest": _pub(last),
            "delta": delta,
            "delta_status": delta_status,
            "collisions": collisions,
            "entries": entry_list,
        })

    return {
        "tool": "temporal_extremes",
        "series": series_results,
        "excluded": excluded,
        "all_entries": list(dict.fromkeys(all_entries)),
        "endpoint_and_collision_entries": list(dict.fromkeys(endpoint_and_collision)),
        "total_collisions": total_collisions,
    }


def query_unindexed_resources(snapshot, resource_types, text_terms=None, max_entries=20):
    """Option A on-demand fallback inspecting raw snapshot entries outside SUPPORTED_V2."""
    from data_eda.normalize import project

    requested = sorted({str(rt).strip() for rt in (resource_types or []) if str(rt).strip()})
    if not requested:
        raise ValueError("query_unindexed_resources requires at least one resourceType")
    raw_counts = Counter(e["resource"]["resourceType"] for e in snapshot.entries)
    raw_counts_by_type = {rt: int(raw_counts.get(rt, 0)) for rt in requested}
    proj = project(snapshot, schema="v2", supported_types=set(requested))
    term_patterns = _compile_word_boundary_patterns(text_terms)

    matched_units = []
    for unit in proj["units"]:
        if term_patterns and not _matches_word_boundary_values(unit, term_patterns):
            continue
        matched_units.append(unit)
    matched_units.sort(key=_sort_key_recent_first)
    capped = matched_units[:max_entries]
    return {
        "tool": "query_unindexed_resources",
        "requested_types": requested,
        "raw_counts_by_type": raw_counts_by_type,
        "matched_total": len(matched_units),
        "returned_count": len(capped),
        "truncated": len(matched_units) > len(capped),
        "entries": [u["entry_index"] for u in capped],
        "units": capped,
    }


def hybrid_search(patient_state, query, resource_types=None, top_k=30, query_vector=None):
    """Cached BM25 + optional Qwen RRF fallback over v2 units."""
    projection = patient_state.get("projection_v2") or patient_state["projection"]
    units = projection["units"]
    by_index = {u["entry_index"]: u for u in units}
    bm25 = patient_state.get("bm25_v2")
    if bm25 is None:
        bm25 = BM25([render_units([u]) for u in units])
        patient_state["bm25_v2"] = bm25
    bm25_frags = patient_state.get("fragments_v2")
    if bm25_frags is None:
        bm25_frags = [{"entry_index": u["entry_index"]} for u in units]
        patient_state["fragments_v2"] = bm25_frags

    bm25_order = rank_resources(bm25_frags, bm25.scores(query))
    used_dense = False
    ranked = bm25_order

    vectors_v2 = patient_state.get("vectors_v2")
    if query_vector is not None and vectors_v2 is not None and len(vectors_v2) == len(bm25_frags):
        dense_order = rank_resources(bm25_frags, vectors_v2 @ query_vector)
        ranked = reciprocal_rank_fusion(bm25_order, dense_order, k=60)
        used_dense = True
    elif (
        query_vector is not None
        and patient_state.get("vectors") is not None
        and patient_state.get("fragments") is not None
        and len(patient_state["vectors"]) == len(patient_state["fragments"])
    ):
        v1_order = rank_resources(patient_state["fragments"], patient_state["vectors"] @ query_vector)
        v1_set = set(v1_order)
        remaining = [idx for idx in bm25_order if idx not in v1_set]
        ranked = reciprocal_rank_fusion(bm25_order, v1_order + remaining, k=60)
        used_dense = True

    allowed = set(resource_types) if resource_types else None
    if allowed:
        filtered = [idx for idx in ranked if by_index[idx]["fields"].get("resourceType") in allowed]
        if filtered:
            ranked = filtered

    return {
        "tool": "hybrid_search",
        "query": query,
        "resource_types": sorted(allowed) if allowed else None,
        "used_dense": used_dense,
        "entries": ranked[:top_k],
        "total_candidates": len(ranked),
    }


def build_completeness_certificate(tool_trace, projection, packed_entries, safety_info, unindexed_results=None):
    """Emit a machine-verified scan-scope and arithmetic certificate."""
    cov = projection.get("coverage", {})
    raw_counts = cov.get("raw_bundle_type_counts", {})
    indexed_counts = cov.get("included_counts", {})
    excluded_counts = cov.get("excluded_counts", {})
    packed_set = set(packed_entries)

    lines = ["[COMPLETENESS CERTIFICATE]"]
    lines.append(
        "Raw bundle types: "
        + ", ".join(f"{k}={v}" for k, v in sorted(raw_counts.items()))
        + f" (indexed clinical={sum(indexed_counts.values())}, unindexed={sum(excluded_counts.values())})"
    )
    if excluded_counts:
        lines.append(
            "Excluded by default (billing/admin): "
            + ", ".join(f"{k}={v}" for k, v in sorted(excluded_counts.items()))
        )

    matched_union = set()
    scan_summaries = []
    extremes_facts = []
    for step in tool_trace:
        tname = step.get("tool")
        if tname == "filter_resources":
            matched_union.update(step.get("entries", []))
            f = step.get("filters_applied", {})
            desc = ", ".join(f"{k}={v}" for k, v in f.items() if v is not None) or "all"
            msg = f"filter_resources({desc}): scanned {step['scanned_total']} -> {step['matched_total']} matched"
            scan_summaries.append(msg)
        elif tname == "discover_patient_codes":
            matched_union.update(step.get("matched_entries", []))
            msg = (
                f"discover_patient_codes(terms={step['expanded_terms']}): scanned {step['catalog_concepts_scanned']} "
                f"concepts -> {len(step['matches'])} matched ({step['matched_codes']})"
            )
            scan_summaries.append(msg)
        elif tname == "join_references":
            matched_union.update(step.get("all_entries", []))
            msg = f"join_references: {len(step['seed_entries'])} seeds -> {len(step['joined_entries'])} linked entries"
            scan_summaries.append(msg)
        elif tname == "temporal_extremes":
            matched_union.update(step.get("all_entries", []))
            for s in step.get("series", []):
                fact = (
                    f"Series {s['code']} ({s['display']}): {s['count']} final UCUM readings; "
                    f"earliest={s['earliest']['value']} {s['unit_code']} at {s['earliest']['time']} [{s['earliest']['id']}]; "
                    f"latest={s['latest']['value']} {s['unit_code']} at {s['latest']['time']} [{s['latest']['id']}]; "
                    f"delta={s['delta'] if s['delta'] is not None else s['delta_status']}"
                )
                if s["collisions"]:
                    coll_strs = [
                        f"{c['time']} [{','.join(c['evidence_ids'])}={' vs '.join(c['values'])}]"
                        for c in s["collisions"]
                    ]
                    fact += "; SAME-TIME COLLISION retained: " + "; ".join(coll_strs)
                extremes_facts.append(fact)
            if not step.get("series"):
                scan_summaries.append("temporal_extremes: 0 eligible final UCUM Observation series matched")
        elif tname == "query_unindexed_resources":
            matched_union.update(step.get("entries", []))
            msg = (
                f"query_unindexed_resources({step['requested_types']}): raw_counts={step['raw_counts_by_type']}, "
                f"matched={step['matched_total']}, returned={step['returned_count']}"
                + (" [TRUNCATED]" if step.get("truncated") else "")
            )
            scan_summaries.append(msg)
        elif tname == "hybrid_search":
            msg = (
                f"hybrid_search(used_dense={step['used_dense']}): {len(step['entries'])} top candidates "
                f"(from {step['total_candidates']})"
            )
            scan_summaries.append(msg)

    omitted_matched = sorted(matched_union - packed_set)
    lines.extend(scan_summaries)
    lines.extend(extremes_facts)
    lines.append(
        f"Pack coverage: {len(packed_entries)} resources packed; matched_tool_entries_in_pack="
        f"{len(matched_union & packed_set)}/{len(matched_union)}"
        + (f" (omitted due to budget: {len(omitted_matched)})" if omitted_matched else "")
    )
    return {
        "raw_bundle_type_counts": raw_counts,
        "indexed_counts": indexed_counts,
        "excluded_counts": excluded_counts,
        "allergy_count": safety_info.get("allergy_count", 0),
        "raw_allergy_count": safety_info.get("raw_allergy_count", 0),
        "matched_entries_total": len(matched_union),
        "packed_entries_count": len(packed_entries),
        "packed_matched_count": len(matched_union & packed_set),
        "omitted_matched_count": len(omitted_matched),
        "omitted_matched_entries": omitted_matched,
        "extremes_facts": extremes_facts,
        "scan_summaries": scan_summaries,
        "certificate_text": "\n".join(lines),
    }
