"""Declarative Generative UI block builders backed strictly by frozen v15 GraphOp outputs.

Zero extra LLM calls. Every chart point, Decimal delta, RFC 6901 pointer, episode link,
and #cert_N proof pill is derived deterministically from `PatientTemporalGraph` and the
verified `seminar6-runtime-v15` execution artifacts.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

from retrieval.fhir_graph import PatientTemporalGraph


_CRITICALITY_ORDER = {"high": 0, "low": 1, "unable-to-assess": 2, "": 3}

# Priority keywords used only for clinical ordering of the "Latest Key Vitals/Labs" rail;
# every non-matching numeric observation still renders generically as a fallback.
_KEY_VITAL_LAB_KEYWORDS = (
    ("blood pressure", 0),
    ("systolic", 0),
    ("diastolic", 0),
    ("creatinine", 1),
    ("glomerular filtration", 2),
    ("egfr", 2),
    ("hemoglobin a1c", 3),
    ("hba1c", 3),
    ("glucose", 4),
    ("potassium", 5),
    ("sodium", 6),
    ("hemoglobin", 7),
    ("heart rate", 8),
    ("oxygen saturation", 9),
    ("body mass index", 10),
    ("body weight", 11),
)


def _concept_label(obj: Any) -> str:
    if isinstance(obj, dict):
        txt = obj.get("text")
        if isinstance(txt, str) and txt.strip():
            return txt.strip()
        for coding in obj.get("coding") or []:
            if isinstance(coding, dict):
                disp = coding.get("display")
                if isinstance(disp, str) and disp.strip():
                    return disp.strip()
                code = coding.get("code")
                if isinstance(code, str) and code.strip():
                    return code.strip()
    elif isinstance(obj, list):
        for item in obj:
            lbl = _concept_label(item)
            if lbl:
                return lbl
    return ""


def _primary_code(fields: dict[str, Any]) -> str | None:
    for key in ("code", "medicationCodeableConcept", "vaccineCode", "type"):
        val = fields.get(key)
        if isinstance(val, dict):
            for c in val.get("coding") or []:
                if isinstance(c, dict) and c.get("code"):
                    return str(c["code"]).strip()
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, dict):
                    for c in item.get("coding") or []:
                        if isinstance(c, dict) and c.get("code"):
                            return str(c["code"]).strip()
    return None


def _node_label(graph: PatientTemporalGraph, idx: int) -> str:
    node = graph.nodes[idx]
    f = node.fields
    for key in ("code", "medicationCodeableConcept", "vaccineCode", "type", "category"):
        if key in f:
            lbl = _concept_label(f[key])
            if lbl:
                return lbl
    # Generic 1-hop Medication / item reference fallback (critical for MIMIC-IV MedicationRequests)
    for edge in graph.outgoing.get(idx, ()):
        if edge.kind == "REFERENCE" and any(
            tok in edge.path for tok in ("medicationReference", "itemReference", "additiveReference")
        ):
            tgt = graph.nodes.get(edge.target)
            if tgt is not None:
                lbl = _concept_label(tgt.fields.get("code")) or _concept_label(tgt.fields)
                if lbl:
                    return lbl
    if node.resource_type == "Encounter":
        cls_obj = f.get("class")
        if isinstance(cls_obj, dict) and (cls_obj.get("display") or cls_obj.get("code")):
            return str(cls_obj.get("display") or cls_obj.get("code"))
    if node.resource_type == "DocumentReference" and node.decoded_attachments:
        first_line = node.decoded_attachments[0].get("text", "").strip().splitlines()
        if first_line:
            s = first_line[0].strip()
            return (s[:72] + "…") if len(s) > 72 else s
    return node.resource_id or node.resource_type


def _node_value_display(fields: dict[str, Any]) -> str | None:
    vq = fields.get("valueQuantity")
    if isinstance(vq, dict) and vq.get("value") is not None:
        unit = str(vq.get("unit") or vq.get("code") or "").strip()
        return f"{vq['value']} {unit}".strip()
    comps = fields.get("component")
    if isinstance(comps, list) and comps:
        parts = []
        unit_seen = ""
        for comp in comps[:3]:
            if not isinstance(comp, dict):
                continue
            cvq = comp.get("valueQuantity")
            if isinstance(cvq, dict) and cvq.get("value") is not None:
                parts.append(str(cvq["value"]))
                if not unit_seen:
                    unit_seen = str(cvq.get("unit") or cvq.get("code") or "").strip()
        if parts:
            joined = " / ".join(parts)
            return f"{joined} {unit_seen}".strip()
    if isinstance(fields.get("valueString"), str) and fields["valueString"].strip():
        return fields["valueString"].strip()[:80]
    vc = fields.get("valueCodeableConcept")
    if isinstance(vc, dict):
        lbl = _concept_label(vc)
        if lbl:
            return lbl
    if not isinstance(fields.get("valueBoolean"), bool) and fields.get("valueInteger") is not None:
        return str(fields["valueInteger"])
    return None


def _compute_clinical_age(birth_date: str | None, reference_iso: str | None) -> int | None:
    """Compute non-negative age; for time-shifted MIMIC dates (> current year), anchor to latest chart event."""
    if not isinstance(birth_date, str) or len(birth_date) < 4:
        return None
    try:
        b_year = int(birth_date[:4])
        b_month = int(birth_date[5:7]) if len(birth_date) >= 7 else 1
        b_day = int(birth_date[8:10]) if len(birth_date) >= 10 else 1
    except ValueError:
        return None

    now = datetime.now(timezone.utc)
    ref_y, ref_m, ref_d = now.year, now.month, now.day
    if b_year > now.year or (reference_iso and len(reference_iso) >= 4):
        if reference_iso and len(reference_iso) >= 4:
            try:
                ry = int(reference_iso[:4])
                rm = int(reference_iso[5:7]) if len(reference_iso) >= 7 else 1
                rd = int(reference_iso[8:10]) if len(reference_iso) >= 10 else 1
                if b_year > now.year or ry > now.year:
                    ref_y, ref_m, ref_d = ry, rm, rd
            except ValueError:
                pass
    age = ref_y - b_year - (1 if (ref_m, ref_d) < (b_month, b_day) else 0)
    if 0 <= age <= 130:
        return age
    return None


def _format_signed_decimal(val: Decimal) -> str:
    norm = val.normalize() if val != 0 else Decimal("0")
    s = format(norm, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".") or "0"
    if val > 0:
        return f"+{s}"
    return s


def _decimal_clean_str(val: Decimal) -> str:
    s = format(val, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".") or "0"
    return s


def _extract_observation_point_value(
    fields: dict[str, Any], target_code: str | None, target_unit: str | None, entry_index: int
) -> tuple[str, Decimal, str, str] | None:
    """Extract (value_str, Decimal, unit, RFC6901_value_pointer) from top-level or component[] Observation."""
    top_vq = fields.get("valueQuantity")
    top_code = _primary_code(fields)
    if isinstance(top_vq, dict):
        val = top_vq.get("value")
        if not isinstance(val, bool) and isinstance(val, (int, float)):
            unit = str(top_vq.get("code") or top_vq.get("unit") or "").strip()
            if (not target_code or top_code == target_code) and (not target_unit or unit == target_unit):
                try:
                    dec = Decimal(str(val))
                    if dec.is_finite():
                        return (
                            str(val),
                            dec,
                            unit,
                            f"/entry/{entry_index}/resource/valueQuantity/value",
                        )
                except InvalidOperation:
                    pass

    comps = fields.get("component")
    if isinstance(comps, list):
        for comp_i, comp in enumerate(comps):
            if not isinstance(comp, dict):
                continue
            comp_code = _primary_code({"code": comp.get("code")})
            cvq = comp.get("valueQuantity")
            if isinstance(cvq, dict):
                val = cvq.get("value")
                if not isinstance(val, bool) and isinstance(val, (int, float)):
                    unit = str(cvq.get("code") or cvq.get("unit") or "").strip()
                    if (not target_code or comp_code == target_code) and (not target_unit or unit == target_unit):
                        try:
                            dec = Decimal(str(val))
                            if dec.is_finite():
                                return (
                                    str(val),
                                    dec,
                                    unit,
                                    f"/entry/{entry_index}/resource/component/{comp_i}/valueQuantity/value",
                                )
                        except InvalidOperation:
                            pass

    # Fallback: single top-level numeric even if code was text-keyed
    if isinstance(top_vq, dict):
        val = top_vq.get("value")
        if not isinstance(val, bool) and isinstance(val, (int, float)):
            unit = str(top_vq.get("code") or top_vq.get("unit") or "").strip()
            try:
                dec = Decimal(str(val))
                if dec.is_finite():
                    return (
                        str(val),
                        dec,
                        unit,
                        f"/entry/{entry_index}/resource/valueQuantity/value",
                    )
            except InvalidOperation:
                pass
    vi = fields.get("valueInteger")
    if not isinstance(vi, bool) and isinstance(vi, int):
        return str(vi), Decimal(vi), "", f"/entry/{entry_index}/resource/valueInteger"
    return None


def _extract_dosage_text(fields: dict[str, Any]) -> str | None:
    di = fields.get("dosageInstruction")
    if isinstance(di, list) and di and isinstance(di[0], dict):
        txt = di[0].get("text")
        if isinstance(txt, str) and txt.strip():
            return txt.strip()[:120]
    dosage = fields.get("dosage")
    if isinstance(dosage, dict):
        txt = dosage.get("text")
        if isinstance(txt, str) and txt.strip():
            return txt.strip()[:120]
    return None


def _extract_reaction_text(fields: dict[str, Any]) -> str | None:
    rxns = fields.get("reaction")
    if not isinstance(rxns, list):
        return None
    parts = []
    for r in rxns[:2]:
        if not isinstance(r, dict):
            continue
        for m in r.get("manifestation") or []:
            lbl = _concept_label(m)
            if lbl and lbl not in parts:
                parts.append(lbl)
    return ", ".join(parts) if parts else None


def _extract_note_preview(graph: PatientTemporalGraph, idx: int) -> str | None:
    node = graph.nodes[idx]
    if node.decoded_attachments:
        txt = node.decoded_attachments[0].get("text", "").strip()
        if txt:
            return txt[:600]
    f = node.fields
    if isinstance(f.get("conclusion"), str) and f["conclusion"].strip():
        return f["conclusion"].strip()[:400]
    notes = f.get("note")
    if isinstance(notes, list) and notes and isinstance(notes[0], dict):
        t = notes[0].get("text")
        if isinstance(t, str) and t.strip():
            return t.strip()[:400]
    return None


def _infer_bundle_source(meta: dict[str, Any]) -> str:
    explicit = meta.get("source")
    if explicit in {"Synthea", "MIMIC-IV", "Uploaded"}:
        return str(explicit)
    split = str(meta.get("split") or "").lower()
    if split == "mimic":
        return "MIMIC-IV"
    if split == "uploaded":
        return "Uploaded"
    return "Synthea"


def build_clinical_snapshot_payload(patient_state: dict[str, Any]) -> dict[str, Any]:
    """Build persistent clinical strip/rail payload deterministically via PatientTemporalGraph."""
    graph: PatientTemporalGraph = patient_state["graph"]
    meta = patient_state["meta"]
    proj = patient_state["projection_v2"]
    cov = proj.get("coverage") or {}

    snap_data = graph.active_clinical_snapshot(
        max_per_category=12,
        recent_encounters=6,
        max_latest_observations=12,
        include_resolved_history=False,
    )

    # Patient identity
    patient_idx = snap_data["patient_entries"][0] if snap_data["patient_entries"] else None
    p_fields = graph.nodes[patient_idx].fields if patient_idx is not None else {}
    gender = str(p_fields.get("gender") or "unknown")
    birth_date = p_fields.get("birthDate") if isinstance(p_fields.get("birthDate"), str) else None

    all_dates = [n.date_str for n in graph.nodes.values() if n.date_str]
    latest_event_date = max(all_dates) if all_dates else None
    age = _compute_clinical_age(birth_date, latest_event_date)

    # Allergies (all recorded AllergyIntolerance entries, sorted high-criticality first)
    allergy_items = []
    for idx in snap_data["allergies"]:
        node = graph.nodes[idx]
        f = node.fields
        crit = str(f.get("criticality") or "").strip().lower()
        allergy_items.append(
            {
                "id": node.id,
                "entry_index": idx,
                "pointer": node.pointer,
                "label": _node_label(graph, idx),
                "criticality": crit or "unspecified",
                "clinical_status": _concept_label(f.get("clinicalStatus")) or node.status or "",
                "verification_status": _concept_label(f.get("verificationStatus")) or "",
                "reaction": _extract_reaction_text(f),
                "date": (node.date_str or "")[:10],
                "verbalized": graph.verbalize_node(idx),
            }
        )
    allergy_items.sort(
        key=lambda a: (
            _CRITICALITY_ORDER.get(a["criticality"], 3),
            0 if a["clinical_status"].lower() == "active" else 1,
            a["label"].lower(),
        )
    )

    # Active conditions (with counts across the full graph)
    all_cond_nodes = [n for n in graph.nodes.values() if n.resource_type == "Condition"]
    active_cond_total = sum(1 for n in all_cond_nodes if n.is_active)
    condition_items = []
    for idx in snap_data["active_conditions"][:10]:
        node = graph.nodes[idx]
        condition_items.append(
            {
                "id": node.id,
                "entry_index": idx,
                "pointer": node.pointer,
                "label": _node_label(graph, idx),
                "status": node.status or ("active" if node.is_active else "recorded"),
                "is_active": node.is_active,
                "date": (node.date_str or "")[:10],
                "code": _primary_code(node.fields),
                "verbalized": graph.verbalize_node(idx),
            }
        )

    # Active medications (skipping raw Medication definition-only nodes from duplicate list items)
    med_types = {"MedicationRequest", "MedicationStatement", "MedicationDispense", "MedicationAdministration"}
    all_med_nodes = [n for n in graph.nodes.values() if n.resource_type in med_types]
    active_med_total = sum(1 for n in all_med_nodes if n.is_active)
    med_items = []
    for idx in snap_data["active_medications"]:
        node = graph.nodes[idx]
        if node.resource_type == "Medication":
            continue
        med_items.append(
            {
                "id": node.id,
                "entry_index": idx,
                "pointer": node.pointer,
                "label": _node_label(graph, idx),
                "resource_type": node.resource_type,
                "status": node.status or ("active" if node.is_active else "recorded"),
                "is_active": node.is_active,
                "dosage": _extract_dosage_text(node.fields),
                "date": (node.date_str or "")[:10],
                "code": _primary_code(node.fields),
                "verbalized": graph.verbalize_node(idx),
            }
        )
        if len(med_items) >= 10:
            break

    # Latest key vitals & labs — group by Observation entry so multi-component BP stays clean!
    series_by_latest_idx: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for s in graph.series_list:
        series_by_latest_idx[s["latest"]["entry_index"]].append(s)

    vital_candidates = []
    for idx, slist in series_by_latest_idx.items():
        node = graph.nodes[idx]
        primary_s = slist[0]
        label = _node_label(graph, idx)
        if len(slist) == 1 and primary_s.get("display"):
            label = primary_s["display"]
        val_display = _node_value_display(node.fields) or f"{primary_s['latest']['value']} {primary_s['unit_code']}".strip()
        lbl_lower = label.lower()
        key_rank = 99
        for kw, rank in _KEY_VITAL_LAB_KEYWORDS:
            if kw in lbl_lower:
                key_rank = min(key_rank, rank)
        vital_candidates.append(
            (
                key_rank,
                -(node.timestamp or 0.0),
                {
                    "id": node.id,
                    "entry_index": idx,
                    "pointer": node.pointer,
                    "label": label,
                    "code": _primary_code(node.fields) or primary_s.get("code"),
                    "value": primary_s["latest"]["value"],
                    "unit": primary_s.get("unit_code") or "",
                    "value_display": val_display,
                    "date": (node.date_str or "")[:16],
                    "series_count": max(s.get("count", 1) for s in slist),
                    "has_collision": any(bool(s.get("collisions")) for s in slist),
                    "verbalized": graph.verbalize_node(idx),
                },
            )
        )
    vital_candidates.sort(key=lambda item: (item[0], item[1]))
    latest_vitals_labs = [item[2] for item in vital_candidates[:10]]

    # Recent encounters
    encounter_items = []
    for idx in snap_data["recent_encounters"][:6]:
        node = graph.nodes[idx]
        f = node.fields
        cls_obj = f.get("class") if isinstance(f.get("class"), dict) else {}
        period = f.get("period") if isinstance(f.get("period"), dict) else {}
        encounter_items.append(
            {
                "id": node.id,
                "entry_index": idx,
                "pointer": node.pointer,
                "label": _node_label(graph, idx),
                "status": node.status or "",
                "class_code": str(cls_obj.get("code") or ""),
                "date": (node.date_str or "")[:16],
                "end_date": str(period.get("end") or "")[:16],
                "verbalized": graph.verbalize_node(idx),
            }
        )

    return {
        "schema": "clinical-snapshot-v1",
        "identity": {
            "patient_id": meta["patient_id"],
            "alias": meta.get("alias"),
            "name": meta.get("name") or meta["patient_id"],
            "age": age,
            "gender": gender,
            "birth_date": birth_date,
            "source": _infer_bundle_source(meta),
            "split": meta.get("split", "unknown"),
            "total_resources": len(graph.nodes),
            "indexed_resources": sum((cov.get("included_counts") or {}).values()),
            "excluded_resources": sum((cov.get("excluded_counts") or {}).values()),
            "raw_tokens": int(meta.get("raw_tokens") or 0),
            "source_sha256": graph.snapshot.sha256,
            "patient_entry_index": patient_idx,
            "patient_pointer": graph.nodes[patient_idx].pointer if patient_idx is not None else None,
            "patient_verbalized": graph.verbalize_node(patient_idx) if patient_idx is not None else None,
        },
        "allergies": {
            "verified_zero": len(allergy_items) == 0,
            "total_count": len(allergy_items),
            "high_criticality_count": sum(1 for a in allergy_items if a["criticality"] == "high"),
            "items": allergy_items,
        },
        "active_conditions": {
            "total_count": len(all_cond_nodes),
            "active_count": active_cond_total,
            "items": condition_items,
        },
        "active_medications": {
            "total_count": len(all_med_nodes),
            "active_count": active_med_total,
            "items": med_items,
        },
        "latest_vitals_labs": {
            "total_series": len(graph.series_list),
            "items": latest_vitals_labs,
        },
        "recent_encounters": {
            "total_count": sum(1 for n in graph.nodes.values() if n.resource_type == "Encounter"),
            "items": encounter_items,
        },
    }


def _build_single_series_payload(
    graph: PatientTemporalGraph, series_meta: dict[str, Any], packed_set: set[int]
) -> dict[str, Any] | None:
    code = series_meta.get("code")
    display = series_meta.get("display") or code or "Laboratory Series"
    unit = str(series_meta.get("unit_code") or "").strip()
    collisions_raw = list(series_meta.get("collisions") or [])
    coll_entries = {e for c in collisions_raw for e in (c.get("entries") or [])}

    raw_points = []
    for idx in series_meta.get("entries") or []:
        node = graph.nodes.get(idx)
        if node is None:
            continue
        extracted = _extract_observation_point_value(node.fields, code, unit, idx)
        if extracted is None:
            continue
        val_str, dec_val, unit_str, val_pointer = extracted
        raw_points.append(
            {
                "id": node.id,
                "entry_index": idx,
                "pointer": val_pointer,
                "resource_pointer": node.pointer,
                "time": node.date_str or "",
                "timestamp": node.timestamp if node.timestamp is not None else 0.0,
                "value": _decimal_clean_str(dec_val),
                "raw_value": val_str,
                "decimal_value": dec_val,
                "numeric_value": float(dec_val),
                "unit": unit_str or unit,
                "code": code or "",
                "display": display,
                "is_collision": idx in coll_entries,
                "in_pack": idx in packed_set,
                "verbalized": graph.verbalize_node(idx),
            }
        )

    if not raw_points:
        return None

    raw_points.sort(key=lambda p: (p["timestamp"], p["time"], p["entry_index"]))
    earliest_dec: Decimal = raw_points[0]["decimal_value"]
    earliest_ts = raw_points[0]["timestamp"]
    latest_ts = raw_points[-1]["timestamp"]

    points_out = []
    for pos, pt in enumerate(raw_points):
        diff = pt["decimal_value"] - earliest_dec
        if pt["is_collision"]:
            role = "Same-Time Collision"
        elif pos == 0:
            role = "Earliest"
        elif pos == len(raw_points) - 1:
            role = "Latest"
        elif pt["timestamp"] == earliest_ts:
            role = "Earliest"
        elif pt["timestamp"] == latest_ts:
            role = "Latest"
        else:
            role = "Intermediate"

        points_out.append(
            {
                "id": pt["id"],
                "entry_index": pt["entry_index"],
                "pointer": pt["pointer"],
                "resource_pointer": pt["resource_pointer"],
                "time": pt["time"],
                "value": pt["value"],
                "numeric_value": pt["numeric_value"],
                "unit": pt["unit"],
                "code": pt["code"],
                "display": pt["display"],
                "role": role,
                "delta_from_earliest": _format_signed_decimal(diff),
                "is_collision": pt["is_collision"],
                "in_pack": pt["in_pack"],
                "verbalized": pt["verbalized"],
            }
        )

    delta_status = series_meta.get("delta_status") or "unavailable"
    delta_raw = series_meta.get("delta")
    signed_delta = None
    direction = "unavailable"
    if delta_status == "computed" and delta_raw is not None:
        try:
            d_dec = Decimal(str(delta_raw))
            signed_delta = _format_signed_decimal(d_dec)
            direction = "up" if d_dec > 0 else ("down" if d_dec < 0 else "flat")
        except InvalidOperation:
            signed_delta = str(delta_raw)

    collisions_out = []
    for c in collisions_raw:
        collisions_out.append(
            {
                "time": c.get("time") or "",
                "entries": list(c.get("entries") or []),
                "evidence_ids": list(c.get("evidence_ids") or []),
                "values": list(c.get("values") or []),
                "unit": unit,
            }
        )

    return {
        "code": code or "",
        "display": display,
        "unit": unit,
        "count": int(series_meta.get("count") or len(points_out)),
        "packed_point_count": sum(1 for p in points_out if p["in_pack"]),
        "earliest": points_out[0],
        "latest": points_out[-1],
        "delta": str(delta_raw) if delta_raw is not None else None,
        "signed_delta": signed_delta,
        "delta_status": delta_status,
        "direction": direction,
        "collisions": collisions_out,
        "points": points_out,
        "_entry_set": {p["entry_index"] for p in points_out},
    }


def _build_temporal_series_blocks(
    graph: PatientTemporalGraph, tool_trace: list[dict[str, Any]], packed_set: set[int]
) -> list[dict[str, Any]]:
    built_series: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()

    for step in tool_trace or []:
        if step.get("op") != "TEMPORAL_SERIES" and step.get("tool") != "temporal_extremes":
            continue
        cert_id = step.get("cert_id")
        for s_meta in step.get("series") or []:
            key = (str(s_meta.get("code") or s_meta.get("display") or ""), str(s_meta.get("unit_code") or ""))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            built = _build_single_series_payload(graph, s_meta, packed_set)
            if built is not None:
                built["_cert_id"] = cert_id
                built_series.append(built)

    if not built_series:
        return []

    # Group component sibling series sharing the exact same Observation entry_indices (e.g. Systolic + Diastolic BP)
    blocks: list[dict[str, Any]] = []
    consumed = [False] * len(built_series)

    for i, base in enumerate(built_series):
        if consumed[i]:
            continue
        consumed[i] = True
        group = [base]
        base_entries = base["_entry_set"]

        for j in range(i + 1, len(built_series)):
            if consumed[j]:
                continue
            cand = built_series[j]
            cand_entries = cand["_entry_set"]
            overlap = len(base_entries & cand_entries)
            min_len = min(len(base_entries), len(cand_entries))
            if min_len > 0 and overlap >= max(1, int(min_len * 0.8)) and cand["unit"] == base["unit"]:
                consumed[j] = True
                group.append(cand)
                if len(group) >= 3:
                    break

        # Clinical ordering: Systolic (8480-6) always before Diastolic (8462-4) in BP panels
        def _series_clinical_order(s_item: dict[str, Any]) -> tuple[int, str]:
            c = str(s_item.get("code") or "")
            low = str(s_item.get("display") or "").lower()
            if c == "8480-6" or "systolic" in low:
                return (0, c)
            if c == "8462-4" or "diastolic" in low:
                return (1, c)
            return (2, c)

        if len(group) > 1:
            group.sort(key=_series_clinical_order)
            shared_idx = next(iter(base_entries), None)
            panel_title = _node_label(graph, shared_idx) if shared_idx is not None else "Multi-Component Panel"
        else:
            panel_title = base["display"]

        cleaned_series = []
        for s in group:
            s_clean = {k: v for k, v in s.items() if not k.startswith("_")}
            cleaned_series.append(s_clean)

        blocks.append(
            {
                "type": "temporal_series_chart",
                "id": f"series-{len(blocks) + 1}",
                "cert_id": base.get("_cert_id"),
                "title": panel_title,
                "unit": base["unit"],
                "is_multi_series": len(cleaned_series) > 1,
                "series": cleaned_series,
            }
        )
        if len(blocks) >= 3:
            break

    return blocks


def _build_active_snapshot_block(
    graph: PatientTemporalGraph, step: dict[str, Any], packed_set: set[int]
) -> dict[str, Any] | None:
    matched = list(dict.fromkeys(step.get("matched_entries") or step.get("entries") or []))
    if not matched:
        return None

    sections: dict[str, list[dict[str, Any]]] = {
        "allergies": [],
        "conditions": [],
        "medications": [],
        "labs_vitals": [],
        "encounters": [],
        "notes": [],
    }
    med_types = {"MedicationRequest", "MedicationStatement", "MedicationDispense", "MedicationAdministration"}

    for idx in matched:
        node = graph.nodes.get(idx)
        if node is None or node.resource_type in {"Patient", "Medication"}:
            continue
        rt = node.resource_type
        item = {
            "id": node.id,
            "entry_index": idx,
            "pointer": node.pointer,
            "resource_type": rt,
            "label": _node_label(graph, idx),
            "status": node.status or "",
            "is_active": node.is_active,
            "value": _node_value_display(node.fields),
            "date": (node.date_str or "")[:16],
            "code": _primary_code(node.fields),
            "in_pack": idx in packed_set,
            "verbalized": graph.verbalize_node(idx),
        }
        if rt == "AllergyIntolerance":
            item["criticality"] = str(node.fields.get("criticality") or "unspecified").lower()
            item["reaction"] = _extract_reaction_text(node.fields)
            sections["allergies"].append(item)
        elif rt == "Condition":
            sections["conditions"].append(item)
        elif rt in med_types:
            item["dosage"] = _extract_dosage_text(node.fields)
            sections["medications"].append(item)
        elif rt == "Observation":
            sections["labs_vitals"].append(item)
        elif rt == "Encounter":
            cls_obj = node.fields.get("class") if isinstance(node.fields.get("class"), dict) else {}
            item["class_code"] = str(cls_obj.get("code") or "")
            sections["encounters"].append(item)
        elif rt in {"DocumentReference", "DiagnosticReport"}:
            item["preview"] = _extract_note_preview(graph, idx)
            sections["notes"].append(item)

    # Sort each section: packed first, active first, newest first
    for k, items in sections.items():
        items.sort(key=lambda x: (x["in_pack"], x["is_active"], x["date"]), reverse=True)
        sections[k] = items[:12]

    if not any(sections.values()):
        return None

    return {
        "type": "active_snapshot_card",
        "id": f"snapshot-{step.get('cert_id') or '1'}",
        "cert_id": step.get("cert_id"),
        "title": "Active Clinical Snapshot",
        "matched_count": len(matched),
        "packed_count": sum(1 for i in matched if i in packed_set),
        "sections": sections,
    }


def _build_episode_timeline_block(
    graph: PatientTemporalGraph, step: dict[str, Any], packed_set: set[int]
) -> dict[str, Any] | None:
    matched = list(dict.fromkeys(step.get("matched_entries") or step.get("entries") or []))
    if not matched:
        return None
    matched_set = set(matched)

    # Identify seed nodes from params or first entries
    raw_seeds = (step.get("params") or {}).get("resolved_seeds") or (step.get("params") or {}).get("seed_pointers") or []
    seed_indices: list[int] = []
    for sp in raw_seeds:
        try:
            s_idx = graph.resolve_index(sp)
            if s_idx in matched_set and s_idx not in seed_indices:
                seed_indices.append(s_idx)
        except KeyError:
            continue
    if not seed_indices:
        seed_indices = [i for i in matched if graph.nodes.get(i) and graph.nodes[i].resource_type == "Condition"][:2]

    seed_nodes = [
        {
            "id": graph.nodes[i].id,
            "entry_index": i,
            "pointer": graph.nodes[i].pointer,
            "resource_type": graph.nodes[i].resource_type,
            "label": _node_label(graph, i),
            "status": graph.nodes[i].status or "",
            "date": (graph.nodes[i].date_str or "")[:16],
            "in_pack": i in packed_set,
            "verbalized": graph.verbalize_node(i),
        }
        for i in seed_indices
        if i in graph.nodes
    ]

    # Group 2-hop star around Encounter nodes present in matched_set
    enc_indices = [i for i in matched if i in graph.nodes and graph.nodes[i].resource_type == "Encounter"]
    enc_indices.sort(key=lambda i: (-(graph.nodes[i].timestamp or 0.0), i))

    assigned: set[int] = set(enc_indices)
    episodes = []
    med_types = {"MedicationRequest", "MedicationStatement", "MedicationDispense", "MedicationAdministration"}

    def _make_child(idx: int) -> dict[str, Any]:
        n = graph.nodes[idx]
        child = {
            "id": n.id,
            "entry_index": idx,
            "pointer": n.pointer,
            "resource_type": n.resource_type,
            "label": _node_label(graph, idx),
            "status": n.status or "",
            "value": _node_value_display(n.fields),
            "date": (n.date_str or "")[:16],
            "in_pack": idx in packed_set,
            "verbalized": graph.verbalize_node(idx),
        }
        preview = _extract_note_preview(graph, idx)
        if preview:
            child["preview"] = preview
        return child

    for enc_idx in enc_indices[:6]:
        enc_node = graph.nodes[enc_idx]
        period = enc_node.fields.get("period") if isinstance(enc_node.fields.get("period"), dict) else {}
        cls_obj = enc_node.fields.get("class") if isinstance(enc_node.fields.get("class"), dict) else {}

        linked: list[int] = []
        for edge in list(graph.incoming.get(enc_idx, ())) + list(graph.outgoing.get(enc_idx, ())):
            nbr = edge.source if edge.target == enc_idx else edge.target
            if nbr in matched_set and nbr != enc_idx and nbr not in linked:
                nbr_node = graph.nodes.get(nbr)
                if nbr_node is not None and nbr_node.resource_type not in {"Patient", "Encounter", "Medication"}:
                    linked.append(nbr)
                    assigned.add(nbr)

        groups: dict[str, list[dict[str, Any]]] = {
            "conditions": [],
            "procedures": [],
            "medications": [],
            "diagnostic_reports": [],
            "notes": [],
            "observations": [],
            "other": [],
        }
        for c_idx in linked:
            rt = graph.nodes[c_idx].resource_type
            item = _make_child(c_idx)
            if rt == "Condition":
                groups["conditions"].append(item)
            elif rt == "Procedure":
                groups["procedures"].append(item)
            elif rt in med_types:
                groups["medications"].append(item)
            elif rt == "DiagnosticReport":
                groups["diagnostic_reports"].append(item)
            elif rt == "DocumentReference":
                groups["notes"].append(item)
            elif rt == "Observation":
                groups["observations"].append(item)
            else:
                groups["other"].append(item)

        # Sort children: packed first, then newest
        for gk in list(groups.keys()):
            groups[gk].sort(key=lambda x: (x["in_pack"], x["date"]), reverse=True)
            groups[gk] = groups[gk][:8]

        episodes.append(
            {
                "encounter": {
                    "id": enc_node.id,
                    "entry_index": enc_idx,
                    "pointer": enc_node.pointer,
                    "label": _node_label(graph, enc_idx),
                    "status": enc_node.status or "",
                    "class_code": str(cls_obj.get("code") or ""),
                    "date": (enc_node.date_str or "")[:16],
                    "end_date": str(period.get("end") or "")[:16],
                    "in_pack": enc_idx in packed_set,
                    "verbalized": graph.verbalize_node(enc_idx),
                },
                "total_linked": len(linked),
                "groups": {k: v for k, v in groups.items() if v},
            }
        )

    # Also keep direct non-encounter neighbors (e.g. Condition -> CarePlan / MedicationRequest without Encounter)
    unattached = [
        _make_child(i)
        for i in matched
        if i not in assigned
        and i not in seed_indices
        and i in graph.nodes
        and graph.nodes[i].resource_type not in {"Patient", "Encounter", "Medication"}
    ][:8]

    if not episodes and not unattached and not seed_nodes:
        return None

    return {
        "type": "episode_timeline",
        "id": f"episode-{step.get('cert_id') or '1'}",
        "cert_id": step.get("cert_id"),
        "title": "2-Hop Clinical Episode Timeline",
        "matched_count": len(matched),
        "packed_count": sum(1 for i in matched if i in packed_set),
        "seeds": seed_nodes,
        "episodes": episodes,
        "related_records": unattached,
    }


def _human_cert_scope(cert: dict[str, Any]) -> str:
    status = cert.get("status")
    op = cert.get("op") or ""
    params = cert.get("params") or {}
    rtypes = params.get("resource_types") or []
    terms = params.get("terms") or params.get("query_terms") or []
    codes = params.get("codes") or []
    scanned = cert.get("scanned_count")
    matched = int(cert.get("matched_count") or 0)
    packed = int(cert.get("packed_count") or 0)
    omitted = int(cert.get("omitted_count") or 0)
    raw_counts = cert.get("raw_counts_by_type") or {}

    if raw_counts:
        scope_parts = [f"{cnt} {rt}" for rt, cnt in sorted(raw_counts.items()) if cnt]
        scope_desc = " & ".join(scope_parts) if scope_parts else f"{scanned or 0} records"
    elif rtypes:
        scope_desc = f"{scanned} {' / '.join(rtypes[:3])}" if scanned is not None else " / ".join(rtypes[:3])
    elif scanned is not None:
        scope_desc = f"{scanned} chart records"
    else:
        scope_desc = op.lower().replace("_", " ")

    query_tag = ""
    if terms:
        query_tag = f" for {', '.join(str(t) for t in terms[:2])}"
    elif codes:
        query_tag = f" for code {', '.join(str(c) for c in codes[:2])}"

    if status == "VERIFIED_ABSENCE":
        return f"0 matches{query_tag} across {scope_desc}"
    if status == "COMPLETE":
        return f"Packed all {packed}/{matched} matched items{query_tag}"
    return f"Packed {packed}/{matched} matched items{query_tag}; {omitted} older items omitted by token budget"


def _build_proof_certificates_block(certificate: dict[str, Any] | None) -> dict[str, Any] | None:
    op_certs = (certificate or {}).get("operator_certificates") or []
    if not op_certs:
        return None
    certs_out = []
    for c in op_certs:
        certs_out.append(
            {
                "cert_id": c["cert_id"],
                "op": c["op"],
                "status": c["status"],
                "scanned_count": c.get("scanned_count"),
                "matched_count": int(c.get("matched_count") or 0),
                "packed_count": int(c.get("packed_count") or 0),
                "omitted_count": int(c.get("omitted_count") or 0),
                "omitted_by_type": c.get("omitted_by_type") or {},
                "raw_counts_by_type": c.get("raw_counts_by_type"),
                "params": c.get("params") or {},
                "scope_summary": _human_cert_scope(c),
                "summary_line": c.get("summary_line") or "",
            }
        )
    return {
        "type": "proof_certificates",
        "id": "proof-certificates",
        "certificates": certs_out,
    }


def build_ui_blocks(
    patient_state: dict[str, Any],
    tool_trace: list[dict[str, Any]] | None,
    certificate: dict[str, Any] | None,
    packed_entries: list[int] | None,
) -> list[dict[str, Any]]:
    """Build schema-driven ui_blocks[] directly from executed v15 GraphOps & #cert_N receipts."""
    graph: PatientTemporalGraph | None = patient_state.get("graph")
    if graph is None:
        return []
    trace = list(tool_trace or [])
    packed_set = set(packed_entries or [])
    blocks: list[dict[str, Any]] = []

    # 1. TEMPORAL_SERIES -> interactive single/multi-component chart(s)
    blocks.extend(_build_temporal_series_blocks(graph, trace, packed_set))

    # 2. ACTIVE_SNAPSHOT -> multi-section scannable overview card
    for step in trace:
        if step.get("op") == "ACTIVE_SNAPSHOT" or step.get("tool") == "active_snapshot":
            snap_block = _build_active_snapshot_block(graph, step, packed_set)
            if snap_block is not None:
                blocks.append(snap_block)
                break

    # 3. NEIGHBORHOOD -> 2-hop encounter episode timeline
    for step in trace:
        if step.get("op") == "NEIGHBORHOOD" or step.get("tool") == "join_references":
            ep_block = _build_episode_timeline_block(graph, step, packed_set)
            if ep_block is not None:
                blocks.append(ep_block)
                break

    # 4. #cert_N operator receipts -> always included whenever certificates exist
    cert_block = _build_proof_certificates_block(certificate)
    if cert_block is not None:
        blocks.append(cert_block)

    return blocks


def build_citation_previews(
    patient_state: dict[str, Any],
    answer: dict[str, Any] | None,
    certificate: dict[str, Any] | None,
    verification: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """Precompute hover previews (`verbalize_node()` + Tier-1/2/3 badges) for all cited eN and #cert_N pills."""
    graph: PatientTemporalGraph | None = patient_state.get("graph")
    previews: dict[str, dict[str, Any]] = {}

    final_ver = (verification or {}).get("final") or {}
    t1_ok = bool(final_ver.get("tier1_passed", True))
    t2_ok = bool(final_ver.get("tier2_passed", True))
    t3_scores = list(final_ver.get("tier3_scores") or [])

    cert_by_id = {
        c["cert_id"]: c
        for c in ((certificate or {}).get("operator_certificates") or [])
        if isinstance(c, dict) and c.get("cert_id")
    }

    for claim_idx, claim in enumerate((answer or {}).get("claims") or []):
        if not isinstance(claim, dict):
            continue
        t3_entry = t3_scores[claim_idx] if claim_idx < len(t3_scores) and isinstance(t3_scores[claim_idx], dict) else None
        t3_label = t3_entry.get("label") if t3_entry else None
        t3_entail = t3_entry.get("entailment") if t3_entry else None
        t3_contra = t3_entry.get("contradiction") if t3_entry else None

        for cit in claim.get("citations") or []:
            if not isinstance(cit, dict):
                continue
            cid = str(cit.get("id") or "").strip()
            ptr = str(cit.get("pointer") or "").strip()

            # Certificate citation (#cert_N)
            if cid.startswith("#cert_") or ptr.startswith("#cert_"):
                cert_key = cid if cid.startswith("#cert_") else ptr.split("/", 1)[0]
                c_obj = cert_by_id.get(cert_key)
                if cert_key not in previews:
                    previews[cert_key] = {
                        "kind": "certificate",
                        "id": cert_key,
                        "status": c_obj.get("status") if c_obj else "VERIFIED",
                        "op": c_obj.get("op") if c_obj else "",
                        "verbalized": (
                            _human_cert_scope(c_obj)
                            if c_obj
                            else f"Machine-verified completeness certificate {cert_key}."
                        ),
                        "summary_line": c_obj.get("summary_line") if c_obj else "",
                        "tier1_passed": t1_ok,
                        "tier2_passed": t2_ok,
                        "tier3_label": t3_label,
                        "tier3_entailment": t3_entail,
                        "tier3_contradiction": t3_contra,
                    }
                continue

            # Resource citation (eN / /entry/N/...)
            entry_idx = None
            if ptr.startswith("/entry/"):
                parts = ptr.split("/")
                if len(parts) >= 3 and parts[2].isdigit():
                    entry_idx = int(parts[2])
            elif cid.startswith("e") and cid[1:].isdigit():
                entry_idx = int(cid[1:])
            if entry_idx is None:
                continue
            key = f"e{entry_idx}"
            if key in previews or graph is None or entry_idx not in graph.nodes:
                continue
            node = graph.nodes[entry_idx]
            previews[key] = {
                "kind": "resource",
                "id": key,
                "entry_index": entry_idx,
                "pointer": node.pointer,
                "resource_type": node.resource_type,
                "date": (node.date_str or "")[:16],
                "verbalized": graph.verbalize_node(entry_idx),
                "tier1_passed": t1_ok,
                "tier2_passed": t2_ok,
                "tier3_label": t3_label,
                "tier3_entailment": t3_entail,
                "tier3_contradiction": t3_contra,
            }

    # Also register every operator certificate so certificate pills always have preview data
    for cert_key, c_obj in cert_by_id.items():
        if cert_key not in previews:
            previews[cert_key] = {
                "kind": "certificate",
                "id": cert_key,
                "status": c_obj.get("status") or "COMPLETE",
                "op": c_obj.get("op") or "",
                "verbalized": _human_cert_scope(c_obj),
                "summary_line": c_obj.get("summary_line") or "",
                "tier1_passed": t1_ok,
                "tier2_passed": t2_ok,
                "tier3_label": None,
                "tier3_entailment": None,
                "tier3_contradiction": None,
            }

    return previews
