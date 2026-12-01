import bisect
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
import re

from data_eda.evidence import pointer_get
from data_eda.normalize import (
    BILLING_ADMIN_TYPES,
    OMITTED_FIELDS,
    _decode_text_attachments,
    _escape_pointer_token,
    project,
)


# Non-clinical metadata date keys that must NEVER create clinical temporal containment edges.
BLOCKED_METADATA_DATE_FIELDS = frozenset({
    "manufactureDate",
    "expirationDate",
    "birthDate",
    "deceasedDateTime",
    "lastUpdated",
    "meta",
})

# Generic HL7 FHIR R4 clinical event date/instant fields (checked in priority order).
CLINICAL_EVENT_DATE_FIELDS = (
    "effectiveDateTime",
    "effectiveInstant",
    "occurrenceDateTime",
    "performedDateTime",
    "authoredOn",
    "recordedDate",
    "recorded",
    "onsetDateTime",
    "issued",
    "date",
    "started",
    "created",
    "whenHandedOver",
    "whenPrepared",
    "dateAsserted",
)

# Generic HL7 FHIR R4 clinical event period fields.
CLINICAL_EVENT_PERIOD_FIELDS = (
    "effectivePeriod",
    "occurrencePeriod",
    "performedPeriod",
    "onsetPeriod",
    "period",
)

ACTIVE_STATUS_VALUES = frozenset({
    "active",
    "in-progress",
    "recurrence",
    "relapse",
    "confirmed",
    "on-hold",
    "current",
})

INACTIVE_OBSERVATION_STATUSES = frozenset({
    "entered-in-error",
    "cancelled",
})

_ISO_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ENTRY_POINTER_RE = re.compile(r"^/entry/(0|[1-9][0-9]*)(?:/.*)?$")
_EVIDENCE_ID_RE = re.compile(r"^e(0|[1-9][0-9]*)$")
_WHITESPACE_RE = re.compile(r"\s+")

# Generic FHIR concept/title fields used by verbalize_node() across common and unseen resource types.
_GENERIC_CONCEPT_KEYS = (
    "code",
    "medicationCodeableConcept",
    "vaccineCode",
    "type",
    "serviceType",
    "oralDiet",
    "itemCodeableConcept",
    "productCodeableConcept",
    "suppliedItem",
    "deviceName",
    "description",
    "title",
    "focus",
    "reasonCode",
    "category",
)


def _parse_iso_timestamp(value):
    """Parse ISO-8601 datetime or YYYY-MM-DD string into (epoch_seconds, clean_iso_str, has_time_tz)."""
    if not isinstance(value, str):
        return None
    s = value.strip()
    if not s:
        return None
    if _ISO_DATE_ONLY_RE.match(s):
        try:
            dt = datetime.fromisoformat(s).replace(tzinfo=timezone.utc)
            return dt.timestamp(), s, False
        except ValueError:
            return None
    try:
        iso_norm = s[:-1] + "+00:00" if s.endswith("Z") else s
        dt = datetime.fromisoformat(iso_norm)
        has_tz = dt.tzinfo is not None
        if not has_tz:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp(), s, ("T" in s and has_tz)
    except ValueError:
        if len(s) >= 10 and _ISO_DATE_ONLY_RE.match(s[:10]):
            try:
                dt = datetime.fromisoformat(s[:10]).replace(tzinfo=timezone.utc)
                return dt.timestamp(), s[:10], False
            except ValueError:
                return None
        return None


def _extract_clinical_timing(fields):
    """Return (start_ts, end_ts, raw_str, field_name) from clinical timing fields, blocking metadata dates."""
    for key in CLINICAL_EVENT_DATE_FIELDS:
        if key in BLOCKED_METADATA_DATE_FIELDS:
            continue
        parsed = _parse_iso_timestamp(fields.get(key))
        if parsed is not None:
            ts, raw, _ = parsed
            return ts, ts, raw, key

    for pkey in CLINICAL_EVENT_PERIOD_FIELDS:
        if pkey in BLOCKED_METADATA_DATE_FIELDS:
            continue
        period = fields.get(pkey)
        if isinstance(period, dict):
            p_start = _parse_iso_timestamp(period.get("start"))
            p_end = _parse_iso_timestamp(period.get("end"))
            if p_start is not None and p_end is not None:
                s_ts, s_raw, _ = p_start
                e_ts, _, _ = p_end
                return s_ts, max(e_ts, s_ts), s_raw, f"{pkey}/start"
            if p_start is not None:
                s_ts, s_raw, _ = p_start
                return s_ts, s_ts, s_raw, f"{pkey}/start"
            if p_end is not None:
                e_ts, e_raw, _ = p_end
                return e_ts, e_ts, e_raw, f"{pkey}/end"

    # Generic fallback for unseen FHIR R4 clinical resources with custom *DateTime / *Period keys,
    # strictly excluding blocked metadata date fields.
    for key, val in fields.items():
        if key in BLOCKED_METADATA_DATE_FIELDS or key == "abatementDateTime":
            continue
        if key.endswith(("DateTime", "Instant", "Date")) and isinstance(val, str):
            parsed = _parse_iso_timestamp(val)
            if parsed is not None:
                ts, raw, _ = parsed
                return ts, ts, raw, key
        elif key.endswith("Period") and isinstance(val, dict):
            p_start = _parse_iso_timestamp(val.get("start"))
            p_end = _parse_iso_timestamp(val.get("end"))
            if p_start is not None:
                s_ts, s_raw, _ = p_start
                e_ts = p_end[0] if p_end is not None else s_ts
                return s_ts, max(e_ts, s_ts), s_raw, f"{key}/start"

    return None, None, None, None


def _extract_status_and_active(resource_type, fields):
    """Extract normalized status string and generic active-state boolean across FHIR R4 resources."""
    clin = fields.get("clinicalStatus")
    if isinstance(clin, dict):
        for c in clin.get("coding") or []:
            if isinstance(c, dict) and isinstance(c.get("code"), str) and c["code"].strip():
                code = c["code"].strip().lower()
                has_abatement = bool(fields.get("abatementDateTime") or fields.get("abatementPeriod"))
                is_act = (code in ACTIVE_STATUS_VALUES) and not has_abatement
                return code, is_act
        if isinstance(clin.get("text"), str) and clin["text"].strip():
            code = clin["text"].strip().lower()
            return code, code in ACTIVE_STATUS_VALUES

    raw_status = fields.get("status")
    if isinstance(raw_status, str) and raw_status.strip():
        st = raw_status.strip().lower()
        if resource_type in {"Observation", "DiagnosticReport", "ImagingStudy"}:
            return st, st in {"final", "amended", "corrected"}
        if resource_type == "DocumentReference":
            return st, st == "current"
        return st, st in ACTIVE_STATUS_VALUES

    # Condition without explicit clinicalStatus: active if no abatement recorded.
    if resource_type == "Condition":
        has_abatement = bool(fields.get("abatementDateTime") or fields.get("abatementPeriod"))
        return ("resolved" if has_abatement else "active"), (not has_abatement)

    return "", False


def _iter_reference_links(container):
    """Recursively discover all {'reference': '...'} links anywhere in a FHIR resource."""
    stack = [("", container)]
    while stack:
        path, cur = stack.pop()
        t = type(cur)
        if t is dict:
            ref = cur.get("reference")
            if type(ref) is str and ref:
                yield (f"{path}/reference" if path else "reference"), ref
            for k, v in cur.items():
                if k == "reference":
                    continue
                vt = type(v)
                if vt is dict or vt is list:
                    stack.append((f"{path}/{k}" if path else k, v))
        elif t is list:
            for idx in range(len(cur) - 1, -1, -1):
                item = cur[idx]
                it = type(item)
                if it is dict or it is list:
                    stack.append((f"{path}/{idx}" if path else str(idx), item))


def _extract_concept_label(val):
    """Extract human-readable text from a FHIR CodeableConcept, Coding, HumanName, or nested item."""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, dict):
        if isinstance(val.get("text"), str) and val["text"].strip():
            return val["text"].strip()
        if isinstance(val.get("display"), str) and val["display"].strip():
            return val["display"].strip()
        if isinstance(val.get("name"), str) and val["name"].strip():
            return val["name"].strip()
        codings = val.get("coding")
        if isinstance(codings, list):
            for c in codings:
                if isinstance(c, dict):
                    if isinstance(c.get("display"), str) and c["display"].strip():
                        return c["display"].strip()
                    if isinstance(c.get("code"), str) and c["code"].strip():
                        code_txt = c["code"].strip()
                        if any(ch.isalpha() for ch in code_txt):
                            return code_txt
                        sys_s = c.get("system", "")
                        short_sys = sys_s.rstrip("/").rsplit("/", 1)[-1] if sys_s else ""
                        return f"{short_sys}:{code_txt}" if short_sys else code_txt
        # Nested suppliedItem / oralDiet / deviceName structures
        for sub_k in ("itemCodeableConcept", "type", "code", "name"):
            if sub_k in val:
                lbl = _extract_concept_label(val[sub_k])
                if lbl:
                    return lbl
        if isinstance(val.get("code"), str) and val["code"].strip():
            return val["code"].strip()
    if isinstance(val, list):
        for item in val:
            lbl = _extract_concept_label(item)
            if lbl:
                return lbl
    return ""


def _format_human_name(names):
    if not isinstance(names, list) or not names:
        return ""
    n = names[0]
    if not isinstance(n, dict):
        return ""
    if isinstance(n.get("text"), str) and n["text"].strip():
        return n["text"].strip()
    given = " ".join(g for g in (n.get("given") or []) if isinstance(g, str))
    family = n.get("family") if isinstance(n.get("family"), str) else ""
    return " ".join(p for p in (given, family) if p).strip()


def _format_quantity(vq):
    if not isinstance(vq, dict):
        return ""
    val = vq.get("value")
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        return ""
    comp = vq.get("comparator", "")
    unit = vq.get("unit") or vq.get("code") or ""
    return f"{comp}{val} {unit}".strip()


def _estimate_payload_chars(obj) -> int:
    """Fast recursive character-footprint estimate (knapsack weight proxy, zero JSON serialization cost)."""
    t = type(obj)
    if t is str:
        return len(obj) + 2
    if t is dict:
        total = 2
        for k, v in obj.items():
            total += len(k) + 4 + _estimate_payload_chars(v)
        return total
    if t is list:
        total = 2
        for item in obj:
            total += 1 + _estimate_payload_chars(item)
        return total
    if obj is None:
        return 4
    return 8


@dataclass(slots=True)
class GraphEdge:
    source: int
    target: int
    kind: str  # "REFERENCE" | "DURING_ENCOUNTER" | "NEXT_READING"
    path: str


@dataclass(slots=True)
class GraphNode:
    entry_index: int
    id: str
    pointer: str
    resource_type: str
    resource_id: str | None
    full_url: str | None
    fields: dict
    decoded_attachments: list
    timestamp: float | None
    end_timestamp: float | None
    date_str: str | None
    timestamp_field: str | None
    status: str
    is_active: bool
    is_super_hub: bool
    is_billing_admin: bool
    in_projection_v2: bool
    approx_chars: int = 0
    _unit_cache: dict | None = None

    def to_unit(self):
        """Return a lossless projection-compatible unit dict preserving exact RFC 6901 locators."""
        if self._unit_cache is not None:
            return self._unit_cache
        locators = {
            k: {"pointer": f"{self.pointer}/{_escape_pointer_token(k)}", "value": v}
            for k, v in self.fields.items()
        }
        unit = {
            "id": self.id,
            "entry_index": self.entry_index,
            "full_url": self.full_url,
            "resource_version": (self.fields.get("meta") or {}).get("versionId")
            if isinstance(self.fields.get("meta"), dict)
            else None,
            "fields": self.fields,
            "locators": locators,
        }
        if self.decoded_attachments:
            unit["decoded_attachments"] = self.decoded_attachments
        self._unit_cache = unit
        return unit


class PatientTemporalGraph:
    """Deterministic, pointer-preserving FHIR R4 Temporal Graph over a single patient Bundle."""

    def __init__(self, snapshot, projection_v2=None):
        self.snapshot = snapshot
        self.projection_v2 = projection_v2 if projection_v2 is not None else project(snapshot, schema="v2")
        self.nodes: dict[int, GraphNode] = {}
        self.outgoing: dict[int, list[GraphEdge]] = defaultdict(list)
        self.incoming: dict[int, list[GraphEdge]] = defaultdict(list)
        self.unresolved_references: list[dict] = []
        self.series_by_code: dict[str, list[dict]] = defaultdict(list)
        self.series_list: list[dict] = []
        self._by_full_url: dict[str, int] = {}
        self._by_type_id: dict[str, int] = {}
        self._patient_indices: list[int] = []
        self._encounter_indices: list[int] = []

        self._build()

    @classmethod
    def from_snapshot(cls, snapshot, projection_v2=None):
        return cls(snapshot, projection_v2=projection_v2)

    def _build(self):
        proj_units_by_idx = {u["entry_index"]: u for u in self.projection_v2.get("units", [])}

        full_url_Seen: dict[str, list[int]] = defaultdict(list)
        type_id_seen: dict[str, list[int]] = defaultdict(list)

        # Pass 1: Materialize nodes for every valid FHIR resource entry in the bundle.
        for idx, entry in enumerate(self.snapshot.entries):
            if not isinstance(entry, dict):
                continue
            resource = entry.get("resource")
            if not isinstance(resource, dict):
                continue
            rtype = resource.get("resourceType")
            if not isinstance(rtype, str) or not rtype:
                continue

            full_url = entry.get("fullUrl") if isinstance(entry.get("fullUrl"), str) else None
            res_id = resource.get("id") if isinstance(resource.get("id"), str) and resource.get("id") else None
            if full_url:
                full_url_Seen[full_url].append(idx)
            if res_id:
                type_id_seen[f"{rtype}/{res_id}"].append(idx)

            p_unit = proj_units_by_idx.get(idx)
            base_ptr = f"/entry/{idx}/resource"
            if p_unit is not None:
                fields = p_unit["fields"]
                decoded = p_unit.get("decoded_attachments") or []
                in_proj = True
            else:
                fields = {k: v for k, v in resource.items() if k not in OMITTED_FIELDS}
                decoded, _ = _decode_text_attachments(resource, base_ptr)
                in_proj = False

            ts, end_ts, date_s, ts_field = _extract_clinical_timing(fields)
            status, is_active = _extract_status_and_active(rtype, fields)
            is_hub = rtype == "Patient"
            is_billing = rtype in BILLING_ADMIN_TYPES
            approx_chars = _estimate_payload_chars(fields)
            if decoded:
                for att in decoded:
                    try:
                        raw_b64 = pointer_get(fields, "/" + att["field"])
                        if isinstance(raw_b64, str):
                            approx_chars -= max(len(raw_b64) - len(att.get("text", "")), 0)
                    except Exception:
                        pass
                approx_chars = max(approx_chars, 64)

            node = GraphNode(
                entry_index=idx,
                id=f"e{idx}",
                pointer=base_ptr,
                resource_type=rtype,
                resource_id=res_id,
                full_url=full_url,
                fields=fields,
                decoded_attachments=decoded,
                timestamp=ts,
                end_timestamp=end_ts,
                date_str=date_s,
                timestamp_field=ts_field,
                status=status,
                is_active=is_active,
                is_super_hub=is_hub,
                is_billing_admin=is_billing,
                in_projection_v2=in_proj,
                approx_chars=approx_chars,
                _unit_cache=p_unit,
            )
            self.nodes[idx] = node
            if is_hub:
                self._patient_indices.append(idx)
            elif rtype == "Encounter":
                self._encounter_indices.append(idx)

        self._by_full_url = {k: v[0] for k, v in full_url_Seen.items() if len(v) == 1}
        self._by_type_id = {k: v[0] for k, v in type_id_seen.items() if len(v) == 1}

        # Pass 2: Generic recursive reference edge discovery across all nested dicts/lists.
        has_explicit_encounter: set[int] = set()
        for src_idx, node in self.nodes.items():
            seen_targets: set[tuple[int, str]] = set()
            for path, ref_str in _iter_reference_links(node.fields):
                dst_idx = self._resolve_reference_string(ref_str)
                if dst_idx is None:
                    self.unresolved_references.append({
                        "source": src_idx,
                        "path": path,
                        "reference": ref_str,
                    })
                    continue
                if dst_idx == src_idx or dst_idx not in self.nodes:
                    continue
                dedup_key = (dst_idx, path)
                if dedup_key in seen_targets:
                    continue
                seen_targets.add(dedup_key)
                edge = GraphEdge(source=src_idx, target=dst_idx, kind="REFERENCE", path=path)
                self.outgoing[src_idx].append(edge)
                self.incoming[dst_idx].append(edge)
                dst_type = self.nodes[dst_idx].resource_type
                if dst_type == "Encounter":
                    has_explicit_encounter.add(src_idx)
                elif node.resource_type == "Encounter":
                    has_explicit_encounter.add(dst_idx)

        # Pass 3: Schema-safe DURING_ENCOUNTER interval containment (O(N log E)).
        self._build_temporal_containment_edges(has_explicit_encounter)

        # Pass 4: Generic chronological numeric Observation value series (NEXT_READING).
        self._build_observation_series()

    def _resolve_reference_string(self, ref_str: str) -> int | None:
        idx = self._by_full_url.get(ref_str)
        if idx is not None:
            return idx
        idx = self._by_type_id.get(ref_str)
        if idx is not None:
            return idx
        if "/" in ref_str:
            cleaned = ref_str.split("/_history/", 1)[0].rstrip("/")
            parts = cleaned.rsplit("/", 2)
            if len(parts) >= 2:
                rel = f"{parts[-2]}/{parts[-1]}"
                return self._by_type_id.get(rel)
        return None

    def _build_temporal_containment_edges(self, has_explicit_encounter: set[int], tolerance_seconds: float = 86400.0):
        enc_intervals = []
        max_duration = 0.0
        for enc_idx in self._encounter_indices:
            enc_node = self.nodes[enc_idx]
            if enc_node.timestamp is None:
                continue
            s_ts = enc_node.timestamp
            e_ts = enc_node.end_timestamp if enc_node.end_timestamp is not None else s_ts
            e_ts = max(e_ts, s_ts)
            max_duration = max(max_duration, e_ts - s_ts)
            enc_intervals.append((s_ts, e_ts, enc_idx))

        if not enc_intervals:
            return

        enc_intervals.sort(key=lambda item: (item[0], item[1], item[2]))
        starts = [item[0] for item in enc_intervals]

        for idx, node in self.nodes.items():
            if (
                node.is_super_hub
                or node.is_billing_admin
                or node.resource_type == "Encounter"
                or idx in has_explicit_encounter
                or node.timestamp is None
            ):
                continue

            n_start = node.timestamp
            n_end = node.end_timestamp if node.end_timestamp is not None else n_start
            right = bisect.bisect_right(starts, n_end + tolerance_seconds)
            best_exact = None  # (duration, enc_idx)
            best_near = None   # (distance, duration, enc_idx)

            for pos in range(right - 1, -1, -1):
                es, ee, enc_idx = enc_intervals[pos]
                if es + max_duration + tolerance_seconds < n_start:
                    break
                if ee + tolerance_seconds < n_start:
                    continue
                dur = ee - es
                # Exact overlap with [es, ee]
                if es <= n_end and ee >= n_start:
                    cand = (dur, enc_idx)
                    if best_exact is None or cand < best_exact:
                        best_exact = cand
                else:
                    dist = (es - n_end) if n_end < es else (n_start - ee)
                    if dist <= tolerance_seconds:
                        cand_near = (dist, dur, enc_idx)
                        if best_near is None or cand_near < best_near:
                            best_near = cand_near

            chosen_enc = best_exact[1] if best_exact is not None else (best_near[2] if best_near is not None else None)
            if chosen_enc is not None:
                edge = GraphEdge(
                    source=idx,
                    target=chosen_enc,
                    kind="DURING_ENCOUNTER",
                    path=node.timestamp_field or "temporal_window",
                )
                self.outgoing[idx].append(edge)
                self.incoming[chosen_enc].append(edge)

    def _build_observation_series(self):
        groups: dict[tuple, list[dict]] = defaultdict(list)

        def _extract_numeric(item_dict):
            vq = item_dict.get("valueQuantity")
            if isinstance(vq, dict):
                val = vq.get("value")
                if not isinstance(val, bool) and isinstance(val, (int, float)):
                    try:
                        dec = Decimal(str(val))
                        if dec.is_finite():
                            unit_code = str(vq.get("code") or vq.get("unit") or "").strip()
                            has_comp = "comparator" in vq and bool(vq.get("comparator"))
                            return str(val), dec, unit_code, has_comp
                    except InvalidOperation:
                        return None
            vi = item_dict.get("valueInteger")
            if not isinstance(vi, bool) and isinstance(vi, int):
                return str(vi), Decimal(vi), "", False
            return None

        def _code_tuple(code_obj):
            if not isinstance(code_obj, dict):
                return None
            for c in code_obj.get("coding") or []:
                if isinstance(c, dict) and isinstance(c.get("code"), str) and c["code"].strip():
                    code_s = c["code"].strip()
                    disp_s = (
                        c.get("display")
                        if isinstance(c.get("display"), str) and c["display"].strip()
                        else (code_obj.get("text") if isinstance(code_obj.get("text"), str) else code_s)
                    )
                    return str(c.get("system") or ""), code_s, disp_s
            if isinstance(code_obj.get("text"), str) and code_obj["text"].strip():
                txt = code_obj["text"].strip()
                return "text", txt.lower(), txt
            return None

        for idx, node in self.nodes.items():
            if node.resource_type != "Observation":
                continue
            if node.status in INACTIVE_OBSERVATION_STATUSES or node.timestamp is None:
                continue
            fields = node.fields
            # Group by assay qualifiers (method, bodySite); never split by per-draw Specimen/<uuid> tube references.
            ctx_sig = json.dumps(
                {k: fields.get(k) for k in ("method", "bodySite") if fields.get(k) is not None},
                sort_keys=True,
            )
            top_num = _extract_numeric(fields)
            if top_num is not None:
                ct = _code_tuple(fields.get("code"))
                if ct is not None:
                    system_s, code_s, disp_s = ct
                    val_str, dec_val, unit_code, has_comp = top_num
                    groups[(system_s, code_s, unit_code, ctx_sig)].append({
                        "entry_index": idx,
                        "id": node.id,
                        "pointer": node.pointer,
                        "system": system_s,
                        "code": code_s,
                        "display": disp_s,
                        "value": val_str,
                        "decimal_value": dec_val,
                        "unit_code": unit_code,
                        "has_comparator": has_comp,
                        "timestamp": node.timestamp,
                        "time": node.date_str,
                    })
            components = fields.get("component")
            if isinstance(components, list):
                for comp in components:
                    if not isinstance(comp, dict):
                        continue
                    comp_num = _extract_numeric(comp)
                    if comp_num is None:
                        continue
                    ct = _code_tuple(comp.get("code"))
                    if ct is None:
                        continue
                    system_s, code_s, disp_s = ct
                    val_str, dec_val, unit_code, has_comp = comp_num
                    groups[(system_s, code_s, unit_code, ctx_sig)].append({
                        "entry_index": idx,
                        "id": node.id,
                        "pointer": node.pointer,
                        "system": system_s,
                        "code": code_s,
                        "display": disp_s,
                        "value": val_str,
                        "decimal_value": dec_val,
                        "unit_code": unit_code,
                        "has_comparator": has_comp,
                        "timestamp": node.timestamp,
                        "time": node.date_str,
                    })

        for key, raw_items in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0][1], kv[0][2])):
            raw_items.sort(key=lambda r: (r["timestamp"], r["entry_index"]))
            deduped = []
            seen_exact = set()
            replays_removed = 0
            for item in raw_items:
                sig = (item["timestamp"], item["decimal_value"])
                if sig in seen_exact:
                    replays_removed += 1
                    continue
                seen_exact.add(sig)
                deduped.append(item)

            # Build NEXT_READING chain across distinct readings in chronological order.
            code_label = key[1]
            for pos in range(len(deduped) - 1):
                u_idx = deduped[pos]["entry_index"]
                v_idx = deduped[pos + 1]["entry_index"]
                if u_idx != v_idx:
                    edge = GraphEdge(
                        source=u_idx,
                        target=v_idx,
                        kind="NEXT_READING",
                        path=f"series:{code_label}",
                    )
                    self.outgoing[u_idx].append(edge)
                    self.incoming[v_idx].append(edge)

            by_ts: dict[float, list[dict]] = defaultdict(list)
            for item in deduped:
                by_ts[item["timestamp"]].append(item)
            collisions = []
            for ts_val, group in sorted(by_ts.items(), key=lambda kv: kv[0]):
                if len({g["decimal_value"] for g in group}) > 1:
                    collisions.append({
                        "time": group[0]["time"],
                        "entries": [g["entry_index"] for g in group],
                        "evidence_ids": [g["id"] for g in group],
                        "values": [g["value"] for g in group],
                    })

            first, last = deduped[0], deduped[-1]
            if len(deduped) < 2:
                delta_status, delta_str = "insufficient_count", None
            elif first["has_comparator"] or last["has_comparator"]:
                delta_status, delta_str = "censored_comparator", None
            elif len({g["decimal_value"] for g in by_ts[first["timestamp"]]}) > 1 or len(
                {g["decimal_value"] for g in by_ts[last["timestamp"]]}
            ) > 1:
                delta_status, delta_str = "ambiguous_endpoint_collision", None
            else:
                delta_status = "computed"
                delta_str = str(last["decimal_value"] - first["decimal_value"])

            series_obj = {
                "system": key[0],
                "code": key[1],
                "display": first["display"],
                "unit_code": key[2],
                "count": len(deduped),
                "deduplicated_replays": replays_removed,
                "earliest": {
                    "id": first["id"],
                    "entry_index": first["entry_index"],
                    "pointer": first["pointer"],
                    "value": first["value"],
                    "time": first["time"],
                },
                "latest": {
                    "id": last["id"],
                    "entry_index": last["entry_index"],
                    "pointer": last["pointer"],
                    "value": last["value"],
                    "time": last["time"],
                },
                "delta_status": delta_status,
                "delta": delta_str,
                "collisions": collisions,
                "entries": list(dict.fromkeys(g["entry_index"] for g in deduped)),
            }
            self.series_list.append(series_obj)
            self.series_by_code[key[1]].append(series_obj)

    def resolve_index(self, ref_or_pointer) -> int:
        """Resolve an int entry_index, 'e12' evidence ID, RFC 6901 pointer, or FHIR reference to entry_index."""
        if isinstance(ref_or_pointer, int) and not isinstance(ref_or_pointer, bool):
            if ref_or_pointer in self.nodes:
                return ref_or_pointer
            raise KeyError(f"Unknown node index: {ref_or_pointer}")
        if isinstance(ref_or_pointer, GraphNode):
            return ref_or_pointer.entry_index
        if isinstance(ref_or_pointer, str):
            s = ref_or_pointer.strip()
            m_ptr = _ENTRY_POINTER_RE.match(s)
            if m_ptr:
                idx = int(m_ptr.group(1))
                if idx in self.nodes:
                    return idx
                raise KeyError(f"Pointer index out of graph: {s}")
            m_eid = _EVIDENCE_ID_RE.match(s)
            if m_eid:
                idx = int(m_eid.group(1))
                if idx in self.nodes:
                    return idx
                raise KeyError(f"Evidence ID out of graph: {s}")
            resolved = self._resolve_reference_string(s)
            if resolved is not None and resolved in self.nodes:
                return resolved
        raise KeyError(f"Cannot resolve node reference: {ref_or_pointer!r}")

    def _node_recent_sort_key(self, idx: int):
        node = self.nodes[idx]
        active_rank = 0 if node.is_active else 1
        has_ts_rank = 0 if node.timestamp is not None else 1
        neg_ts = -node.timestamp if node.timestamp is not None else 0.0
        return (active_rank, has_ts_rank, neg_ts, -idx)

    def neighborhood(
        self,
        seed_pointers,
        max_hops: int = 2,
        allowed_types=None,
        exclude_types=None,
        preferred_types=None,
        max_nodes: int = 64,
        include_temporal: bool = True,
        include_series_edges: bool = False,
        include_billing: bool = False,
    ) -> dict:
        """General bounded multi-hop graph traversal with super-hub protection and inverse-frequency type balancing."""
        hops = max(0, int(max_hops))
        cap = max(1, int(max_nodes))
        allowed_set = set(allowed_types) if allowed_types is not None else None
        excluded_set = set(exclude_types) if exclude_types is not None else set()
        preferred_set = set(preferred_types) if preferred_types else None
        explicit_billing = bool(allowed_set and (allowed_set & BILLING_ADMIN_TYPES))
        allow_billing = include_billing or explicit_billing
        allow_patient_output = allowed_set is not None and "Patient" in allowed_set

        allowed_edge_kinds = {"REFERENCE"}
        if include_temporal:
            allowed_edge_kinds.add("DURING_ENCOUNTER")
        if include_series_edges:
            allowed_edge_kinds.add("NEXT_READING")

        seeds = []
        for sp in seed_pointers or []:
            try:
                idx = self.resolve_index(sp)
            except KeyError:
                continue
            if idx not in seeds:
                seeds.append(idx)

        visited_hop: dict[int, int] = {idx: 0 for idx in seeds}
        best_edge_kind: dict[int, str] = {idx: "SEED" for idx in seeds}
        edges_traversed: list[dict] = []
        frontier = [idx for idx in seeds if not self.nodes[idx].is_super_hub]

        for hop in range(1, hops + 1):
            if not frontier:
                break
            next_frontier = []
            for src_idx in frontier:
                src_node = self.nodes[src_idx]
                if src_node.is_super_hub:
                    continue
                # Traverse both outgoing and incoming edges (enables 2-hop Encounter stars).
                for direction, edge_list in (("outgoing", self.outgoing.get(src_idx, ())), ("incoming", self.incoming.get(src_idx, ()))):
                    for edge in edge_list:
                        if edge.kind not in allowed_edge_kinds:
                            continue
                        nbr_idx = edge.target if direction == "outgoing" else edge.source
                        nbr_node = self.nodes.get(nbr_idx)
                        if nbr_node is None:
                            continue
                        if nbr_node.is_billing_admin and not allow_billing:
                            continue
                        if nbr_node.is_super_hub and not allow_patient_output:
                            continue

                        edges_traversed.append({
                            "hop": hop,
                            "source": edge.source,
                            "target": edge.target,
                            "direction": direction,
                            "kind": edge.kind,
                            "path": edge.path,
                        })
                        if nbr_idx not in visited_hop:
                            visited_hop[nbr_idx] = hop
                            best_edge_kind[nbr_idx] = edge.kind
                            if not nbr_node.is_super_hub:
                                next_frontier.append(nbr_idx)
                        elif best_edge_kind.get(nbr_idx) != "REFERENCE" and edge.kind == "REFERENCE":
                            best_edge_kind[nbr_idx] = "REFERENCE"
            frontier = next_frontier

        # Filter output candidates by allowed_types / exclude_types while always keeping admissible seeds.
        def _admissible(idx: int) -> bool:
            rt = self.nodes[idx].resource_type
            if excluded_set and rt in excluded_set and idx not in seeds:
                return False
            if allowed_set is not None:
                return rt in allowed_set
            if self.nodes[idx].is_super_hub:
                return idx in seeds
            return True

        ordered_entries: list[int] = []
        for idx in seeds:
            if _admissible(idx) and idx not in ordered_entries:
                ordered_entries.append(idx)

        discovered = [idx for idx, h in visited_hop.items() if h >= 1 and _admissible(idx)]

        seed_timestamps = [self.nodes[s].timestamp for s in seeds if self.nodes[s].timestamp is not None]

        def _seed_proximity_key(idx: int):
            node = self.nodes[idx]
            if seed_timestamps and node.timestamp is not None:
                min_dt = min(abs(node.timestamp - st) for st in seed_timestamps)
            else:
                min_dt = float("inf")
            min_idx_dist = min((abs(idx - s) for s in seeds), default=0)
            if min_dt < float("inf"):
                return (0, min_dt, min_idx_dist, *self._node_recent_sort_key(idx))
            return (1, float(min_idx_dist), 0.0, *self._node_recent_sort_key(idx))

        # Prioritize Encounter anchors (Hop 1 first, then up to 2 linked Hop-2 Encounters) so episode context is anchored.
        hop_encounters = sorted(
            [idx for idx in discovered if self.nodes[idx].resource_type == "Encounter"],
            key=lambda i: (visited_hop[i], 0 if best_edge_kind[i] == "REFERENCE" else 1, *_seed_proximity_key(i)),
        )[:3]
        for idx in hop_encounters:
            if len(ordered_entries) >= cap:
                break
            ordered_entries.append(idx)

        chosen_set = set(ordered_entries)

        # Partition remaining discovered nodes into quota-stratified structural tiers:
        #   Stage 0: Primary compact explicit REFERENCE neighbors (< 2,400 chars, up to 4 per resourceType)
        #   Stage 1: Primary narrative explicit REFERENCE neighbors (>= 2,400 chars, up to 2 per resourceType)
        #   Stage 2: Overflow explicit REFERENCE neighbors (> 4 compact or > 2 narrative per resourceType)
        #   Stage 3: Inferred DURING_ENCOUNTER / NEXT_READING neighbors
        raw_ref_compact: dict[str, list[int]] = defaultdict(list)
        raw_ref_narrative: dict[str, list[int]] = defaultdict(list)
        tier_inferred: dict[str, list[int]] = defaultdict(list)

        for idx in discovered:
            if idx in chosen_set:
                continue
            node = self.nodes[idx]
            ek = best_edge_kind.get(idx, "REFERENCE")
            if ek == "REFERENCE":
                if node.approx_chars < 2400:
                    raw_ref_compact[node.resource_type].append(idx)
                else:
                    raw_ref_narrative[node.resource_type].append(idx)
            else:
                tier_inferred[node.resource_type].append(idx)

        def _episode_chrono_key(i: int):
            n = self.nodes[i]
            non_seed_cond = 1 if (n.resource_type == "Condition" and i not in seeds) else 0
            ts_asc = n.timestamp if n.timestamp is not None else float("inf")
            return (visited_hop[i], non_seed_cond, ts_asc, i)

        stage_compact_primary: dict[str, list[int]] = {}
        stage_narrative_primary: dict[str, list[int]] = {}
        stage_overflow: dict[str, list[int]] = defaultdict(list)

        for rt, bucket in raw_ref_compact.items():
            bucket.sort(key=_episode_chrono_key)
            if rt == "Condition" or (preferred_set is not None and rt not in preferred_set):
                stage_overflow[rt].extend(bucket)
            else:
                stage_compact_primary[rt] = bucket[:4]
                if len(bucket) > 4:
                    stage_overflow[rt].extend(bucket[4:])

        for rt, bucket in raw_ref_narrative.items():
            bucket.sort(key=_episode_chrono_key)
            if preferred_set is not None and rt not in preferred_set:
                stage_overflow[rt].extend(bucket)
            else:
                stage_narrative_primary[rt] = bucket[:2]
                if len(bucket) > 2:
                    stage_overflow[rt].extend(bucket[2:])

        for rt, bucket in tier_inferred.items():
            bucket.sort(key=lambda i: (visited_hop[i], *_seed_proximity_key(i)))

        tier_buckets = [stage_compact_primary, stage_narrative_primary, stage_overflow, tier_inferred]

        truncated = False
        for by_type_buckets in tier_buckets:
            if not by_type_buckets:
                continue

            sorted_types = sorted(
                by_type_buckets.keys(),
                key=lambda rt: (
                    min(visited_hop[i] for i in by_type_buckets[rt]),
                    1 if rt == "Condition" else 0,
                    int(sum(self.nodes[i].approx_chars for i in by_type_buckets[rt]) / max(len(by_type_buckets[rt]), 1) // 500),
                    len(by_type_buckets[rt]),
                    rt,
                ),
            )
            max_bucket_len = max((len(b) for b in by_type_buckets.values()), default=0)
            for pos in range(max_bucket_len):
                for rt in sorted_types:
                    bucket = by_type_buckets[rt]
                    if pos < len(bucket):
                        if len(ordered_entries) >= cap:
                            truncated = True
                            break
                        cand_idx = bucket[pos]
                        ordered_entries.append(cand_idx)
                        chosen_set.add(cand_idx)
                if truncated:
                    break
            if truncated:
                break

        total_admissible = len([idx for idx in visited_hop if _admissible(idx)])
        if total_admissible > len(ordered_entries):
            truncated = True

        by_hop_out: dict[int, list[int]] = defaultdict(list)
        counts_by_type = Counter()
        for idx in ordered_entries:
            by_hop_out[visited_hop[idx]].append(idx)
            counts_by_type[self.nodes[idx].resource_type] += 1

        return {
            "seed_entries": seeds,
            "entries": ordered_entries,
            "pointers": [self.nodes[i].pointer for i in ordered_entries],
            "by_hop": {str(h): idxs for h, idxs in sorted(by_hop_out.items())},
            "counts_by_type": dict(sorted(counts_by_type.items())),
            "total_discovered": total_admissible,
            "truncated_by_max_nodes": truncated,
            "edges_traversed": edges_traversed,
        }

    def active_clinical_snapshot(
        self,
        max_per_category: int = 6,
        recent_encounters: int = 3,
        max_latest_observations: int = 8,
        include_resolved_history: bool = False,
    ) -> dict:
        """Generic active/ongoing clinical state projection across common and unseen FHIR R4 resource types."""
        cap = max(1, int(max_per_category))
        enc_cap = max(0, int(recent_encounters))
        obs_cap = max(0, int(max_latest_observations))

        patient_entries = list(self._patient_indices)

        allergies = sorted(
            [i for i, n in self.nodes.items() if n.resource_type == "AllergyIntolerance"],
            key=lambda i: (
                0 if self.nodes[i].fields.get("criticality") == "high" else 1,
                *self._node_recent_sort_key(i),
            ),
        )

        def _is_primary_clinical_condition(idx: int) -> bool:
            f = self.nodes[idx].fields
            lbl = _extract_concept_label(f.get("code")).lower()
            # Deprioritize administrative reminders / non-disorder survey findings when clinical diagnoses exist.
            if lbl.endswith("(situation)") or lbl.endswith("(finding)"):
                return False
            for cat in f.get("category") or []:
                cat_lbl = _extract_concept_label(cat).lower()
                if "social-history" in cat_lbl or "sdoh" in cat_lbl:
                    return False
            return True

        cond_indices = [i for i, n in self.nodes.items() if n.resource_type == "Condition"]
        # Sort clinical disorders/diagnoses ahead of administrative/social situations; within medical diagnoses,
        # prioritize active first, then most recent onset so both active chronic and recent acute diagnoses appear.
        cond_clinical_active = sorted(
            [i for i in cond_indices if _is_primary_clinical_condition(i) and self.nodes[i].is_active],
            key=lambda i: (-self.nodes[i].timestamp if self.nodes[i].timestamp is not None else 0.0, -i),
        )
        cond_clinical_recent = sorted(
            [i for i in cond_indices if _is_primary_clinical_condition(i) and not self.nodes[i].is_active],
            key=lambda i: (-self.nodes[i].timestamp if self.nodes[i].timestamp is not None else 0.0, -i),
        )
        cond_other_active = sorted(
            [i for i in cond_indices if not _is_primary_clinical_condition(i) and self.nodes[i].is_active],
            key=self._node_recent_sort_key,
        )
        cond_other_inactive = sorted(
            [i for i in cond_indices if not _is_primary_clinical_condition(i) and not self.nodes[i].is_active],
            key=self._node_recent_sort_key,
        )
        if include_resolved_history:
            cond_clinical_all_chrono = sorted(
                [i for i in cond_indices if _is_primary_clinical_condition(i)],
                key=lambda i: (-self.nodes[i].timestamp if self.nodes[i].timestamp is not None else 0.0, i),
            )
            merged_conds = list(
                dict.fromkeys(cond_clinical_all_chrono + cond_other_active + cond_other_inactive)
            )
            active_conditions = merged_conds[:cap]
        else:
            only_active = list(dict.fromkeys(cond_clinical_active + cond_other_active))
            fallback_all = list(dict.fromkeys(cond_clinical_recent + cond_other_inactive))
            active_conditions = (only_active or fallback_all)[:cap]

        med_order_types = {"MedicationRequest", "MedicationStatement", "MedicationDispense"}
        med_primary = sorted(
            [i for i, n in self.nodes.items() if n.resource_type in med_order_types],
            key=self._node_recent_sort_key,
        )
        med_admin_fallback = sorted(
            [i for i, n in self.nodes.items() if n.resource_type == "MedicationAdministration"],
            key=self._node_recent_sort_key,
        )
        chosen_meds = (med_primary or med_admin_fallback)[:cap]
        # Attach 1-hop referenced Medication definition resources if present.
        med_with_defs = list(chosen_meds)
        for m_idx in chosen_meds:
            for edge in self.outgoing.get(m_idx, ()):
                if edge.kind == "REFERENCE" and self.nodes[edge.target].resource_type == "Medication":
                    if edge.target not in med_with_defs:
                        med_with_defs.append(edge.target)

        # Generic active clinical bucket for all other non-billing, non-Observation, non-Encounter FHIR R4 types
        # (automatically covers CarePlan, Device, Goal, ServiceRequest, NutritionOrder, Procedure, etc.).
        excluded_core = {
            "Patient",
            "Encounter",
            "Observation",
            "AllergyIntolerance",
            "Condition",
            "Medication",
            "MedicationAdministration",
            "DocumentReference",
        } | med_order_types
        other_active = sorted(
            [
                i
                for i, n in self.nodes.items()
                if not n.is_billing_admin and n.resource_type not in excluded_core and n.is_active
            ],
            key=self._node_recent_sort_key,
        )[:cap]

        # Latest reading per distinct Observation series (sorted newest first).
        latest_obs_candidates = []
        for s in self.series_list:
            latest_idx = s["latest"]["entry_index"]
            if latest_idx not in latest_obs_candidates:
                latest_obs_candidates.append(latest_idx)
        latest_obs_candidates.sort(key=self._node_recent_sort_key)
        latest_observations = latest_obs_candidates[:obs_cap]

        enc_sorted = sorted(self._encounter_indices, key=self._node_recent_sort_key)[:enc_cap]
        recent_notes = []
        for e_idx in enc_sorted:
            for edge in self.incoming.get(e_idx, ()):
                if self.nodes[edge.source].resource_type == "DocumentReference" and edge.source not in recent_notes:
                    recent_notes.append(edge.source)
        if not recent_notes:
            recent_notes = sorted(
                [i for i, n in self.nodes.items() if n.resource_type == "DocumentReference"],
                key=self._node_recent_sort_key,
            )[:2]
        else:
            recent_notes = recent_notes[:2]

        # Interleave categories cleanly so tight budgets receive balanced clinical state coverage.
        ordered = []

        def _append_unique(items):
            for x in items:
                if x not in ordered:
                    ordered.append(x)

        _append_unique(patient_entries)
        _append_unique(allergies[:cap])
        buckets = [active_conditions, med_with_defs, enc_sorted, latest_observations, other_active, recent_notes]
        max_len = max((len(b) for b in buckets), default=0)
        for pos in range(max_len):
            for b in buckets:
                if pos < len(b) and b[pos] not in ordered:
                    ordered.append(b[pos])

        return {
            "patient_entries": patient_entries,
            "allergies": allergies,
            "active_conditions": active_conditions,
            "active_medications": med_with_defs,
            "active_other_clinical": other_active,
            "latest_observations": latest_observations,
            "recent_encounters": enc_sorted,
            "recent_notes": recent_notes,
            "entries": ordered,
            "pointers": [self.nodes[i].pointer for i in ordered],
        }

    def verbalize_node(self, pointer_or_id) -> str:
        """Render any common or unseen FHIR R4 resource node as a clean, deterministic 1-sentence English summary."""
        idx = self.resolve_index(pointer_or_id)
        node = self.nodes[idx]
        f = node.fields
        rt = node.resource_type

        if rt == "Patient":
            name = _format_human_name(f.get("name")) or node.resource_id or "Unknown"
            gender = f.get("gender") or "unknown gender"
            dob = f.get("birthDate")
            dob_part = f", born {dob}" if isinstance(dob, str) and dob else ""
            return f"Patient [{node.id}]: {name} ({gender}{dob_part})."

        # 1) Primary clinical concept / label (generic across all FHIR R4 resources, including 1-hop medication/item references)
        label = ""
        for key in _GENERIC_CONCEPT_KEYS[:-1]:  # Check specific concept keys before broad 'category'
            if key in f:
                label = _extract_concept_label(f[key])
                if label:
                    break
        if not label:
            for edge in self.outgoing.get(idx, ()):
                if edge.kind == "REFERENCE" and any(
                    tok in edge.path for tok in ("medicationReference", "itemReference", "additiveReference")
                ):
                    tgt_f = self.nodes[edge.target].fields
                    label = _extract_concept_label(tgt_f.get("code")) or _extract_concept_label(tgt_f)
                    if label:
                        break
        if not label and "category" in f:
            label = _extract_concept_label(f["category"])
        if not label and rt == "Encounter":
            cls_obj = f.get("class")
            if isinstance(cls_obj, dict):
                label = cls_obj.get("display") or cls_obj.get("code") or ""
        if not label:
            label = node.resource_id or rt

        # 2) Status / criticality qualifier
        qualifiers = []
        if node.status:
            qualifiers.append(node.status)
        crit = f.get("criticality")
        if isinstance(crit, str) and crit.strip():
            qualifiers.append(f"{crit.strip()} criticality")
        intent = f.get("intent")
        if isinstance(intent, str) and intent.strip() and rt not in {"Observation", "Condition"}:
            qualifiers.append(intent.strip())
        qual_str = f" ({', '.join(qualifiers)})" if qualifiers else ""

        # 3) Value / measurement / dosage / note / outcome detail
        details = []
        vq_str = _format_quantity(f.get("valueQuantity"))
        if vq_str:
            details.append(f"value {vq_str}")
        elif "valueCodeableConcept" in f:
            vc = _extract_concept_label(f["valueCodeableConcept"])
            if vc:
                details.append(f"value {vc}")
        elif isinstance(f.get("valueString"), str) and f["valueString"].strip():
            details.append(f"value {_WHITESPACE_RE.sub(' ', f['valueString']).strip()[:120]}")
        elif not isinstance(f.get("valueBoolean"), bool) and f.get("valueInteger") is not None:
            details.append(f"value {f['valueInteger']}")
        elif isinstance(f.get("valueBoolean"), bool):
            details.append(f"value {str(f['valueBoolean']).lower()}")

        components = f.get("component")
        if isinstance(components, list) and components:
            comp_parts = []
            for comp in components[:4]:
                if isinstance(comp, dict):
                    c_lbl = _extract_concept_label(comp.get("code"))
                    c_val = _format_quantity(comp.get("valueQuantity")) or _extract_concept_label(
                        comp.get("valueCodeableConcept")
                    )
                    if c_lbl and c_val:
                        comp_parts.append(f"{c_lbl}: {c_val}")
            if comp_parts:
                details.append("; ".join(comp_parts))

        dosage = f.get("dosageInstruction")
        if isinstance(dosage, list) and dosage and isinstance(dosage[0], dict):
            d_txt = dosage[0].get("text")
            if isinstance(d_txt, str) and d_txt.strip():
                details.append(_WHITESPACE_RE.sub(" ", d_txt).strip()[:100])

        total_obj = f.get("total")
        if isinstance(total_obj, dict) and total_obj.get("value") is not None:
            curr = total_obj.get("currency", "")
            details.append(f"total {total_obj['value']} {curr}".strip())
        elif isinstance(total_obj, list) and total_obj and isinstance(total_obj[0], dict):
            amt = total_obj[0].get("amount") or {}
            if isinstance(amt, dict) and amt.get("value") is not None:
                details.append(f"total {amt['value']} {amt.get('currency', '')}".strip())

        if node.decoded_attachments:
            snippet = _WHITESPACE_RE.sub(" ", node.decoded_attachments[0].get("text", "")).strip()
            if snippet:
                details.append(f"note: \"{snippet[:140]}{'...' if len(snippet) > 140 else ''}\"")
        elif isinstance(f.get("conclusion"), str) and f["conclusion"].strip():
            details.append(f"conclusion: {_WHITESPACE_RE.sub(' ', f['conclusion']).strip()[:120]}")
        elif isinstance(f.get("note"), list) and f["note"] and isinstance(f["note"][0], dict):
            nt = f["note"][0].get("text")
            if isinstance(nt, str) and nt.strip():
                details.append(f"note: {_WHITESPACE_RE.sub(' ', nt).strip()[:120]}")

        # 4) Timing phrase
        time_part = f" on {node.date_str}" if node.date_str else ""

        # 5) Linked Encounter / reason context
        ctx_parts = []
        for edge in self.outgoing.get(idx, ()):
            tgt = self.nodes[edge.target]
            if edge.kind == "REFERENCE" and tgt.resource_type == "Encounter" and len(ctx_parts) < 1:
                ctx_parts.append(f"linked to Encounter {tgt.id}")
            elif edge.kind == "DURING_ENCOUNTER" and tgt.resource_type == "Encounter" and len(ctx_parts) < 1:
                ctx_parts.append(f"during Encounter {tgt.id}")
            elif edge.kind == "REFERENCE" and "reason" in edge.path.lower() and not tgt.is_super_hub:
                r_lbl = _extract_concept_label(tgt.fields.get("code")) or tgt.resource_type
                ctx_parts.append(f"for {r_lbl} [{tgt.id}]")

        detail_str = f" — {', '.join(details)}" if details else ""
        ctx_str = f" ({'; '.join(ctx_parts)})" if ctx_parts else ""
        sentence = f"{rt} [{node.id}]{qual_str}: {label}{detail_str}{time_part}{ctx_str}."
        return _WHITESPACE_RE.sub(" ", sentence).strip()

    def verify_pointers(self) -> dict:
        """Verify 100% RFC 6901 pointer resolution for every node and decoded attachment in the graph."""
        doc = self.snapshot.document
        verified_nodes = 0
        verified_attachments = 0
        for idx, node in self.nodes.items():
            resolved = pointer_get(doc, node.pointer)
            if resolved != self.snapshot.entries[idx]["resource"]:
                raise ValueError(f"RFC 6901 pointer mismatch at {node.pointer}")
            verified_nodes += 1
            for att in node.decoded_attachments:
                raw_val = pointer_get(doc, att["pointer"])
                if not isinstance(raw_val, str):
                    raise ValueError(f"Attachment pointer did not resolve to base64 string: {att['pointer']}")
                verified_attachments += 1
        return {
            "verified_nodes": verified_nodes,
            "verified_attachments": verified_attachments,
            "passed": True,
        }

    def summary_stats(self) -> dict:
        edge_counts = Counter()
        for edges in self.outgoing.values():
            for e in edges:
                edge_counts[e.kind] += 1
        type_counts = Counter(n.resource_type for n in self.nodes.values())
        return {
            "node_count": len(self.nodes),
            "edge_counts": dict(sorted(edge_counts.items())),
            "resource_type_counts": dict(sorted(type_counts.items())),
            "series_count": len(self.series_list),
            "unresolved_reference_count": len(self.unresolved_references),
        }
