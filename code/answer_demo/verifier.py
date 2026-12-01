import json
import os
import re
import threading
import time
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

from .generation import check_answer


MAX_REPAIR_ATTEMPTS = 1
DEFAULT_NLI_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
_NLI_CACHE_LOCK = threading.Lock()
_NLI_VERIFIER_CACHE = {}

_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)")
_ISO_DATETIME_OR_CODE_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:T[0-9:.+-Z]+)?\b"
    r"|\b\d{4}/\d{2}/\d{2}\b"
    r"|\b[A-Za-z]+-\d+\b"
    r"|\[(?:c|e)\d+\]"
    r"|\b(?:c|e|entry|loinc|rxnorm|snomed|cvx|icd10|code)\s*#?:?\s*\d[\w-]*\b",
    re.IGNORECASE,
)
_BARE_DASH_CODE_RE = re.compile(r"\b\d{1,8}-\d+\b")
_RATIO_RE = re.compile(r"(?<![A-Za-z0-9./])(\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)(?![A-Za-z0-9/]|(?:\.\d))")
_RANGE_RE = re.compile(r"(?<![A-Za-z0-9.-])(\d+(?:\.\d+)?)\s*[-–—]\s*(\d+(?:\.\d+)?)(?![A-Za-z0-9-]|(?:\.\d))")
_UNIT_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9-])(-?\d+(?:\.\d+)?)\s*(mg/dL|mg|mcg|ug|g/dL|mmol/L|umol/L|%|mm\[Hg\]|mmHg|bpm|kg|cm|mL|L|U/L|mEq/L)\b",
    re.IGNORECASE,
)
_DECIMAL_RE = re.compile(r"(?<![A-Za-z0-9.-])(-?\d+\.\d+)(?![A-Za-z0-9.-])")
_INT_RE = re.compile(r"(?<![A-Za-z0-9./-])(-?\d+)(?![A-Za-z0-9./-])")
_ANY_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9.])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9.])")
_UP_DIRECTION_RE = re.compile(r"\b(increas\w*|ris\w*|rose|higher|up\s+by|went\s+up)\b", re.IGNORECASE)
_DOWN_DIRECTION_RE = re.compile(r"\b(decreas\w*|drop\w*|lower|down\s+by|went\s+down|fell|declin\w*)\b", re.IGNORECASE)
_TOKEN_SPAN_RE = re.compile(r"\S+")


def _collect_strings_and_numbers(value, strings_out, decimals_out):
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        try:
            d = Decimal(str(value))
            if d.is_finite():
                decimals_out.append(d)
            strings_out.append(str(value))
        except InvalidOperation:
            pass
        return
    if isinstance(value, str):
        strings_out.append(value)
        cleaned = _ISO_DATETIME_OR_CODE_RE.sub(" ", value)
        for m in _ANY_NUMBER_RE.finditer(cleaned):
            try:
                d = Decimal(m.group(1))
                if d.is_finite():
                    decimals_out.append(d)
            except InvalidOperation:
                continue
        return
    if isinstance(value, list):
        for item in value:
            _collect_strings_and_numbers(item, strings_out, decimals_out)
    elif isinstance(value, dict):
        for item in value.values():
            _collect_strings_and_numbers(item, strings_out, decimals_out)


def _matches_grounded_decimal(claim_dec, grounded_decimals, claim_raw_str):
    dp = len(claim_raw_str.split(".")[1]) if "." in claim_raw_str else 0
    quant = Decimal("1") if dp == 0 else Decimal("1." + "0" * dp)
    for gd in grounded_decimals:
        if claim_dec == gd:
            return True
        if dp > 0:
            try:
                if gd.quantize(quant, rounding=ROUND_HALF_UP) == claim_dec:
                    return True
            except InvalidOperation:
                continue
    return False


def _series_evidence_ids(series):
    eids = {f"e{idx}" for idx in (series.get("entries") or []) if isinstance(idx, int)}
    for ep_key in ("earliest", "latest"):
        ep = series.get(ep_key) or {}
        if ep.get("id"):
            eids.add(ep["id"])
        if isinstance(ep.get("entry_index"), int):
            eids.add(f"e{ep['entry_index']}")
    for col in series.get("collisions") or []:
        for eid in col.get("evidence_ids") or []:
            eids.add(eid)
        for idx in col.get("entries") or []:
            if isinstance(idx, int):
                eids.add(f"e{idx}")
    return eids


def _matched_temporal_series(claim, claim_strings, tool_trace):
    claim_eids = {c.get("evidence_id") for c in claim.get("citations") or [] if c.get("evidence_id")}
    search_blob = claim.get("text", "") + "\n" + "\n".join(claim_strings)
    matched = []
    for step in tool_trace or []:
        if step.get("tool") != "temporal_extremes":
            continue
        for s in step.get("series") or []:
            series_eids = _series_evidence_ids(s)
            code = str(s.get("code") or "").strip()
            code_hit = bool(code and re.search(rf"(?<!\w){re.escape(code)}(?!\w)", search_blob))
            if (claim_eids & series_eids) or code_hit:
                matched.append(s)
    return matched


def _ground_matched_series(matched_series):
    strings = []
    measurement_decimals = []
    count_decimals = []
    deltas = []
    codes = set()
    for s in matched_series:
        if s.get("code"):
            codes.add(str(s["code"]).strip())
        if s.get("delta") is not None:
            try:
                d = Decimal(str(s["delta"]))
                if d.is_finite():
                    deltas.append(d)
                    measurement_decimals.append(d)
            except InvalidOperation:
                pass
        if isinstance(s.get("count"), int) and not isinstance(s.get("count"), bool):
            count_decimals.append(Decimal(s["count"]))
        _collect_strings_and_numbers(s.get("earliest"), strings, measurement_decimals)
        _collect_strings_and_numbers(s.get("latest"), strings, measurement_decimals)
        _collect_strings_and_numbers(s.get("collisions"), strings, measurement_decimals)
    return strings, measurement_decimals, count_decimals, deltas, codes


def _strip_claim_codes(text, known_codes):
    stripped = _ISO_DATETIME_OR_CODE_RE.sub(" ", text)
    if not known_codes:
        return stripped
    return _BARE_DASH_CODE_RE.sub(lambda m: " " * len(m.group(0)) if m.group(0) in known_codes else m.group(0), stripped)


def _local_polarity(cleaned_text, char_span, window_tokens=6):
    """Determine dominant directional polarity within ±window_tokens around char_span."""
    tokens = [(m.group(0), m.start(), m.end()) for m in _TOKEN_SPAN_RE.finditer(cleaned_text)]
    if not tokens:
        return None
    s_start, s_end = char_span
    center_idx = next((i for i, (_, ts, te) in enumerate(tokens) if not (te <= s_start or ts >= s_end)), None)
    if center_idx is None:
        return None
    lo = max(0, center_idx - window_tokens)
    hi = min(len(tokens), center_idx + window_tokens + 1)
    best = None  # (distance, prefer_after, kind)
    for k in range(lo, hi):
        tok = tokens[k][0]
        kind = None
        if _UP_DIRECTION_RE.search(tok):
            kind = "up"
        elif _DOWN_DIRECTION_RE.search(tok):
            kind = "down"
        elif k + 1 < hi:
            two = tok + " " + tokens[k + 1][0]
            if _UP_DIRECTION_RE.search(two):
                kind = "up"
            elif _DOWN_DIRECTION_RE.search(two):
                kind = "down"
        if kind is not None:
            dist = abs(k - center_idx)
            # Slightly prefer preceding phrasing ("decreased by X") on exact distance ties.
            tie_order = 0 if k <= center_idx else 1
            cand = (dist, tie_order, kind)
            if best is None or cand < best:
                best = cand
    return best[2] if best is not None else None


def _span_overlaps(span, seen_spans):
    start, end = span
    return any(not (end <= s_start or start >= s_end) for s_start, s_end in seen_spans)


def check_tier2_faithfulness(canonical_claims, resolved_citations, certificate=None, tool_trace=None):
    """Deterministic Tier-2 check ensuring claim numbers, ranges, ratios, local polarity, and ISO dates are grounded."""
    # Map each citation pointer strictly to its own grounded strings/decimals.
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

        cleaned = _strip_claim_codes(text, known_codes)
        seen_spans = []
        measurement_candidates = []  # (span, raw_num)
        integer_candidates = []      # (span, raw_num)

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

        # Validate per-number local polarity against deltas and allow abs(d) ONLY when local polarity matches negative d.
        any_delta_num_checked = False
        for span, raw_num in measurement_candidates:
            checked_numbers += 1
            try:
                dec = Decimal(raw_num)
            except InvalidOperation:
                continue

            local_pol = _local_polarity(cleaned, span, window_tokens=6)
            matching_deltas = [
                d for d in deltas
                if _matches_grounded_decimal(dec, [d, abs(d)], raw_num)
            ]
            if deltas and matching_deltas and not _matches_grounded_decimal(dec, raw_measurement_decimals, raw_num):
                # Number matches abs(d) of a negative delta: permit ONLY when local window indicates downward trend.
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


class LocalNLIVerifier:
    """Thread-safe local NLI entailment scorer over verbalized FHIR premises (MPS/CPU, zero API cost)."""

    def __init__(self, model_name=DEFAULT_NLI_MODEL, device=None, max_length=512, local_files_only=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.max_length = int(max_length)
        if device is None:
            self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        else:
            self.device = device
        offline = (os.environ.get("HF_HUB_OFFLINE") == "1") if local_files_only is None else bool(local_files_only)

        self._lock = threading.Lock()
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, local_files_only=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name, use_safetensors=True, local_files_only=True
            )
        except Exception:
            if offline:
                raise
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name, use_safetensors=True)

        self.model = self.model.to(self.device).eval()
        id2label = getattr(self.model.config, "id2label", {}) or {}
        norm_map = {str(v).strip().lower(): int(k) for k, v in id2label.items()}
        self.entail_idx = norm_map.get("entailment", 0)
        self.neutral_idx = norm_map.get("neutral", 1)
        self.contra_idx = norm_map.get("contradiction", 2)

    def score_pairs(self, pairs, batch_size=16):
        """Return list of {entailment, neutral, contradiction, label} dicts for [(premise, hypothesis), ...]."""
        import torch

        if not pairs:
            return []
        results = []
        with self._lock, torch.inference_mode():
            for offset in range(0, len(pairs), batch_size):
                chunk = pairs[offset : offset + batch_size]
                premises = [p for p, _ in chunk]
                hyps = [h for _, h in chunk]
                enc = self.tokenizer(
                    premises,
                    hyps,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**enc).logits
                probs = torch.softmax(logits.float(), dim=-1).cpu().tolist()
                for row in probs:
                    p_e = float(row[self.entail_idx])
                    p_n = float(row[self.neutral_idx])
                    p_c = float(row[self.contra_idx])
                    if p_c >= p_e and p_c >= p_n:
                        lbl = "contradiction"
                    elif p_e >= p_n:
                        lbl = "entailment"
                    else:
                        lbl = "neutral"
                    results.append({
                        "entailment": round(p_e, 4),
                        "neutral": round(p_n, 4),
                        "contradiction": round(p_c, 4),
                        "label": lbl,
                    })
        return results


def get_local_nli_verifier(model_name=DEFAULT_NLI_MODEL, device=None):
    key = (model_name, device)
    with _NLI_CACHE_LOCK:
        inst = _NLI_VERIFIER_CACHE.get(key)
        if inst is None:
            inst = LocalNLIVerifier(model_name=model_name, device=device)
            _NLI_VERIFIER_CACHE[key] = inst
        return inst


def _verbalize_certificate_premise(cert_rec):
    op = cert_rec.get("op", "SCAN")
    params = cert_rec.get("params") or {}
    rtypes = ", ".join(params.get("resource_types") or []) or "clinical records"
    terms = ", ".join(str(t) for t in (params.get("terms") or params.get("query_terms") or []))
    codes = ", ".join(str(c) for c in (params.get("codes") or []))
    target_desc = rtypes
    if terms:
        target_desc += f" matching {terms}"
    if codes:
        target_desc += f" with code {codes}"
    status = cert_rec.get("status")
    scanned = cert_rec.get("scanned_count")
    matched = cert_rec.get("matched_count", 0)
    packed = cert_rec.get("packed_count", 0)
    omitted = cert_rec.get("omitted_count", 0)
    raw_counts = cert_rec.get("raw_counts_by_type")

    if status == "VERIFIED_ABSENCE":
        return (
            f"Complete deterministic scan of {target_desc} checked {scanned} records and confirmed "
            f"zero (0) matching records exist in this patient's chart."
        )
    parts = [f"Deterministic {op} over {target_desc} found {matched} matching records ({packed} packed, {omitted} omitted)."]
    if raw_counts:
        rc_txt = ", ".join(f"{v} {k} records" for k, v in sorted(raw_counts.items()))
        parts.append(f"The raw FHIR bundle contains exactly {rc_txt}.")
    return " ".join(parts)


def build_claim_verbalized_premise(claim, resolved_citations, graph, tool_trace=None):
    """Build a clean English premise strictly from graph.verbalize_node(ptr) and cited #cert_N proofs."""
    by_eid_ptr = {(rc["evidence_id"], rc["pointer"]): rc for rc in resolved_citations}
    seen_eids = []
    decoded_extras = []
    cert_sentences = []
    claim_strings = []

    for cite in claim.get("citations") or []:
        eid = cite.get("evidence_id")
        ptr = cite.get("pointer")
        rc = by_eid_ptr.get((eid, ptr))
        if rc is not None:
            if isinstance(rc.get("value"), str):
                claim_strings.append(rc["value"])
            if rc.get("kind") == "certificate":
                if eid not in seen_eids:
                    seen_eids.append(eid)
                    cert_sentences.append(_verbalize_certificate_premise(rc.get("certificate_record") or {}))
                continue
            if "decoded_value" in rc and isinstance(rc["decoded_value"], str):
                snippet = " ".join(rc["decoded_value"].split())[:600]
                if snippet and snippet not in decoded_extras:
                    decoded_extras.append(f"Full decoded note from {eid}: {snippet}")
        if eid and eid not in seen_eids and not str(eid).startswith("#cert_"):
            seen_eids.append(eid)

    sentences = []
    for eid in seen_eids:
        if str(eid).startswith("#cert_"):
            continue
        if graph is not None:
            try:
                sentences.append(graph.verbalize_node(eid))
            except KeyError:
                pass
    sentences.extend(decoded_extras)
    sentences.extend(cert_sentences)

    # Attach exact computed series summary sentences when the claim cites a TEMPORAL_SERIES observation
    matched_series = _matched_temporal_series(claim, claim_strings, tool_trace)
    for s in matched_series:
        ep_e = s.get("earliest") or {}
        ep_l = s.get("latest") or {}
        unit = s.get("unit_code") or ""
        delta = s.get("delta")
        d_clause = f" with net change {delta} {unit}".strip() if delta is not None else ""
        sentences.append(
            f"Series {s.get('display')} ({s.get('code')}): {s.get('count')} readings from earliest "
            f"{ep_e.get('value')} {unit} on {ep_e.get('time')} to latest {ep_l.get('value')} {unit} on {ep_l.get('time')}{d_clause}."
        )
        for col in s.get("collisions") or []:
            sentences.append(
                f"Conflicting readings at identical timestamp {col.get('time')}: values {col.get('values')}."
            )

    return " ".join(s.strip() for s in sentences if s and s.strip())


def check_tier3_entailment(
    canonical_claims,
    resolved_citations,
    graph,
    certificate=None,
    tool_trace=None,
    nli_verifier=None,
    contradiction_threshold=0.50,
    entailment_threshold=0.45,
):
    """Tier-3 semantic entailment check scoring (verbalized_premise, claim_sentence) via local NLI."""
    if not canonical_claims:
        return {
            "tier3_passed": True,
            "tier3_errors": [],
            "tier3_scores": [],
            "tier3_latency_ms": 0.0,
            "tier3_model": getattr(nli_verifier, "model_name", DEFAULT_NLI_MODEL),
        }

    verifier = nli_verifier if nli_verifier is not None else get_local_nli_verifier()
    pairs = []
    for claim in canonical_claims:
        premise = build_claim_verbalized_premise(claim, resolved_citations, graph, tool_trace=tool_trace)
        pairs.append((premise or "No clinical evidence provided.", claim["text"]))

    t0 = time.perf_counter()
    scores = verifier.score_pairs(pairs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    errors = []
    scored_claims = []
    for idx, (claim, (premise, _), sc) in enumerate(zip(canonical_claims, pairs, scores)):
        p_e = sc["entailment"]
        p_n = sc["neutral"]
        p_c = sc["contradiction"]
        flagged = False
        reason = None
        if p_c >= contradiction_threshold:
            flagged = True
            reason = "contradiction"
            errors.append(
                f"Claim {idx}: Tier-3 NLI contradiction detected (p_contradiction={p_c:.3f}, p_entailment={p_e:.3f}) "
                f"against verbalized cited evidence."
            )
        elif p_e < entailment_threshold and p_n >= 0.50:
            flagged = True
            reason = "low_entailment"
            errors.append(
                f"Claim {idx}: Tier-3 NLI unsupported inference / low entailment (p_entailment={p_e:.3f}, p_neutral={p_n:.3f}) "
                f"against verbalized cited evidence."
            )
        scored_claims.append({
            "claim_index": idx,
            "claim_text": claim["text"],
            "premise": premise,
            **sc,
            "flagged": flagged,
            "flag_reason": reason,
        })

    return {
        "tier3_passed": len(errors) == 0,
        "tier3_errors": errors,
        "tier3_scores": scored_claims,
        "tier3_latency_ms": round(elapsed_ms, 3),
        "tier3_model": getattr(verifier, "model_name", DEFAULT_NLI_MODEL),
    }


def verify_answer(
    content,
    snapshot,
    selected,
    certificate=None,
    tool_trace=None,
    graph=None,
    enable_tier3_nli=False,
    nli_verifier=None,
    tier3_contradiction_threshold=0.50,
    tier3_entailment_threshold=0.45,
):
    """Run Tier-1 RFC 6901/#cert_N check, Tier-2 deterministic numeric/date check, and optional Tier-3 NLI entailment."""
    tier1_errors = []
    tier1_result = None
    try:
        tier1_result = check_answer(content, snapshot, selected, certificate=certificate)
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as err:
        tier1_errors.append(f"{type(err).__name__}: {err}")

    if tier1_errors:
        out = {
            "tier1_passed": False,
            "tier1_errors": tier1_errors,
            "tier2_passed": False,
            "tier2_errors": ["Skipped Tier-2 because Tier-1 pointer verification failed"],
            "checked_dates": 0,
            "checked_numbers": 0,
            "all_passed": False,
            "tier1_result": None,
        }
        if enable_tier3_nli or nli_verifier is not None:
            out.update({
                "tier3_passed": False,
                "tier3_errors": ["Skipped Tier-3 because Tier-1 pointer verification failed"],
                "tier3_scores": [],
                "tier3_latency_ms": 0.0,
            })
        return out

    t2 = check_tier2_faithfulness(
        tier1_result["canonical_claims"],
        tier1_result["resolved_citations"],
        certificate=certificate,
        tool_trace=tool_trace,
    )

    out = {
        "tier1_passed": True,
        "tier1_errors": [],
        "tier2_passed": t2["tier2_passed"],
        "tier2_errors": t2["tier2_errors"],
        "checked_dates": t2["checked_dates"],
        "checked_numbers": t2["checked_numbers"],
        "all_passed": t2["tier2_passed"],
        "tier1_result": tier1_result,
    }

    if enable_tier3_nli or nli_verifier is not None:
        if graph is None:
            from retrieval.fhir_graph import PatientTemporalGraph
            graph = PatientTemporalGraph(snapshot)
        t3 = check_tier3_entailment(
            tier1_result["canonical_claims"],
            tier1_result["resolved_citations"],
            graph,
            certificate=certificate,
            tool_trace=tool_trace,
            nli_verifier=nli_verifier,
            contradiction_threshold=tier3_contradiction_threshold,
            entailment_threshold=tier3_entailment_threshold,
        )
        out.update(t3)
        out["all_passed"] = bool(t2["tier2_passed"] and t3["tier3_passed"])
        if t3["tier3_passed"]:
            tier1_result["semantic_support"] = f"verified_by_tier3_nli ({t3['tier3_model']})"
        else:
            tier1_result["semantic_support"] = "flagged_by_tier3_nli"

    return out


def build_repair_request(original_request, draft_content, verification_result, config):
    """Construct at most one targeted self-repair completion request from Tier-1/2/3 verification errors."""
    issues = (
        list(verification_result.get("tier1_errors") or [])
        + list(verification_result.get("tier2_errors") or [])
        + list(verification_result.get("tier3_errors") or [])
    )
    repair_note = (
        "Your previous JSON draft failed automated verification:\n"
        + "\n".join(f"- {issue}" for issue in issues)
        + "\nReturn ONLY a corrected JSON object with keys \"claims\" and \"gaps\". "
        "Every claim must use compact citations {\"id\": \"e...\", \"fields\": [\"relative/path\"]} "
        "(or {\"id\": \"#cert_N\", \"fields\": [\"VERIFIED_ABSENCE\" | \"status\" | \"matched_count\"]} for certificate proofs), "
        "every number and ISO date must match the cited fields or Completeness Certificate exactly, "
        "and every statement must be directly entailed by the cited records without unsupported causality or negation flips."
    )
    repair_req = {
        "model": original_request["model"],
        "max_tokens": original_request["max_tokens"],
        "messages": [
            *original_request["messages"],
            {"role": "assistant", "content": draft_content},
            {"role": "user", "content": repair_note},
        ],
    }
    if "reasoning_effort" in original_request:
        repair_req["reasoning_effort"] = original_request["reasoning_effort"]
    max_bytes = config.get("max_request_bytes", 65536)
    if len(json.dumps(repair_req, ensure_ascii=False).encode()) > max_bytes:
        raise ValueError("Repair request exceeds byte cap")
    return repair_req
