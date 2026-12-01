from collections import Counter

from data_eda.normalize import URI_PREFIXES, infer_patient_ref, render_compressed, render_compressed_unit
from retrieval.fhir_graph import PatientTemporalGraph
from retrieval.fhir_tools import format_safety_banner, safety_context
from retrieval.graph_dsl import GraphOpResult


_PILLAR_SHARES = (
    ("demographics_allergies", 0.26),
    ("conditions", 0.28),
    ("medications", 0.30),
    ("encounters", 0.12),
    ("notes_and_labs", 0.04),
)


def _summarize_op_params(res: GraphOpResult) -> str:
    p = res.params
    parts = []
    if p.get("resource_types"):
        rts = p["resource_types"]
        parts.append("types=" + ",".join(rts[:4]) + ("..." if len(rts) > 4 else ""))
    if p.get("codes"):
        parts.append("codes=" + ",".join(str(c) for c in p["codes"][:3]))
    if p.get("terms"):
        parts.append("terms=" + ",".join(str(t) for t in p["terms"][:3]))
    if p.get("query_terms"):
        parts.append("terms=" + ",".join(str(t) for t in p["query_terms"][:3]))
    if p.get("resolved_seeds"):
        parts.append("seeds=" + ",".join(p["resolved_seeds"][:3]))
    if "max_hops" in p:
        parts.append(f"hops={p['max_hops']}")
    if p.get("expand_hops"):
        parts.append(f"expand_hops={p['expand_hops']}")
    return ", ".join(parts)


def build_operator_certificates(
    op_results: list[GraphOpResult],
    packed_entries: list[int],
    graph: PatientTemporalGraph,
    safety_info: dict,
) -> dict:
    """Construct formal, machine-verifiable per-operator completeness & truncation certificates."""
    packed_set = set(packed_entries)
    raw_counts = Counter(n.resource_type for n in graph.nodes.values())
    census_str = ", ".join(f"{k}={v}" for k, v in sorted(raw_counts.items()))

    lines = [
        "[COMPLETENESS CERTIFICATE]",
        f"Bundle census: {census_str or 'empty'}",
        (
            f"Allergies verified: {len(safety_info.get('allergy_entries') or [])}/"
            f"{safety_info.get('raw_allergy_count', 0)} AllergyIntolerance resources indexed."
        ),
    ]

    certificates = []
    citable_absence_ids = []
    all_matched_union = set()

    for res in op_results:
        matched_unique = list(dict.fromkeys(res.matched_entries))
        all_matched_union.update(matched_unique)
        matched_n = len(matched_unique)
        admitted = [i for i in matched_unique if i in packed_set]
        omitted = [i for i in matched_unique if i not in packed_set]
        packed_n = len(admitted)
        omitted_n = len(omitted)

        omitted_types = Counter(graph.nodes[i].resource_type for i in omitted if i in graph.nodes)
        verified_absence = (
            matched_n == 0
            and res.scanned_count is not None
            and res.op in {"CONCEPT_FILTER", "UNINDEXED_SCAN", "TEMPORAL_SERIES"}
        )
        complete = omitted_n == 0

        if verified_absence:
            status_tag = "VERIFIED_ABSENCE"
            omission_reason = None
            citable_absence_ids.append(res.cert_id)
        elif complete:
            status_tag = "COMPLETE"
            omission_reason = None
        else:
            status_tag = "TRUNCATED"
            omission_reason = "token_budget_quota"

        param_str = _summarize_op_params(res)
        op_sig = f"{res.op}({param_str})" if param_str else res.op

        if verified_absence:
            raw_extra = ""
            if res.raw_counts_by_type is not None:
                raw_extra = f" | raw_counts={dict(sorted(res.raw_counts_by_type.items()))}"
            line = (
                f"{res.cert_id} {status_tag} {op_sig}: scanned={res.scanned_count}, "
                f"matched=0, packed=0 (100% deterministic scan proved 0 matching records){raw_extra}."
            )
        elif complete:
            raw_extra = ""
            if res.raw_counts_by_type is not None:
                raw_extra = f" | raw_counts={dict(sorted(res.raw_counts_by_type.items()))}"
            line = (
                f"{res.cert_id} {status_tag} {op_sig}: matched={matched_n}, "
                f"packed={packed_n}, omitted=0{raw_extra}."
            )
        else:
            om_str = ",".join(f"{k}:{v}" for k, v in sorted(omitted_types.items()))
            raw_extra = ""
            if res.raw_counts_by_type is not None:
                raw_extra = f"; raw_counts={dict(sorted(res.raw_counts_by_type.items()))}"
            line = (
                f"{res.cert_id} {status_tag} {op_sig}: matched={matched_n}, packed={packed_n}, "
                f"omitted={omitted_n} (reason={omission_reason}; omitted_types={om_str}{raw_extra})."
            )
        lines.append(line)

        # Emit exact Decimal series endpoints & collision warnings for TEMPORAL_SERIES
        for s in res.series_summaries or []:
            ep_e = s["earliest"]
            ep_l = s["latest"]
            d_txt = (
                f"delta={s['delta']} {s['unit_code']}".strip()
                if s["delta_status"] == "computed"
                else f"delta_unavailable({s['delta_status']})"
            )
            lines.append(
                f"  -> series {s['code']} ({s['display']}): count={s['count']}, "
                f"earliest={ep_e['value']} {s['unit_code']}@{ep_e['time']} [{ep_e['id']}], "
                f"latest={ep_l['value']} {s['unit_code']}@{ep_l['time']} [{ep_l['id']}], {d_txt}."
            )
            for col in s.get("collisions") or []:
                lines.append(
                    f"  -> SAME-TIME COLLISION {s['code']} at {col['time']}: "
                    f"values={col['values']} entries={col['evidence_ids']} (preserved without silent overwrite)."
                )

        certificates.append({
            "cert_id": res.cert_id,
            "op": res.op,
            "params": dict(res.params),
            "status": status_tag,
            "scanned_count": res.scanned_count,
            "matched_count": matched_n,
            "packed_count": packed_n,
            "omitted_count": omitted_n,
            "complete": complete,
            "verified_absence": verified_absence,
            "omission_reason": omission_reason,
            "omitted_by_type": dict(sorted(omitted_types.items())),
            "raw_counts_by_type": res.raw_counts_by_type,
            "summary_line": line,
        })

    covered_union = len(all_matched_union & packed_set)
    lines.append(
        f"Pack coverage: {len(packed_entries)} resources packed "
        f"({covered_union}/{len(all_matched_union)} unique operator-matched resources admitted)."
    )

    return {
        "certificate_text": "\n".join(lines),
        "operator_certificates": certificates,
        "citable_absence_ids": citable_absence_ids,
        "citable_certificate_ids": [c["cert_id"] for c in certificates],
        "raw_bundle_counts": dict(sorted(raw_counts.items())),
        "raw_bundle_type_counts": dict(sorted(raw_counts.items())),
        "total_matched_unique": len(all_matched_union),
        "total_matched_count": len(all_matched_union),
        "packed_matched_count": covered_union,
        "total_packed": len(packed_entries),
    }


class _MarginalCompressedPacker:
    """Tracks exact marginal BPE token deltas for render_compressed() with O(1) per-unit caching."""

    def __init__(self, graph: PatientTemporalGraph, budget_tokenizer, patient_ref: str | None, unit_tokens: dict):
        self.graph = graph
        self.tok = budget_tokenizer
        self.patient_ref = patient_ref
        self.unit_tokens = unit_tokens
        self.sep_tokens = self._count_tok("\n")

        self.selected: list[int] = []
        self.selected_set: set[int] = set()
        self.protected_set: set[int] = set()
        self.seen_types: set[str] = set()
        self.seen_prefixes: set[str] = set()
        self.patient_hoisted: bool = False
        self.prefix_header_tokens: int = 0
        self.est_tokens: int = 0

    def _count_tok(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False, truncation=False, verbose=False))

    def unit_info(self, idx: int):
        key = ("compressed", self.patient_ref, idx)
        if key not in self.unit_tokens:
            unit = self.graph.nodes[idx].to_unit()
            rtype, line, used_prefixes, subject_hoisted = render_compressed_unit(unit, self.patient_ref)
            self.unit_tokens[key] = (rtype, self._count_tok(line), used_prefixes, subject_hoisted)
        return self.unit_tokens[key]

    def marginal_delta(self, idx: int) -> int:
        if idx in self.selected_set:
            return 0
        rtype, line_tok, unit_prefixes, subject_hoisted = self.unit_info(idx)
        header_delta = (self._count_tok(f"## {rtype}") + self.sep_tokens) if rtype not in self.seen_types else 0
        new_prefixes = unit_prefixes - self.seen_prefixes
        new_prefix_tok = self.prefix_header_tokens
        if new_prefixes:
            merged = self.seen_prefixes | new_prefixes
            pairs = ";".join(f"{a}={URI_PREFIXES[a]}" for a in sorted(merged))
            new_prefix_tok = self._count_tok(f"@prefixes {pairs}") + self.sep_tokens
        prefix_delta = new_prefix_tok - self.prefix_header_tokens
        patient_delta = (
            (self._count_tok(f"@patient {self.patient_ref}") + self.sep_tokens)
            if (subject_hoisted and not self.patient_hoisted and self.patient_ref is not None)
            else 0
        )
        sep = self.sep_tokens if self.selected else 0
        return line_tok + header_delta + prefix_delta + patient_delta + sep

    def try_admit(self, idx: int, max_total_tokens: int, max_op_spend: int | None = None, op_spent: int = 0, protect: bool = False) -> tuple[bool, int]:
        if idx not in self.graph.nodes:
            return False, 0
        if idx in self.selected_set:
            if protect:
                self.protected_set.add(idx)
            return True, 0
        delta = self.marginal_delta(idx)
        if self.est_tokens + delta > max_total_tokens:
            return False, 0
        if max_op_spend is not None and (op_spent + delta) > max_op_spend:
            return False, 0

        rtype, _, unit_prefixes, subject_hoisted = self.unit_info(idx)
        new_prefixes = unit_prefixes - self.seen_prefixes
        if new_prefixes:
            merged = self.seen_prefixes | new_prefixes
            pairs = ";".join(f"{a}={URI_PREFIXES[a]}" for a in sorted(merged))
            self.prefix_header_tokens = self._count_tok(f"@prefixes {pairs}") + self.sep_tokens
            self.seen_prefixes = merged
        self.seen_types.add(rtype)
        if subject_hoisted and self.patient_ref is not None:
            self.patient_hoisted = True
        self.selected.append(idx)
        self.selected_set.add(idx)
        if protect:
            self.protected_set.add(idx)
        self.est_tokens += delta
        return True, delta


def pack_stratified_subgraph(
    op_results: list[GraphOpResult],
    graph: PatientTemporalGraph,
    budget_tokenizer,
    budget: int,
    safety_info: dict | None = None,
    unit_tokens: dict | None = None,
    anchor_patient: bool = False,
) -> dict:
    """Pack composed GraphOpResults via proportional quota allocation + water-filling rollover + formal #cert_N proofs."""
    if safety_info is None:
        safety_info = safety_context(graph.projection_v2, graph.snapshot)
    token_cache = unit_tokens if unit_tokens is not None else {}

    def _count_tok(text: str) -> int:
        return len(budget_tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False))

    banner_cap = min(384, max(int(budget) // 4, 64))
    safety_banner = format_safety_banner(safety_info, max_tokens=banner_cap, token_counter=_count_tok)

    patient_ref = infer_patient_ref(graph.projection_v2["units"])
    packer = _MarginalCompressedPacker(graph, budget_tokenizer, patient_ref, token_cache)

    # Estimate initial header size so evidence_budget fits cleanly under total budget
    preview_candidates = []
    for r in op_results:
        preview_candidates.extend(r.priority_entries[:5])
    est_cert = build_operator_certificates(op_results, preview_candidates[:15], graph, safety_info)
    est_header_tok = _count_tok(safety_banner + "\n" + est_cert["certificate_text"] + "\n")
    ev_budget = max(int(budget) - est_header_tok - 8, 128)

    # Compute proportional quotas only across operators that actually matched >= 1 candidate node
    nonempty_ops = [r for r in op_results if (r.priority_entries or r.supporting_entries)]
    total_weight = sum(r.weight for r in nonempty_ops) or 1.0

    # Anchor zero-allergy verified-absence proofs (or explicit legacy patient anchor) to the Patient root
    zero_allergy_checked = any(
        r.op == "CONCEPT_FILTER"
        and "AllergyIntolerance" in (r.params.get("resource_types") or [])
        and not r.matched_entries
        for r in op_results
    )
    if zero_allergy_checked or anchor_patient:
        for p_idx in safety_info.get("patient_entries") or []:
            packer.try_admit(p_idx, max_total_tokens=ev_budget, protect=True)

    # Pass 1: Guaranteed proportional per-operator quota allocation (skipping minor <0.20 supplemental backups until Pass 2 rollover)
    primary_ops = [r for r in nonempty_ops if (r.weight / total_weight) >= 0.18 or len(nonempty_ops) == 1]
    primary_weight = sum(r.weight for r in primary_ops) or 1.0
    for r in primary_ops:
        op_quota = max(int(round((r.weight / primary_weight) * ev_budget)), 160)
        op_spent = 0

        if r.op == "ACTIVE_SNAPSHOT" and r.pillars:
            for pillar_name, share in _PILLAR_SHARES:
                pillar_quota = max(int(round(op_quota * share)), 96)
                pillar_spent = 0
                is_prot = pillar_name == "demographics_allergies"
                for idx in r.pillars.get(pillar_name, []):
                    # Deficit sub-quota only on demographics_allergies so singleton Patient root fits without letting 1,200-tok notes preempt core pillars.
                    eff_cap = (
                        max(pillar_quota, op_quota - op_spent)
                        if (is_prot and pillar_spent == 0)
                        else pillar_quota
                    )
                    ok, delta = packer.try_admit(
                        idx,
                        max_total_tokens=ev_budget,
                        max_op_spend=eff_cap,
                        op_spent=pillar_spent if pillar_spent > 0 else 0,
                        protect=is_prot and idx in (safety_info.get("patient_entries") or []),
                    )
                    if ok:
                        pillar_spent += delta
                        op_spent += delta
            # Intra-snapshot rollover: admit remaining structured priority entries first, then notes/supporting
            for idx in r.priority_entries:
                ok, delta = packer.try_admit(
                    idx,
                    max_total_tokens=ev_budget,
                    max_op_spend=op_quota,
                    op_spent=op_spent,
                )
                if ok:
                    op_spent += delta
            for pillar_name, _ in _PILLAR_SHARES:
                for idx in r.pillars.get(pillar_name, []):
                    ok, delta = packer.try_admit(
                        idx,
                        max_total_tokens=ev_budget,
                        max_op_spend=op_quota,
                        op_spent=op_spent,
                    )
                    if ok:
                        op_spent += delta
        else:
            for idx in r.priority_entries:
                ok, delta = packer.try_admit(
                    idx,
                    max_total_tokens=ev_budget,
                    max_op_spend=op_quota,
                    op_spent=op_spent,
                    protect=True,
                )
                if ok:
                    op_spent += delta
            for idx in r.supporting_entries:
                ok, delta = packer.try_admit(
                    idx,
                    max_total_tokens=ev_budget,
                    max_op_spend=op_quota,
                    op_spent=op_spent,
                    protect=False,
                )
                if ok:
                    op_spent += delta

    # Pass 2: Water-filling rollover of unused evidence budget, ordered by operator weight
    ops_by_weight = sorted(nonempty_ops, key=lambda r: (-r.weight, r.op_index))
    for r in ops_by_weight:
        for idx in r.priority_entries:
            packer.try_admit(idx, max_total_tokens=ev_budget, protect=(r.weight / total_weight) >= 0.18)

    # Admit remaining supporting items of dominant (>=0.80 share) structural operators before low-weight backup operators
    dominant_ops = [r for r in ops_by_weight if (r.weight / total_weight) >= 0.80]
    other_ops = [r for r in ops_by_weight if (r.weight / total_weight) < 0.80]
    for group in (dominant_ops, other_ops):
        max_supp = max((len(r.supporting_entries) for r in group), default=0)
        for pos in range(max_supp):
            for r in group:
                if pos < len(r.supporting_entries):
                    packer.try_admit(r.supporting_entries[pos], max_total_tokens=ev_budget, protect=False)

    # Ensure pure verified-absence queries (0 matched clinical/allergy entries) still admit Patient demographics root
    if not packer.selected:
        for p_idx in safety_info.get("patient_entries") or []:
            packer.try_admit(p_idx, max_total_tokens=ev_budget, protect=True)
    if not packer.selected and graph.nodes:
        packer.try_admit(next(iter(graph.nodes)), max_total_tokens=max(ev_budget, int(budget)), protect=True)

    packed_entries = list(packer.selected)

    def _assemble(entries_list: list[int]):
        cert_obj = build_operator_certificates(op_results, entries_list, graph, safety_info)
        hdr = safety_banner + "\n" + cert_obj["certificate_text"]
        sel_units = [graph.nodes[i].to_unit() for i in entries_list]
        ev_text = render_compressed(sel_units, patient_ref=patient_ref) if sel_units else ""
        full = hdr + ("\n" + ev_text if ev_text else "")
        return full, hdr, ev_text, cert_obj

    full_text, header_text, evidence_text, cert_bundle = _assemble(packed_entries)
    total_tokens = _count_tok(full_text)

    # Pass 3: Exact total-budget convergence (synchronously updating #cert_N counts on any eviction)
    while total_tokens > budget and packed_entries:
        drop_pos = next(
            (pos for pos in range(len(packed_entries) - 1, -1, -1) if packed_entries[pos] not in packer.protected_set),
            len(packed_entries) - 1,
        )
        packed_entries.pop(drop_pos)
        full_text, header_text, evidence_text, cert_bundle = _assemble(packed_entries)
        total_tokens = _count_tok(full_text)

    if total_tokens > budget:
        # Graceful header clamp preserving Patient:, Allergies, SAME-TIME COLLISION, and #cert_N VERIFIED_ABSENCE lines
        hdr_lines = header_text.splitlines()
        while total_tokens > budget and len(hdr_lines) > 2:
            drop_i = next(
                (
                    i
                    for i in range(len(hdr_lines) - 1, -1, -1)
                    if not hdr_lines[i].startswith("Patient:")
                    and not hdr_lines[i].startswith("Allergies")
                    and "SAME-TIME COLLISION" not in hdr_lines[i]
                    and "VERIFIED_ABSENCE" not in hdr_lines[i]
                ),
                len(hdr_lines) - 1,
            )
            hdr_lines.pop(drop_i)
            header_text = "\n".join(hdr_lines)
            full_text = header_text + ("\n" + evidence_text if evidence_text else "")
            total_tokens = _count_tok(full_text)

    return {
        "schema": "stratified-graph-pack-v1",
        "budget": int(budget),
        "entries": packed_entries,
        "pointers": [graph.nodes[i].pointer for i in packed_entries],
        "tokens": total_tokens,
        "header_tokens": _count_tok(header_text),
        "evidence_tokens": _count_tok(evidence_text) if evidence_text else 0,
        "text": full_text,
        "safety_banner": safety_banner,
        "certificate": cert_bundle,
    }
