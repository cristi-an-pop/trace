import json
import math
import re
from collections import Counter
from datetime import datetime

from data_eda.evidence import pointer_get
from data_eda.normalize import (
    URI_PREFIXES,
    compact,
    infer_patient_ref,
    render_compressed,
    render_compressed_unit,
    render_units,
)


def token_count(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=True, truncation=False, verbose=False))


def atoms(value, pointer):
    """Use scalar/empty-container boundaries; never cut a number or string."""
    if isinstance(value, dict) and value:
        for key, item in value.items():
            yield from atoms(item, pointer + "/" + key.replace("~", "~0").replace("/", "~1"))
    elif isinstance(value, list) and value:
        for i, item in enumerate(value):
            yield from atoms(item, pointer + f"/{i}")
    else:
        yield {"pointer": pointer, "value": value}


def build_encoder_units(projection, tokenizers, limits):
    fragments, oversized = [], []
    for resource in projection["units"]:
        fields = resource["fields"]
        base = f"/entry/{resource['entry_index']}/resource"
        header = f"Evidence {resource['id']} | {fields['resourceType']}"
        # Context repeats on every fragment, sourced directly from the resource.
        context = {key: fields[key] for key in ("code", "effectiveDateTime", "authoredOn", "status") if key in fields}
        prefix = header + "\n" + compact(context) + "\n"
        full = header + "\n" + compact(fields)

        def counts(text):
            return {key: token_count(tokenizer, text) for key, tokenizer in tokenizers.items()}

        def fits(text):
            return all(size <= limits[key] for key, size in counts(text).items())

        def emit(text, locators):
            fragments.append({"id": f"{resource['id']}:f{len([f for f in fragments if f['entry_index'] == resource['entry_index']])}",
                              "entry_index": resource["entry_index"], "text": text,
                              "locators": locators, "encoder_tokens": counts(text)})

        if fits(full):
            emit(full, list(resource["locators"].values()))
            continue
        pending = []
        for atom in atoms(fields, base):
            def render(items):
                # Relative field paths keep the encoded text short; absolute pointers live in sidecars.
                return prefix + "\n".join(a["pointer"][len(base) + 1:] + ": " + compact(a["value"]) for a in items)
            if not fits(render([atom])):
                oversized.append({"entry_index": resource["entry_index"], **atom,
                                  "reason": "Atomic source value plus context exceeds encoder cap", "encoder_tokens": counts(render([atom]))})
                continue
            if pending and not fits(render(pending + [atom])):
                emit(render(pending), pending)
                pending = []
            pending.append(atom)
        if pending:
            emit(render(pending), pending)
    return {"schema": "encoder-units-v1", "source": projection["source"],
            "limits": limits, "fragments": fragments, "oversized_atoms": oversized}


def verify_encoder_units(snapshot, projection, units, tokenizers):
    for fragment in units["fragments"]:
        for locator in fragment["locators"]:
            if pointer_get(snapshot.document, locator["pointer"]) != locator["value"]:
                raise ValueError("Encoder source locator mismatch")
        for key, tokenizer in tokenizers.items():
            size = token_count(tokenizer, fragment["text"])
            if size != fragment["encoder_tokens"][key] or size > units["limits"][key]:
                raise ValueError("Encoder length mismatch/overflow")
    expected = build_encoder_units(projection, tokenizers, units["limits"])
    if expected != units:
        raise ValueError("Encoder units or oversize ledger does not reproduce")
    return sum(len(fragment["locators"]) for fragment in units["fragments"])


def terms(text):
    return re.findall(r"[a-z]+|\d+(?:[.-]\d+)*", text.lower())


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.documents = [Counter(terms(text)) for text in texts]
        self.lengths = [sum(doc.values()) for doc in self.documents]
        self.average = sum(self.lengths) / max(len(texts), 1)
        self.df = Counter(term for doc in self.documents for term in doc)
        self.k1, self.b = k1, b

    def scores(self, query):
        result = []
        for doc, length in zip(self.documents, self.lengths):
            score = 0.0
            for term in set(terms(query)):
                frequency = doc[term]
                if not frequency:
                    continue
                idf = math.log(1 + (len(self.documents) - self.df[term] + .5) / (self.df[term] + .5))
                normalizer = frequency + self.k1 * (1 - self.b + self.b * length / (self.average or 1))
                score += idf * frequency * (self.k1 + 1) / normalizer
            result.append(score)
        return result


def rank_resources(fragments, scores):
    best = {}
    for fragment, score in zip(fragments, scores):
        index = fragment["entry_index"]
        best[index] = max(best.get(index, -math.inf), float(score))
    return sorted(best, key=lambda i: (-best[i], i))


def recent_order(resources):
    def timestamp(resource):
        fields = resource["fields"]
        date = fields.get("effectiveDateTime") or fields.get("authoredOn") or fields.get("period", {}).get("start") or fields.get("onsetDateTime")
        try:
            value = datetime.fromisoformat(date.replace("Z", "+00:00"))
            return value.timestamp() if value.tzinfo else -math.inf
        except (AttributeError, ValueError):
            return -math.inf
    return [r["entry_index"] for r in sorted(resources, key=lambda r: (-timestamp(r), r["entry_index"]))]


def exact_order(question, resources, snapshot):
    """Transparent query-only control: explicit LOINC code/type/entry reference.

    No candidate answers, evidence labels or endpoint indices enter ranking.
    Code-less free-text clinical interpretation is outside this baseline.
    """
    codes = set(re.findall(r"\b\d{1,8}-\d\b", question))
    entry_match = re.search(r"\bentry\s+(\d+)\b", question, re.I)
    targets = set()
    if entry_match:
        index = int(entry_match.group(1))
        if 0 <= index < len(snapshot.entries):
            targets.add(index)
            reference = snapshot.entries[index]["resource"].get("encounter", {}).get("reference")
            if "encounter" in question.lower() and len(snapshot.by_url.get(reference, [])) == 1:
                targets.add(snapshot.by_url[reference][0])
    def score(resource):
        fields = resource["fields"]
        coding = fields.get("code", {}).get("coding", [])
        code_match = any(c.get("system") == "http://loinc.org" and c.get("code") in codes for c in coding)
        type_match = fields["resourceType"].lower() in question.lower()
        return 3 * (resource["entry_index"] in targets) + 2 * code_match + type_match
    return [r["entry_index"] for r in sorted(resources, key=lambda r: (-score(r), r["entry_index"]))]


def reciprocal_rank_fusion(first, second, k=60):
    scores = Counter()
    for order in (first, second):
        for rank, index in enumerate(order, 1):
            scores[index] += 1 / (k + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))


def typed_dependencies(resources, snapshot):
    """Source-only, one-hop typed links with patient checks; no question or labels."""
    by_index = {r["entry_index"]: r for r in resources}
    dependencies, invalid = {}, {}
    for index, resource in by_index.items():
        fields = resource["fields"]
        kind = fields["resourceType"]
        edges = {"encounter": "Encounter"} if kind in {"Observation", "MedicationRequest"} else {}
        if kind == "MedicationRequest" and "medicationReference" in fields:
            edges["medicationReference"] = "Medication"
        dependencies[index] = []
        for field, target_type in edges.items():
            try:
                target = snapshot.resolve(fields.get(field, {}).get("reference"), target_type)
                if target not in by_index:
                    raise ValueError("Dependency absent from projection")
                patient = snapshot.resolve(fields.get("subject", {}).get("reference"), "Patient")
                if target_type == "Encounter":
                    subject = by_index[target]["fields"].get("subject", {}).get("reference")
                    if snapshot.resolve(subject, "Patient") != patient:
                        raise ValueError("Dependency belongs to different patient")
                dependencies[index].append(target)
            except ValueError as error:
                invalid.setdefault(index, []).append({"field": field, "reason": str(error)})
    return dependencies, invalid


def pack_resources(
    order,
    resources,
    tokenizer,
    budget,
    policy="baseline",
    snapshot=None,
    render_mode="v1",
    patient_ref=None,
    unit_tokens=None,
):
    if policy not in {"baseline", "typed_closure", "rank_prefix"}:
        raise ValueError("Unknown packing policy")
    if render_mode not in {"v1", "compressed"}:
        raise ValueError("Unknown render mode")
    by_index = {r["entry_index"]: r for r in resources}
    order = list(dict.fromkeys(order))
    if set(order) != set(by_index):
        raise ValueError("Ranking must contain every projected resource exactly once")
    dependencies, invalid = typed_dependencies(resources, snapshot) if policy == "typed_closure" else ({}, {})
    token_cache = unit_tokens if unit_tokens is not None else {}

    def count_tok(text):
        return len(tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False))

    sep_tokens = count_tok("\n")
    resolved_patient_ref = None
    if render_mode == "compressed":
        resolved_patient_ref = patient_ref if patient_ref is not None else infer_patient_ref(resources)

    def get_unit_info(idx):
        key = (render_mode, resolved_patient_ref, idx) if render_mode == "compressed" else (render_mode, idx)
        if key not in token_cache:
            unit = by_index[idx]
            if render_mode == "v1":
                token_cache[key] = count_tok(render_units([unit]))
            else:
                rtype, line, used_prefixes, subject_hoisted = render_compressed_unit(unit, resolved_patient_ref)
                token_cache[key] = (rtype, count_tok(line), used_prefixes, subject_hoisted)
        return token_cache[key]

    def render_selected(selected_indices):
        selected_units = [by_index[i] for i in selected_indices]
        if render_mode == "compressed":
            return render_compressed(selected_units, patient_ref=resolved_patient_ref)
        return render_units(selected_units)

    selected = []
    selected_set = set()
    selected_groups = []
    skipped = []
    rejected = []
    est_tokens = 0
    seen_types = set()
    seen_prefixes = set()
    patient_hoisted = False
    prefix_header_tokens = 0

    for position, index in enumerate(order):
        if index in selected_set:
            continue
        if index in invalid:
            rejected.append(index)
            continue
        group = [i for i in dict.fromkeys([index] + dependencies.get(index, [])) if i not in selected_set]
        if render_mode == "v1":
            sep_count = len(group) if selected else max(len(group) - 1, 0)
            delta = sum(get_unit_info(i) for i in group) + sep_tokens * sep_count
            if est_tokens + delta <= budget:
                selected_groups.append((index, group))
                selected.extend(group)
                selected_set.update(group)
                est_tokens += delta
            else:
                skipped.append(index)
                if policy == "rank_prefix":
                    skipped.extend(order[position + 1:])
                    break
        else:
            new_types = set()
            new_prefixes = set()
            new_patient_hoist = False
            lines_delta = 0
            for idx in group:
                rtype, line_tok, unit_prefixes, subject_hoisted = get_unit_info(idx)
                lines_delta += line_tok
                if rtype not in seen_types:
                    new_types.add(rtype)
                new_prefixes.update(unit_prefixes - seen_prefixes)
                if subject_hoisted and not patient_hoisted:
                    new_patient_hoist = True
            header_delta = sum(count_tok(f"## {t}") + sep_tokens for t in new_types)
            new_prefix_header_tokens = prefix_header_tokens
            if new_prefixes:
                merged_prefixes = seen_prefixes | new_prefixes
                prefix_pairs = ";".join(f"{a}={URI_PREFIXES[a]}" for a in sorted(merged_prefixes))
                new_prefix_header_tokens = count_tok(f"@prefixes {prefix_pairs}") + sep_tokens
            prefix_delta = new_prefix_header_tokens - prefix_header_tokens
            patient_delta = (
                count_tok(f"@patient {resolved_patient_ref}") + sep_tokens
                if new_patient_hoist and resolved_patient_ref is not None
                else 0
            )
            sep_count = len(group) if selected else max(len(group) - 1, 0)
            delta = lines_delta + header_delta + prefix_delta + patient_delta + sep_tokens * sep_count
            if est_tokens + delta <= budget:
                selected_groups.append((index, group))
                selected.extend(group)
                selected_set.update(group)
                seen_types.update(new_types)
                seen_prefixes.update(new_prefixes)
                prefix_header_tokens = new_prefix_header_tokens
                if new_patient_hoist:
                    patient_hoisted = True
                est_tokens += delta
            else:
                skipped.append(index)
                if policy == "rank_prefix":
                    skipped.extend(order[position + 1:])
                    break

    # Single final tokenizer check; pop trailing unit(s) only on rare non-additive BPE merges.
    text = render_selected(selected)
    tokens = count_tok(text) if text else 0
    while tokens > budget and selected_groups:
        trigger, group = selected_groups.pop()
        for idx in group:
            selected_set.discard(idx)
        del selected[len(selected) - len(group):]
        skipped.append(trigger)
        text = render_selected(selected)
        tokens = count_tok(text) if text else 0
    assert tokens <= budget
    skipped = [i for i in skipped if i not in selected_set]
    result = {"entries": selected, "skipped_for_budget": skipped, "text": text, "tokens": tokens}
    if policy != "baseline":
        result.update({
            "policy": policy,
            "rejected_invalid_dependencies": rejected,
            "invalid_dependencies": invalid,
        })
    if render_mode != "v1":
        result["render_mode"] = render_mode
        if resolved_patient_ref is not None:
            result["patient_ref"] = resolved_patient_ref
    return result


def evidence_metrics(selected, direct, scope):
    selected, direct, scope = set(selected), set(direct), set(scope)
    if not direct or not scope:
        raise ValueError("Evidence denominators must be nonempty")
    return {"direct_recall": len(selected & direct) / len(direct),
            "scope_recall": len(selected & scope) / len(scope),
            "direct_complete": direct <= selected, "scope_complete": scope <= selected,
            "missing_direct": sorted(direct - selected), "missing_scope": sorted(scope - selected)}
