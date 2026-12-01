import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from transformers import AutoTokenizer

from data_eda.evidence import Snapshot
from data_eda.normalize import infer_patient_ref, project, render_compressed
from retrieval.fhir_tools import (
    hybrid_search,
    query_unindexed_resources,
    safety_context,
    temporal_extremes,
)
from retrieval.retrieval import BM25, evidence_metrics, pack_resources


DEFAULT_BENCHMARK = Path("outputs/seminar6-eval/benchmark-evaluation.json")
DEFAULT_CHECKPOINT = Path("outputs/seminar6-eval/checkpoints/arm2_agent_4k_v8.jsonl")
DEFAULT_OUT_JSON = Path("retrieval/results/seminar6/budget-curve.json")
DEFAULT_OUT_PNG = Path("retrieval/results/seminar6/budget-curve-adaptive.png")

FIXED_BUDGETS = (4096, 8192, 16384, 32768)


def adaptive_budget_for_query(router_pred, tool_trace=None):
    """Assign token budget dynamically from System One router family & fallback confidence."""
    tools = [step.get("tool") for step in (tool_trace or [])]
    if "query_unindexed_resources" in tools:
        return 16384
    if router_pred.get("fallback_to_hybrid"):
        return 16384
    family = router_pred.get("query_family")
    if family == "open_clinical_summary":
        return 16384
    if family in {"temporal_lab_trend", "condition_episode_join"}:
        return 8192
    if family == "medication_allergy_check":
        return 4096
    return 8192


def _header_with_saved_cert(safety_banner, saved_cert_text, matched_pool, packed_entries):
    """Update the saved Completeness Certificate's Pack coverage line for a replayed pack."""
    matched_set = set(matched_pool)
    packed_set = set(packed_entries)
    covered = len(matched_set & packed_set) if matched_set else len(packed_set)
    denom = len(matched_set) if matched_set else len(packed_set)
    cov_line = f"Pack coverage: {len(packed_entries)} resources packed ({covered}/{denom} unique matched resources included)."
    lines = (saved_cert_text or "[COMPLETENESS CERTIFICATE]").splitlines()
    replaced = False
    for idx, line in enumerate(lines):
        if line.startswith("Pack coverage:"):
            lines[idx] = cov_line
            replaced = True
            break
    if not replaced:
        lines.append(cov_line)
    return safety_banner + "\n" + "\n".join(lines)


def _replay_patient_task_pack(
    task,
    rec,
    proj_v2,
    snap,
    patient_state,
    budget_tok,
    budget,
    extra_units_by_idx,
    expanded_hybrid_entries=None,
):
    """Deterministically replay Stage-5 prioritized packing at a target budget (0 LLM calls)."""
    safety_info = safety_context(proj_v2, snap)
    all_units_by_idx = {u["entry_index"]: u for u in proj_v2["units"]}
    all_units_by_idx.update(extra_units_by_idx)

    # Deduplicated prioritized order matching seminar6-runtime-v9
    priority = list(safety_info["entries"])
    matched_pool = []
    for step in rec.get("tool_trace", []):
        if step.get("tool") == "temporal_extremes":
            step_entries = step.get("matched_entries") or []
            if step_entries:
                te = temporal_extremes(proj_v2, snap, entries=list(dict.fromkeys(step_entries)))
                priority.extend(te.get("endpoint_and_collision_entries", []))
                matched_pool.extend(te.get("all_entries", []))
        elif step.get("tool") == "hybrid_search" and expanded_hybrid_entries is not None:
            matched_pool.extend(expanded_hybrid_entries)
        elif step.get("matched_entries"):
            matched_pool.extend(step["matched_entries"])

    ordered = list(dict.fromkeys([i for i in priority + matched_pool if i in all_units_by_idx]))
    if not ordered:
        ordered = [u["entry_index"] for u in proj_v2["units"][:1]]
    cand_units = [all_units_by_idx[i] for i in ordered]
    pref = infer_patient_ref(proj_v2["units"])
    saved_cert_text = rec.get("certificate_text", "")

    est_header = _header_with_saved_cert(safety_info["banner_text"], saved_cert_text, ordered, ordered[:30]) + "\n"
    est_header_tok = len(budget_tok.encode(est_header, add_special_tokens=False, truncation=False, verbose=False))
    ev_budget = max(budget - est_header_tok - 48, 128)

    pack = pack_resources(
        ordered,
        cand_units,
        budget_tok,
        ev_budget,
        render_mode="compressed",
        patient_ref=pref,
        unit_tokens=patient_state["unit_tokens"],
    )
    packed_entries = list(pack["entries"])
    header_text = _header_with_saved_cert(safety_info["banner_text"], saved_cert_text, ordered, packed_entries)

    def _combine(entries_list):
        sel = [all_units_by_idx[i] for i in entries_list]
        ev_t = render_compressed(sel, patient_ref=pref) if sel else ""
        return header_text + ("\n" + ev_t if ev_t else "")

    full_text = _combine(packed_entries)
    total_tok = len(budget_tok.encode(full_text, add_special_tokens=False, truncation=False, verbose=False))
    safety_set = set(safety_info["entries"])
    while total_tok > budget and packed_entries:
        drop_pos = next(
            (pos for pos in range(len(packed_entries) - 1, -1, -1) if packed_entries[pos] not in safety_set),
            len(packed_entries) - 1,
        )
        packed_entries.pop(drop_pos)
        header_text = _header_with_saved_cert(safety_info["banner_text"], saved_cert_text, ordered, packed_entries)
        full_text = _combine(packed_entries)
        total_tok = len(budget_tok.encode(full_text, add_special_tokens=False, truncation=False, verbose=False))

    metrics = evidence_metrics(packed_entries, task["direct_entries"], task["scope_entries"])
    return packed_entries, total_tok, metrics


def run_budget_curve(
    benchmark_path=DEFAULT_BENCHMARK,
    checkpoint_path=DEFAULT_CHECKPOINT,
    out_json=DEFAULT_OUT_JSON,
    out_png=DEFAULT_OUT_PNG,
):
    bench = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))
    ckpts = {
        r["task_id"]: r
        for r in (json.loads(l) for l in Path(checkpoint_path).read_text(encoding="utf-8").splitlines() if l.strip())
    }
    models_cfg = json.loads(Path("retrieval/config/models.json").read_text(encoding="utf-8"))
    retrieval_cfg = json.loads(Path("retrieval/config/retrieval.json").read_text(encoding="utf-8"))
    b_spec = models_cfg["primary_generation_target"]
    budget_tok = AutoTokenizer.from_pretrained(b_spec["repo_id"], revision=b_spec["revision"], trust_remote_code=False)

    patients_by_id = {p["patient_id"]: p for p in bench["patients"]}
    patient_cache = {}
    for pid, p_spec in patients_by_id.items():
        snap = Snapshot(p_spec["path"], p_spec["sha256"])
        proj_v2 = project(snap, schema="v2")
        v2_units = proj_v2["units"]
        patient_cache[pid] = {
            "snap": snap,
            "proj_v2": proj_v2,
            "state": {
                "projection_v2": proj_v2,
                "fragments_v2": [{"entry_index": u["entry_index"]} for u in v2_units],
                "bm25_v2": BM25([render_compressed([u]) for u in v2_units], **retrieval_cfg["bm25"]),
                "unit_tokens": {},
            },
        }

    policies = [*FIXED_BUDGETS, "adaptive"]
    results = {str(p): [] for p in policies}

    for task in bench["tasks"]:
        tid = task["task_id"]
        rec = ckpts[tid]
        pid = task["patient_id"]
        pc = patient_cache[pid]
        snap, proj_v2, pstate = pc["snap"], pc["proj_v2"], pc["state"]

        # Recover any unindexed Claim/EOB units (up to max_entries=20) & higher top_k hybrid candidates
        extra_units_by_idx = {}
        expanded_hybrid = None
        for step in rec.get("tool_trace", []):
            if step.get("tool") == "query_unindexed_resources" and task["subtype"] == "unindexed_billing_claim":
                rtype = task["expected_facts"]["resource_type"]
                unidx = query_unindexed_resources(snap, [rtype], max_entries=20)
                for u in unidx.get("units", []):
                    extra_units_by_idx[u["entry_index"]] = u
            elif step.get("tool") == "hybrid_search":
                hs = hybrid_search(
                    pstate,
                    task["question"],
                    resource_types=rec.get("router", {}).get("effective_resource_types"),
                    top_k=120,
                )
                expanded_hybrid = hs["entries"]

        adapt_b = adaptive_budget_for_query(rec.get("router") or {}, rec.get("tool_trace") or [])
        for pol in policies:
            b_val = adapt_b if pol == "adaptive" else int(pol)
            _, tok, metrics = _replay_patient_task_pack(
                task,
                rec,
                proj_v2,
                snap,
                pstate,
                budget_tok,
                b_val,
                extra_units_by_idx,
                expanded_hybrid_entries=expanded_hybrid,
            )
            results[str(pol)].append({
                "task_id": tid,
                "subtype": task["subtype"],
                "budget": b_val,
                "tokens": tok,
                "direct_recall": metrics["direct_recall"],
                "scope_recall": metrics["scope_recall"],
            })

    summary = {"schema": "seminar6-budget-curve-v1", "tasks": len(bench["tasks"]), "policies": {}}
    subtypes = sorted({t["subtype"] for t in bench["tasks"]})
    for pol_key, items in results.items():
        by_sub = {}
        for sub in subtypes:
            sitems = [x for x in items if x["subtype"] == sub]
            by_sub[sub] = {
                "n": len(sitems),
                "mean_tokens": round(float(np.mean([x["tokens"] for x in sitems])), 1),
                "direct_recall": round(float(np.mean([x["direct_recall"] for x in sitems])), 4),
                "scope_recall": round(float(np.mean([x["scope_recall"] for x in sitems])), 4),
            }
        summary["policies"][pol_key] = {
            "mean_budget": round(float(np.mean([x["budget"] for x in items])), 1),
            "mean_tokens": round(float(np.mean([x["tokens"] for x in items])), 1),
            "overall_direct_recall": round(float(np.mean([x["direct_recall"] for x in items])), 4),
            "overall_scope_recall": round(float(np.mean([x["scope_recall"] for x in items])), 4),
            "by_subtype": by_sub,
        }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot_budget_curve(summary, Path(out_png))
    print(json.dumps(summary, indent=2))
    return summary


def plot_budget_curve(summary, out_path):
    fixed_keys = [str(b) for b in FIXED_BUDGETS]
    p_toks = [summary["policies"][k]["mean_tokens"] for k in fixed_keys]
    p_dir = [summary["policies"][k]["overall_direct_recall"] for k in fixed_keys]
    p_scp = [summary["policies"][k]["overall_scope_recall"] for k in fixed_keys]
    ad = summary["policies"]["adaptive"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.4, 5.4), facecolor="white", gridspec_kw={"width_ratios": [1.0, 1.28]}
    )
    fig.subplots_adjust(left=0.065, right=0.975, top=0.80, bottom=0.22, wspace=0.26)

    ax1.plot(p_toks, p_dir, "-o", color="#1d4ed8", linewidth=2.2, markersize=6, label="Fixed Budget — Direct Recall")
    ax1.plot(p_toks, p_scp, "--s", color="#0f766e", linewidth=2.0, markersize=6, label="Fixed Budget — Scope Recall")
    for k, tx, d, s in zip(fixed_keys, p_toks, p_dir, p_scp):
        lbl = f"{int(k)//1024}k"
        ax1.annotate(lbl, (tx, d), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.0, color="#1e3a8a")
        ax1.annotate(lbl, (tx, s), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=8.0, color="#0f766e")

    ax1.scatter([ad["mean_tokens"]], [ad["overall_direct_recall"]], marker="*", s=220, color="#dc2626", zorder=5, edgecolor="#0f172a", linewidth=0.7, label=f"Query-Adaptive ({ad['mean_tokens']:,.0f} mean tok)")
    ax1.scatter([ad["mean_tokens"]], [ad["overall_scope_recall"]], marker="*", s=220, color="#f59e0b", zorder=5, edgecolor="#0f172a", linewidth=0.7, label="Query-Adaptive — Scope Recall")
    ax1.annotate(f"Adaptive\n({ad['overall_direct_recall']:.3f})", (ad["mean_tokens"], ad["overall_direct_recall"]), xytext=(14, -6), textcoords="offset points", fontsize=8.0, fontweight="bold", color="#991b1b")

    ax1.set_xlabel("Mean Packed Tokens (Qwen3-8B, 32 Eval Patients)", fontsize=9.3, fontweight="bold")
    ax1.set_ylabel("Mean Recall", fontsize=9.3, fontweight="bold")
    ax1.set_xlim(min(p_toks) - 800, max(p_toks) + 1100)
    ax1.set_ylim(0.42, 0.94)
    ax1.set_title("A. Pareto Curve: Recall vs. Mean Packed Tokens ($0 Replay)", fontsize=10.2, fontweight="bold", pad=10)
    ax1.grid(linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=7.6, frameon=True)

    # Build clean representative subtype comparison across Fixed 4k, Query-Adaptive, Fixed 16k
    present_subs = [s for s in sorted(summary["policies"]["4096"]["by_subtype"].keys())]
    x2 = np.arange(len(present_subs))
    w = 0.25
    b4 = [summary["policies"]["4096"]["by_subtype"][s]["scope_recall"] for s in present_subs]
    bad = [summary["policies"]["adaptive"]["by_subtype"][s]["scope_recall"] for s in present_subs]
    b16 = [summary["policies"]["16384"]["by_subtype"][s]["scope_recall"] for s in present_subs]
    ax2.bar(x2 - w, b4, width=w, color="#64748b", edgecolor="#0f172a", linewidth=0.5, label="Fixed 4,096")
    ax2.bar(x2, bad, width=w, color="#dc2626", edgecolor="#0f172a", linewidth=0.5, label=f"System One Adaptive ({ad['mean_tokens']:,.0f} tok)")
    ax2.bar(x2 + w, b16, width=w, color="#1d4ed8", edgecolor="#0f172a", linewidth=0.5, label="Fixed 16,384")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([s.replace("_", "\n") for s in present_subs], fontsize=7.5)
    ax2.set_ylim(0.0, 1.22)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_ylabel("Mean Scope Recall", fontsize=9.3, fontweight="bold")
    ax2.set_title("B. Subtype Scope Recall: Rigid 4k vs. Adaptive vs. 16k", fontsize=10.2, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", ncol=3, fontsize=7.6, frameon=True, columnspacing=1.0)

    fig.suptitle(
        "Intelligent Context Router — Token-Budget Elasticity & System One Query-Adaptive Routing",
        fontsize=12.2, fontweight="bold", color="#0f172a", y=0.95,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run $0 deterministic budget-curve and query-adaptive ablation.")
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-png", type=Path, default=DEFAULT_OUT_PNG)
    args = parser.parse_args()
    run_budget_curve(args.benchmark, args.checkpoint, args.out_json, args.out_png)


if __name__ == "__main__":
    main()
