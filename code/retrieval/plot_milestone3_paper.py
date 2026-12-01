import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PART_B_JSON = ROOT / "results" / "part-b-eval.json"
BUDGET_CURVE_JSON = ROOT / "retrieval" / "results" / "seminar6" / "budget-curve.json"
FIG_DIR = ROOT / "documentation" / "Report" / "Fig"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
})


def _save_both(fig, stem: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig1_budget_and_ablation(part_b: dict, budget_curve: dict):
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.6, 5.4), facecolor="white", gridspec_kw={"width_ratios": [1.05, 1.25]}
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.80, bottom=0.19, wspace=0.23)

    # Panel A: Token budget curve (v9 replay 4k..32k + Adaptive) vs Milestone 3 v15 held-out points
    pols = budget_curve["policies"]
    fixed_keys = ["4096", "8192", "16384", "32768"]
    v9_toks = [pols[k]["mean_tokens"] for k in fixed_keys]
    v9_dir = [pols[k]["overall_direct_recall"] for k in fixed_keys]
    v9_scp = [pols[k]["overall_scope_recall"] for k in fixed_keys]

    ax1.plot(v9_toks, v9_dir, "o--", color="#64748b", linewidth=1.8, markersize=6, label="Legacy v9 Tool Agent — Direct Recall (4k–32k)")
    ax1.plot(v9_toks, v9_scp, "s--", color="#94a3b8", linewidth=1.8, markersize=5.5, label="Legacy v9 Tool Agent — Scope Recall (4k–32k)")

    syn = part_b["track1_synthea_eval"]["arms"]
    a1 = syn["arm1_flat_qwen_8k"]
    a4 = syn["arm4a_full_gpt6_luna"]
    a2 = syn["arm2_long_context_128k"]

    # Plot Arm 1 Flat-Qwen 8k
    ax1.scatter([a1["efficiency"]["mean_packed_tokens"]], [a1["recall_corrected_v2"]["direct_recall"]], marker="D", s=72, color="#dc2626", zorder=5, label="Arm 1: Flat-Qwen 8k (Direct / Scope)")
    ax1.scatter([a1["efficiency"]["mean_packed_tokens"]], [a1["recall_corrected_v2"]["scope_recall"]], marker="D", s=62, facecolor="white", edgecolor="#dc2626", linewidth=1.8, zorder=5)

    # Plot Arm 4a Proof-Carrying Graph Router
    ax1.scatter([a4["efficiency"]["mean_packed_tokens"]], [a4["recall_corrected_v2"]["direct_recall"]], marker="*", s=220, color="#1d4ed8", edgecolor="#0f172a", linewidth=0.7, zorder=6, label="Arm 4a: Graph Router v15 (Direct / Scope)")
    ax1.scatter([a4["efficiency"]["mean_packed_tokens"]], [a4["recall_corrected_v2"]["scope_recall"]], marker="*", s=180, facecolor="#93c5fd", edgecolor="#1d4ed8", linewidth=1.2, zorder=6)

    ax1.annotate(
        f"Arm 4a Graph Router\n{a4['recall_corrected_v2']['direct_recall']:.3f} D / {a4['recall_corrected_v2']['scope_recall']:.3f} S\n({a4['efficiency']['mean_packed_tokens']:,.0f} tok)",
        xy=(a4["efficiency"]["mean_packed_tokens"], a4["recall_corrected_v2"]["direct_recall"]),
        xytext=(9200, 0.945),
        fontsize=7.8, fontweight="bold", color="#1e3a8a",
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#93c5fd", lw=0.8),
    )
    ax1.annotate(
        f"Flat-Qwen 8k\n({a1['recall_corrected_v2']['direct_recall']:.3f} D / {a1['recall_corrected_v2']['scope_recall']:.3f} S)",
        xy=(a1["efficiency"]["mean_packed_tokens"], a1["recall_corrected_v2"]["scope_recall"]),
        xytext=(3100, 0.28),
        fontsize=7.6, fontweight="bold", color="#991b1b",
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff5f5", ec="#fca5a5", lw=0.7),
    )
    ax1.text(
        0.98, 0.04,
        f"Arm 2 Long-Ctx <=128k: {a2['overflow_rate']*100:.1f}% overflow (26/32 pts)\nFull-cohort recall: {a2['recall_corrected_v2']['direct_recall']:.3f}",
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", fc="#fef2f2", ec="#fca5a5", lw=0.8),
        color="#7f1d1d",
    )

    ax1.set_xlim(2500, 16500)
    ax1.set_ylim(0.15, 1.08)
    ax1.set_xlabel("Mean Packed Evidence Tokens (Qwen3-8B Tokenizer)", fontsize=9.2, fontweight="bold")
    ax1.set_ylabel("Mean Held-Out Recall (32 Patients, n=160)", fontsize=9.2, fontweight="bold")
    ax1.set_title("A. Recall vs. Token Budget (v15 Graph Router Beats 32k Legacy)", fontsize=10.2, fontweight="bold", pad=12)
    ax1.grid(True, linestyle="--", alpha=0.35, color="#94a3b8")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", bbox_to_anchor=(0.99, 0.21), fontsize=6.9, frameon=True, edgecolor="#cbd5e1")

    # Panel B: 4-Arm Held-Out Ablation on gpt-6-luna
    arms = [
        ("arm1_flat_qwen_8k", "Arm 1: Flat-Qwen 8k", "#64748b"),
        ("arm2_long_context_128k", "Arm 2: Long-Ctx <=128k", "#0f766e"),
        ("arm3_graph_no_repair", "Arm 3: Graph (No Repair)", "#f59e0b"),
        ("arm4a_full_gpt6_luna", "Arm 4a: Full Graph Router", "#1d4ed8"),
    ]
    metrics = [
        ("Direct\nRecall v2", lambda d: d["recall_corrected_v2"]["direct_recall"]),
        ("Scope\nRecall v2", lambda d: d["recall_corrected_v2"]["scope_recall"]),
        ("Tier-1\nPointers", lambda d: d["faithfulness"]["tier1_post_repair"]),
        ("Symbolic\nT1+T2", lambda d: d["faithfulness"]["symbolic_t12_post_repair"]),
        ("Endpoint\nFact (T1+2)", lambda d: d["clinical_accuracy"]["endpoint_factual_accuracy_symbolic_t12"]),
        ("True-Neg\nVerif (T1+2)", lambda d: d["clinical_accuracy"]["true_negative_verified_rate_symbolic_t12"]),
    ]
    x = np.arange(len(metrics))
    w = 0.195
    offsets = (np.arange(len(arms)) - (len(arms) - 1) / 2.0) * w
    for i, (akey, lbl, col) in enumerate(arms):
        vals = [fn(syn[akey]) for _, fn in metrics]
        bars = ax2.bar(x + offsets[i], vals, width=w, label=lbl, color=col, edgecolor="#0f172a", linewidth=0.5)
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.016, f"{h:.2f}", ha="center", va="bottom", fontsize=6.4, rotation=90)

    ax2.set_xticks(x)
    ax2.set_xticklabels([m[0] for m in metrics], fontsize=8.0)
    ax2.set_ylim(0.0, 1.28)
    ax2.set_ylabel("Rate / Accuracy", fontsize=9.2, fontweight="bold")
    ax2.set_title("B. Held-Out Ablation on gpt-6-luna (p=0.0001 on All Core Lifts)", fontsize=10.2, fontweight="bold", pad=12)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, fontsize=7.5, frameon=True, edgecolor="#cbd5e1")

    fig.suptitle(
        "Milestone 3 (seminar6-runtime-v15) — Held-Out Synthea Retrieval Elasticity & Proof-Carrying Ablation",
        fontsize=12.2, fontweight="bold", color="#0f172a", y=0.96,
    )
    _save_both(fig, "m3_budget_recall_faithfulness")


def plot_fig2_multimodel_pareto(part_b: dict):
    syn = part_b["track1_synthea_eval"]["arms"]
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.6, 5.4), facecolor="white", gridspec_kw={"width_ratios": [1.15, 1.05]}
    )
    fig.subplots_adjust(left=0.055, right=0.98, top=0.80, bottom=0.18, wspace=0.25)

    # Panel A: Multi-generator generalization across 3 distinct model families
    models = [
        ("arm4a_full_gpt6_luna", "Arm 4a: gpt-6-luna\n(OpenAI Frontier)", "#1d4ed8"),
        ("arm4b_full_qwen3_30b_a3b", "Arm 4b: Qwen3-30B-A3B\n(Open-Weight MoE)", "#7c3aed"),
        ("arm4c_full_nova_micro", "Arm 4c: Amazon Nova Micro\n(Lightweight Small)", "#059669"),
    ]
    metrics = [
        ("Direct\nRec v2", lambda d: d["recall_corrected_v2"]["direct_recall"]),
        ("Scope\nRec v2", lambda d: d["recall_corrected_v2"]["scope_recall"]),
        ("Symbolic\nT1+T2", lambda d: d["faithfulness"]["symbolic_t12_post_repair"]),
        ("T1+T2 +\nNoContra", lambda d: d["faithfulness"]["t12_no_contradiction_post_repair"]),
        ("Strict\n3-Tier (v15)", lambda d: d["faithfulness"]["combined_post_repair"]),
        ("True-Neg\nVerif (T1+2)", lambda d: d["clinical_accuracy"]["true_negative_verified_rate_symbolic_t12"]),
    ]
    x = np.arange(len(metrics))
    w = 0.25
    offsets = (np.arange(len(models)) - 1.0) * w
    for i, (akey, lbl, col) in enumerate(models):
        vals = [fn(syn[akey]) for _, fn in metrics]
        bars = ax1.bar(x + offsets[i], vals, width=w, label=lbl, color=col, edgecolor="#0f172a", linewidth=0.55)
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in metrics], fontsize=8.0)
    ax1.set_ylim(0.0, 1.24)
    ax1.set_ylabel("Rate / Recall (n=160 Held-Out Tasks)", fontsize=9.2, fontweight="bold")
    ax1.set_title("A. Multi-Generator Generalization Across 3 Distinct Families", fontsize=10.2, fontweight="bold", pad=12)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, fontsize=7.0, frameon=True, edgecolor="#cbd5e1")

    # Panel B: Cost vs Symbolic T1+2 Faithfulness & Latency Pareto Frontier
    pts = [
        ("arm1_flat_qwen_8k", "Arm 1: Flat-Qwen 8k", "#64748b", "D", (-102, -16)),
        ("arm2_long_context_128k", "Arm 2: Long-Ctx <=128k\n(81.2% overflow)", "#0f766e", "X", (10, -4)),
        ("arm3_graph_no_repair", "Arm 3: Graph (No Repair)", "#f59e0b", "s", (10, -2)),
        ("arm4a_full_gpt6_luna", "Arm 4a: gpt-6-luna\n(p50=16.9s, $0.00319)", "#1d4ed8", "*", (-138, 4)),
        ("arm4b_full_qwen3_30b_a3b", "Arm 4b: Qwen3-30B-A3B\n(p50=7.2s, $0.00312)", "#7c3aed", "o", (12, -12)),
        ("arm4c_full_nova_micro", "Arm 4c: Nova Micro\n(p50=5.6s, $0.00071)", "#059669", "^", (-12, -32)),
    ]
    for akey, lbl, col, mk, offset in pts:
        d = syn[akey]
        cx = d["efficiency"]["mean_cost_per_query_usd"]
        cy = d["faithfulness"]["symbolic_t12_post_repair"]
        sz = 230 if mk == "*" else 115
        ax2.scatter([cx], [cy], s=sz, marker=mk, color=col, edgecolor="#0f172a", linewidth=0.8, zorder=5)
        ax2.annotate(lbl, xy=(cx, cy), xytext=offset, textcoords="offset points", fontsize=7.5, fontweight="bold" if "Arm 4" in lbl else "normal", color="#0f172a")

    # Draw Pareto frontier connecting Nova Micro -> Qwen3-30B-A3B -> gpt-6-luna
    p_x = [syn[k]["efficiency"]["mean_cost_per_query_usd"] for k in ("arm4c_full_nova_micro", "arm4b_full_qwen3_30b_a3b", "arm4a_full_gpt6_luna")]
    p_y = [syn[k]["faithfulness"]["symbolic_t12_post_repair"] for k in ("arm4c_full_nova_micro", "arm4b_full_qwen3_30b_a3b", "arm4a_full_gpt6_luna")]
    ax2.plot(p_x, p_y, "--", color="#1d4ed8", linewidth=1.4, alpha=0.75, label="Proof-Carrying Pareto Frontier")

    # Arrow showing Arm 3 -> Arm 4a repair lift
    a3 = syn["arm3_graph_no_repair"]
    a4 = syn["arm4a_full_gpt6_luna"]
    ax2.annotate(
        "",
        xy=(a4["efficiency"]["mean_cost_per_query_usd"], a4["faithfulness"]["symbolic_t12_post_repair"] - 0.025),
        xytext=(a3["efficiency"]["mean_cost_per_query_usd"], a3["faithfulness"]["symbolic_t12_post_repair"] + 0.025),
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.6, ls=":"),
    )
    ax2.text(0.00335, 0.43, "1-Shot Repair\n+64.4 pp (p=0.0001)", fontsize=7.4, color="#b45309", fontweight="bold", ha="left")

    ax2.set_xscale("log")
    ax2.set_xlim(0.00048, 0.0085)
    ax2.set_ylim(0.0, 1.02)
    ax2.set_xlabel("Mean API Cost per Query (USD, Log Scale)", fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("Symbolic Tier-1 + Tier-2 Faithfulness", fontsize=9.2, fontweight="bold")
    ax2.set_title("B. Cost–Faithfulness Pareto Frontier (All Arms, n=160)", fontsize=10.2, fontweight="bold", pad=10)
    ax2.grid(True, which="both", linestyle="--", alpha=0.3, color="#94a3b8")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=7.8, frameon=True, edgecolor="#cbd5e1")

    fig.suptitle(
        "Multi-Model Generalization & Cost–Faithfulness Tradeoff (OpenAI · Alibaba Qwen3 · Amazon Nova)",
        fontsize=12.2, fontweight="bold", color="#0f172a", y=0.96,
    )
    _save_both(fig, "m3_multimodel_pareto")


def plot_fig3_mimic_zero_shot(part_b: dict):
    mim = part_b["track2_mimic_icu"]["arms"]
    fq = mim["mimic_flat_qwen_8k"]
    gr = mim["mimic_full_graph_8k"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.6, 5.3), facecolor="white", gridspec_kw={"width_ratios": [1.15, 1.15]}
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.80, bottom=0.19, wspace=0.22)

    # Panel A: Per-category Direct & Scope Recall on real-world MIMIC-IV ICU (n=60 @ 8k)
    cats = [
        ("icu_lab_trend", "ICU Lab\nTrend (n=15)"),
        ("icu_episode_join", "ICU Episode\nJoin (n=15)"),
        ("icu_active_summary", "ICU Active\nSummary (n=15)"),
        ("icu_medication_check", "ICU Medication\nCheck (n=15)"),
    ]
    x = np.arange(len(cats))
    w = 0.195
    series = [
        ("Flat-Qwen 8k — Direct", [fq["by_category"][c]["direct_recall_v2"] for c, _ in cats], "#94a3b8", None),
        ("Flat-Qwen 8k — Scope", [fq["by_category"][c]["scope_recall_v2"] for c, _ in cats], "#cbd5e1", "//"),
        ("Graph Router 8k — Direct", [gr["by_category"][c]["direct_recall_v2"] for c, _ in cats], "#1d4ed8", None),
        ("Graph Router 8k — Scope", [gr["by_category"][c]["scope_recall_v2"] for c, _ in cats], "#60a5fa", "//"),
    ]
    offsets = (np.arange(len(series)) - 1.5) * w
    for i, (lbl, vals, col, hatch) in enumerate(series):
        bars = ax1.bar(x + offsets[i], vals, width=w, label=lbl, color=col, hatch=hatch, edgecolor="#0f172a", linewidth=0.55)
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in cats], fontsize=8.4)
    ax1.set_ylim(0.0, 1.26)
    ax1.set_ylabel("Mean Recall @ 8,192 Tokens", fontsize=9.2, fontweight="bold")
    ax1.set_title("A. Zero-Shot ICU Retrieval Across 4 MIMIC-IV Categories", fontsize=10.2, fontweight="bold", pad=12)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, fontsize=7.4, frameon=True, edgecolor="#cbd5e1")

    # Panel B: Faithfulness, Factual Accuracy, and True-Negative Safety on MIMIC-IV (n=60)
    metrics = [
        ("Tier-1\nPointers\n(p=0.0091)", fq["faithfulness"]["tier1_post_repair"], gr["faithfulness"]["tier1_post_repair"]),
        ("Symbolic\nT1+T2\n(p=0.0004)", fq["faithfulness"]["symbolic_t12_post_repair"], gr["faithfulness"]["symbolic_t12_post_repair"]),
        ("Strict\n3-Tier (v15)\n(p=0.0419)", fq["faithfulness"]["combined_post_repair"], gr["faithfulness"]["combined_post_repair"]),
        ("Endpoint\nFact T1+2\n(p=0.0001)", fq["clinical_accuracy"]["endpoint_factual_accuracy_symbolic_t12"], gr["clinical_accuracy"]["endpoint_factual_accuracy_symbolic_t12"]),
        ("True-Neg\nVerif (7/7)\n(p=0.0001)", fq["clinical_accuracy"]["true_negative_verified_rate_symbolic_t12"], gr["clinical_accuracy"]["true_negative_verified_rate_symbolic_t12"]),
    ]
    mx = np.arange(len(metrics))
    bw = 0.34
    b1 = ax2.bar(mx - bw / 2, [m[1] for m in metrics], width=bw, label=f"MIMIC Flat-Qwen 8k ({fq['efficiency']['mean_packed_tokens']:,.0f} tok)", color="#64748b", edgecolor="#0f172a", linewidth=0.55)
    b2 = ax2.bar(mx + bw / 2, [m[2] for m in metrics], width=bw, label=f"MIMIC Full Graph Router 8k ({gr['efficiency']['mean_packed_tokens']:,.0f} tok)", color="#1d4ed8", edgecolor="#0f172a", linewidth=0.55)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.016, f"{h*100:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    ax2.set_xticks(mx)
    ax2.set_xticklabels([m[0] for m in metrics], fontsize=8.0)
    ax2.set_ylim(0.0, 1.24)
    ax2.set_ylabel("Rate / Accuracy (n=60 Live ICU Tasks)", fontsize=9.2, fontweight="bold")
    ax2.set_title("B. Zero-Shot ICU Verification, Fact Accuracy & Safety (gpt-6-luna)", fontsize=10.2, fontweight="bold", pad=12)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, fontsize=7.2, frameon=True, edgecolor="#cbd5e1")

    fig.suptitle(
        "Real-World Zero-Shot EHR Generalization — MIMIC-IV-on-FHIR Demo v2.1.0 (100 ICU Patients · 933,728 Resources · 100% Pointer Integrity)",
        fontsize=11.6, fontweight="bold", color="#0f172a", y=0.96,
    )
    _save_both(fig, "m3_mimic_zero_shot")


def main():
    part_b = json.loads(PART_B_JSON.read_text(encoding="utf-8"))
    budget_curve = json.loads(BUDGET_CURVE_JSON.read_text(encoding="utf-8"))
    plot_fig1_budget_and_ablation(part_b, budget_curve)
    plot_fig2_multimodel_pareto(part_b)
    plot_fig3_mimic_zero_shot(part_b)
    print("Generated vector PDF + 300-DPI PNG publication figures in", FIG_DIR)


if __name__ == "__main__":
    main()
