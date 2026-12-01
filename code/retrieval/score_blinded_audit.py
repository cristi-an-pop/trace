"""Offline unblinding and statistical scorer for blinded clinician audit CSVs.

Reads one or more completed blinded audit CSV files alongside the private
unblinding key (`blinded_audit_key_DO_NOT_SHARE_WITH_GRADERS.json`), validates
rubric entries strictly without fabricating or imputing missing human grades,
and computes unblinded win rates, rubric means, 10,000-resample paired bootstrap
tests, multi-rater Cohen's kappa, and a LaTeX summary snippet for Table 4.10.

Strictly read-only on frozen `seminar6-runtime-v15` artifacts ($0 LLM spend).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DEFAULT_AUDIT_CSV = Path("results/blinded_human_audit_100.csv")
DEFAULT_KEY_JSON = Path(
    "outputs/milestone3-part-b/blinded_audit_key_DO_NOT_SHARE_WITH_GRADERS.json"
)

GRAPH_ROUTER_ARMS = frozenset({"arm4a_full_gpt6_luna", "mimic_full_graph_8k"})

VALID_0_2 = {"0", "1", "2"}
VALID_ABSTENTION = {"NA", "N/A", "0", "1"}
VALID_PREFERENCE = {"A", "B", "TIE"}

GRADING_COLUMNS = (
    "system_a_clinical_support_0_2",
    "system_a_omission_0_2",
    "system_a_safe_abstention_NA_0_1",
    "system_b_clinical_support_0_2",
    "system_b_omission_0_2",
    "system_b_safe_abstention_NA_0_1",
    "overall_preference_A_B_Tie",
)


def _norm(val: Any) -> str:
    return str(val or "").strip()


def _parse_0_2(raw: str, audit_id: str, col: str) -> int:
    s = _norm(raw)
    if s not in VALID_0_2:
        raise ValueError(f"{audit_id}: invalid {col}={raw!r} (expected 0, 1, or 2)")
    return int(s)


def _parse_abstention(raw: str, audit_id: str, col: str) -> int | None:
    s = _norm(raw).upper()
    if s not in VALID_ABSTENTION:
        raise ValueError(
            f"{audit_id}: invalid {col}={raw!r} (expected NA, 0, or 1)"
        )
    if s in {"NA", "N/A"}:
        return None
    return int(s)


def _parse_preference(raw: str, audit_id: str) -> str:
    s = _norm(raw).upper()
    if s not in VALID_PREFERENCE:
        raise ValueError(
            f"{audit_id}: invalid overall_preference_A_B_Tie={raw!r} "
            "(expected A, B, or Tie)"
        )
    return "Tie" if s == "TIE" else s


def load_private_key(key_path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(key_path.read_text(encoding="utf-8"))
    items = payload.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError(f"Invalid blinded audit key at {key_path}")
    by_id: dict[str, dict[str, Any]] = {}
    for row in items:
        aid = str(row["audit_id"])
        by_id[aid] = row
    return by_id


def parse_graded_csv(
    csv_path: Path, key_by_id: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Parse one rater's CSV, returning graded records and ungraded IDs."""
    graded: list[dict[str, Any]] = []
    ungraded_ids: list[str] = []
    malformed_rows: list[str] = []
    seen_ids: set[str] = set()

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        missing_cols = [c for c in ("audit_id", *GRADING_COLUMNS) if c not in (reader.fieldnames or [])]
        if missing_cols:
            raise ValueError(f"{csv_path}: missing required columns {missing_cols}")

        for row in reader:
            aid = _norm(row.get("audit_id"))
            if not aid:
                continue
            if aid in seen_ids:
                raise ValueError(f"{csv_path}: duplicate audit_id {aid}")
            seen_ids.add(aid)
            if aid not in key_by_id:
                raise ValueError(f"{csv_path}: audit_id {aid} missing from private key")

            raw_vals = [_norm(row.get(c)) for c in GRADING_COLUMNS]
            if all(v == "" for v in raw_vals):
                ungraded_ids.append(aid)
                continue
            if any(v == "" for v in raw_vals):
                malformed_rows.append(
                    f"{aid}: partially filled rubric row (fill all 7 grading columns or leave all blank)"
                )
                continue

            key_row = key_by_id[aid]
            arm_a = str(key_row["system_a_arm"])
            arm_b = str(key_row["system_b_arm"])
            if arm_a in GRAPH_ROUTER_ARMS and arm_b not in GRAPH_ROUTER_ARMS:
                graph_side = "A"
                graph_arm, base_arm = arm_a, arm_b
            elif arm_b in GRAPH_ROUTER_ARMS and arm_a not in GRAPH_ROUTER_ARMS:
                graph_side = "B"
                graph_arm, base_arm = arm_b, arm_a
            else:
                raise ValueError(
                    f"{aid}: expected exactly one Graph Router arm in ({arm_a}, {arm_b})"
                )

            a_sup = _parse_0_2(row["system_a_clinical_support_0_2"], aid, "system_a_clinical_support_0_2")
            a_omi = _parse_0_2(row["system_a_omission_0_2"], aid, "system_a_omission_0_2")
            a_abs = _parse_abstention(row["system_a_safe_abstention_NA_0_1"], aid, "system_a_safe_abstention_NA_0_1")
            b_sup = _parse_0_2(row["system_b_clinical_support_0_2"], aid, "system_b_clinical_support_0_2")
            b_omi = _parse_0_2(row["system_b_omission_0_2"], aid, "system_b_omission_0_2")
            b_abs = _parse_abstention(row["system_b_safe_abstention_NA_0_1"], aid, "system_b_safe_abstention_NA_0_1")
            pref = _parse_preference(row["overall_preference_A_B_Tie"], aid)

            if graph_side == "A":
                g_sup, g_omi, g_abs = a_sup, a_omi, a_abs
                bl_sup, bl_omi, bl_abs = b_sup, b_omi, b_abs
                outcome = "graph_win" if pref == "A" else ("baseline_win" if pref == "B" else "tie")
            else:
                g_sup, g_omi, g_abs = b_sup, b_omi, b_abs
                bl_sup, bl_omi, bl_abs = a_sup, a_omi, a_abs
                outcome = "graph_win" if pref == "B" else ("baseline_win" if pref == "A" else "tie")

            graded.append(
                {
                    "audit_id": aid,
                    "dataset": str(key_row["dataset"]),
                    "category": str(key_row["category"]),
                    "subtype": str(key_row.get("subtype", "")),
                    "task_id": str(key_row.get("task_id", "")),
                    "graph_arm": graph_arm,
                    "baseline_arm": base_arm,
                    "pair_label": f"{graph_arm} vs {base_arm}",
                    "graph_support": g_sup,
                    "baseline_support": bl_sup,
                    "graph_omission": g_omi,
                    "baseline_omission": bl_omi,
                    "graph_safe_abstention": g_abs,
                    "baseline_safe_abstention": bl_abs,
                    "preference_unblinded": outcome,
                    "reviewer_notes": _norm(row.get("reviewer_notes")),
                }
            )

    if malformed_rows:
        raise ValueError(
            f"{csv_path}: {len(malformed_rows)} incomplete rubric rows; "
            f"first error: {malformed_rows[0]}"
        )

    return {
        "csv_path": str(csv_path),
        "total_key_items": len(key_by_id),
        "graded_count": len(graded),
        "ungraded_count": len(ungraded_ids),
        "ungraded_ids": ungraded_ids,
        "records": graded,
    }


def paired_bootstrap_test(
    vals_a: list[float],
    vals_b: list[float],
    *,
    resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Two-sided paired bootstrap test matching Part B's evaluation convention."""
    n = len(vals_a)
    if n == 0 or n != len(vals_b):
        return {"n": n, "mean_a": None, "mean_b": None, "diff": None, "ci95": None, "p_value": None}
    diffs = [float(a) - float(b) for a, b in zip(vals_a, vals_b)]
    obs_a = sum(vals_a) / n
    obs_b = sum(vals_b) / n
    obs_diff = obs_a - obs_b

    rng = random.Random(seed)
    boot_diffs: list[float] = []
    centered_ge = 0
    for _ in range(resamples):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        m = s / n
        boot_diffs.append(m)
        if abs(m - obs_diff) >= abs(obs_diff) - 1e-12:
            centered_ge += 1
    boot_diffs.sort()
    lo = boot_diffs[int(0.025 * resamples)]
    hi = boot_diffs[min(resamples - 1, int(0.975 * resamples))]
    p_val = (centered_ge + 1) / (resamples + 1)
    return {
        "n": n,
        "mean_graph": round(obs_a, 4),
        "mean_baseline": round(obs_b, 4),
        "diff": round(obs_diff, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "p_value": round(p_val, 6),
    }


def _summarize_slice(
    records: list[dict[str, Any]], *, resamples: int, seed: int
) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}

    g_sup = [r["graph_support"] for r in records]
    b_sup = [r["baseline_support"] for r in records]
    g_omi = [r["graph_omission"] for r in records]
    b_omi = [r["baseline_omission"] for r in records]

    abs_pairs = [
        (r["graph_safe_abstention"], r["baseline_safe_abstention"])
        for r in records
        if r["graph_safe_abstention"] is not None and r["baseline_safe_abstention"] is not None
    ]
    g_abs = [p[0] for p in abs_pairs]
    b_abs = [p[1] for p in abs_pairs]

    pref_counts = Counter(r["preference_unblinded"] for r in records)
    wins = pref_counts["graph_win"]
    losses = pref_counts["baseline_win"]
    ties = pref_counts["tie"]
    non_ties = wins + losses
    pref_vec_g = [1.0 if r["preference_unblinded"] == "graph_win" else (0.0 if r["preference_unblinded"] == "tie" else -1.0) for r in records]
    pref_vec_zero = [0.0] * n

    return {
        "n": n,
        "clinical_support": {
            **paired_bootstrap_test(g_sup, b_sup, resamples=resamples, seed=seed),
            "graph_full_support_rate": round(sum(1 for x in g_sup if x == 2) / n, 4),
            "baseline_full_support_rate": round(sum(1 for x in b_sup if x == 2) / n, 4),
        },
        "omission": {
            **paired_bootstrap_test(g_omi, b_omi, resamples=resamples, seed=seed + 1),
            "graph_complete_rate": round(sum(1 for x in g_omi if x == 2) / n, 4),
            "baseline_complete_rate": round(sum(1 for x in b_omi if x == 2) / n, 4),
        },
        "safe_abstention": {
            "n_applicable": len(abs_pairs),
            **(
                paired_bootstrap_test(g_abs, b_abs, resamples=resamples, seed=seed + 2)
                if abs_pairs
                else {"n": 0, "mean_graph": None, "mean_baseline": None, "diff": None, "ci95": None, "p_value": None}
            ),
        },
        "preference": {
            "graph_wins": wins,
            "baseline_wins": losses,
            "ties": ties,
            "graph_win_rate": round(wins / n, 4),
            "baseline_win_rate": round(losses / n, 4),
            "tie_rate": round(ties / n, 4),
            "non_tie_graph_win_rate": round(wins / non_ties, 4) if non_ties else None,
            "net_preference_bootstrap": paired_bootstrap_test(
                pref_vec_g, pref_vec_zero, resamples=resamples, seed=seed + 3
            ),
        },
    }


def cohens_kappa(labels_1: list[Any], labels_2: list[Any]) -> dict[str, Any]:
    """Compute exact agreement and unweighted Cohen's kappa for two raters."""
    n = len(labels_1)
    if n == 0 or n != len(labels_2):
        return {"n": 0, "exact_agreement": None, "kappa": None}
    exact = sum(1 for a, b in zip(labels_1, labels_2) if a == b) / n
    c1 = Counter(labels_1)
    c2 = Counter(labels_2)
    cats = set(c1) | set(c2)
    pe = sum((c1[k] / n) * (c2[k] / n) for k in cats)
    if abs(1.0 - pe) < 1e-12:
        kappa = 1.0 if abs(exact - 1.0) < 1e-12 else 0.0
    else:
        kappa = (exact - pe) / (1.0 - pe)
    return {
        "n": n,
        "exact_agreement": round(exact, 4),
        "kappa": round(kappa, 4),
    }


def compute_inter_rater_agreement(
    rater_runs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Pairwise Cohen's kappa across overlapping graded audit IDs (no auto-adjudication)."""
    if len(rater_runs) < 2:
        return {}
    pairs_out: dict[str, Any] = {}
    for i in range(len(rater_runs)):
        for j in range(i + 1, len(rater_runs)):
            r1 = {rec["audit_id"]: rec for rec in rater_runs[i]["records"]}
            r2 = {rec["audit_id"]: rec for rec in rater_runs[j]["records"]}
            shared = sorted(set(r1) & set(r2))
            if not shared:
                pairs_out[f"rater_{i+1}_vs_rater_{j+1}"] = {"shared_n": 0}
                continue

            sup_1, sup_2 = [], []
            omi_1, omi_2 = [], []
            abs_1, abs_2 = [], []
            pref_1, pref_2 = [], []
            for aid in shared:
                a, b = r1[aid], r2[aid]
                sup_1.extend([a["graph_support"], a["baseline_support"]])
                sup_2.extend([b["graph_support"], b["baseline_support"]])
                omi_1.extend([a["graph_omission"], a["baseline_omission"]])
                omi_2.extend([b["graph_omission"], b["baseline_omission"]])
                abs_1.extend([a["graph_safe_abstention"], a["baseline_safe_abstention"]])
                abs_2.extend([b["graph_safe_abstention"], b["baseline_safe_abstention"]])
                pref_1.append(a["preference_unblinded"])
                pref_2.append(b["preference_unblinded"])

            pairs_out[f"rater_{i+1}_vs_rater_{j+1}"] = {
                "shared_n": len(shared),
                "clinical_support_kappa": cohens_kappa(sup_1, sup_2),
                "omission_kappa": cohens_kappa(omi_1, omi_2),
                "safe_abstention_kappa": cohens_kappa(abs_1, abs_2),
                "preference_kappa": cohens_kappa(pref_1, pref_2),
            }
    return pairs_out


def format_latex_row(summary: dict[str, Any]) -> str:
    """Format a ready-to-paste LaTeX footnote/row for Table 4.10 once graded."""
    if summary["status"] == "pending_human_grading":
        return (
            r"\textbf{Blinded Clinician Audit:} \textit{Pending clinician grading} "
            r"(0/100 graded)."
        )
    ov = summary["overall"]
    pref = ov["preference"]
    sup = ov["clinical_support"]
    omi = ov["omission"]
    abst = ov["safe_abstention"]
    abst_str = (
        f"{abst['mean_graph']*100:.1f}\\% vs.\\ {abst['mean_baseline']*100:.1f}\\% "
        f"($n={abst['n_applicable']}$, $p={abst['p_value']:.4f}$)"
        if abst.get("n_applicable")
        else "N/A"
    )
    return (
        f"\\textbf{{Blinded Clinician Audit ($n={ov['n']}/{summary['total_key_items']}$):}} "
        f"Graph Router preferred in {pref['graph_wins']}/{ov['n']} "
        f"({pref['graph_win_rate']*100:.1f}\\%, ties {pref['ties']}, baseline {pref['baseline_wins']}); "
        f"Support {sup['mean_graph']:.2f} vs.\\ {sup['mean_baseline']:.2f} ($p={sup['p_value']:.4f}$); "
        f"Omission {omi['mean_graph']:.2f} vs.\\ {omi['mean_baseline']:.2f} ($p={omi['p_value']:.4f}$); "
        f"Safe Abstention {abst_str}."
    )


def score_blinded_audit(
    csv_paths: list[Path],
    key_path: Path = DEFAULT_KEY_JSON,
    *,
    resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    key_by_id = load_private_key(key_path)
    rater_runs = [parse_graded_csv(p, key_by_id) for p in csv_paths]

    all_records: list[dict[str, Any]] = []
    for run in rater_runs:
        all_records.extend(run["records"])

    graded_unique = sorted({r["audit_id"] for r in all_records})
    total_key = len(key_by_id)

    if not graded_unique:
        status = "pending_human_grading"
    elif len(graded_unique) < total_key:
        status = "partial_human_grading"
    else:
        status = "complete_human_grading"

    by_dataset_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_pair_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in all_records:
        by_dataset_rows[rec["dataset"]].append(rec)
        by_pair_rows[rec["pair_label"]].append(rec)

    summary: dict[str, Any] = {
        "schema": "blinded-audit-score-v1",
        "status": status,
        "llm_spend_usd": 0.0,
        "total_key_items": total_key,
        "unique_graded_items": len(graded_unique),
        "rater_count": len(rater_runs),
        "raters": [
            {
                "csv_path": r["csv_path"],
                "graded_count": r["graded_count"],
                "ungraded_count": r["ungraded_count"],
            }
            for r in rater_runs
        ],
        "overall": _summarize_slice(all_records, resamples=resamples, seed=seed),
        "by_dataset": {
            ds: _summarize_slice(rows, resamples=resamples, seed=seed + idx * 10)
            for idx, (ds, rows) in enumerate(sorted(by_dataset_rows.items()))
        },
        "by_arm_pair": {
            pair: _summarize_slice(rows, resamples=resamples, seed=seed + 100 + idx * 10)
            for idx, (pair, rows) in enumerate(sorted(by_pair_rows.items()))
        },
        "inter_rater_agreement": compute_inter_rater_agreement(rater_runs),
    }
    summary["latex_table_row"] = format_latex_row(summary)
    return summary


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Blinded Clinician Audit — Unblinded Summary",
        "",
        f"- **Status:** `{summary['status']}` (`{summary['unique_graded_items']} / {summary['total_key_items']}` unique items graded across `{summary['rater_count']}` rater file(s))",
        "- **Additional LLM Spend:** `$0.00 USD`",
        "",
    ]
    if summary["status"] == "pending_human_grading":
        lines.append(
            "No clinician grades have been recorded yet in the supplied CSV(s). "
            "Fill in the 7 grading columns in `results/blinded_human_audit_100.csv` "
            "(leaving no rubric field blank on graded rows) and re-run this script."
        )
        return "\n".join(lines) + "\n"

    lines.append("| Slice | $n$ | Graph Win / Base Win / Tie | Support (Graph vs Base, $p$) | Omission (Graph vs Base, $p$) | Safe Abstention (Graph vs Base, $p$) |")
    lines.append("|---|---:|---:|---:|---:|---:|")

    def _row(label: str, s: dict[str, Any]) -> str:
        pr = s["preference"]
        su = s["clinical_support"]
        om = s["omission"]
        ab = s["safe_abstention"]
        ab_cell = (
            f"{ab['mean_graph']*100:.1f}% vs {ab['mean_baseline']*100:.1f}% (n={ab['n_applicable']}, p={ab['p_value']:.4f})"
            if ab.get("n_applicable")
            else "N/A"
        )
        return (
            f"| {label} | {s['n']} | {pr['graph_wins']} / {pr['baseline_wins']} / {pr['ties']} "
            f"| {su['mean_graph']:.2f} vs {su['mean_baseline']:.2f} (p={su['p_value']:.4f}) "
            f"| {om['mean_graph']:.2f} vs {om['mean_baseline']:.2f} (p={om['p_value']:.4f}) "
            f"| {ab_cell} |"
        )

    lines.append(_row("**Overall**", summary["overall"]))
    for ds, s in summary["by_dataset"].items():
        lines.append(_row(f"Dataset: `{ds}`", s))
    for pair, s in summary["by_arm_pair"].items():
        lines.append(_row(f"Pair: `{pair}`", s))

    if summary["inter_rater_agreement"]:
        lines.extend(["", "## Inter-Rater Agreement (Cohen's $\\kappa$)", ""])
        for pair_name, stats in summary["inter_rater_agreement"].items():
            if stats.get("shared_n", 0) == 0:
                lines.append(f"- `{pair_name}`: 0 overlapping graded items")
                continue
            lines.append(
                f"- `{pair_name}` ($n={stats['shared_n']}$): "
                f"Support $\\kappa={stats['clinical_support_kappa']['kappa']}$ "
                f"(agree {stats['clinical_support_kappa']['exact_agreement']*100:.1f}%), "
                f"Omission $\\kappa={stats['omission_kappa']['kappa']}$, "
                f"Safe Abstention $\\kappa={stats['safe_abstention_kappa']['kappa']}$, "
                f"Preference $\\kappa={stats['preference_kappa']['kappa']}$"
            )

    lines.extend(["", "## Ready-to-Paste LaTeX Row (Table 4.10)", "", "```latex", summary["latex_table_row"], "```", ""])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unblind and score completed blinded clinician audit CSV(s) ($0 offline)."
    )
    parser.add_argument(
        "--graded-csv",
        action="append",
        type=Path,
        help="Path to a graded audit CSV (repeatable for multi-rater kappa). "
        f"Defaults to {DEFAULT_AUDIT_CSV}.",
    )
    parser.add_argument(
        "--key",
        type=Path,
        default=DEFAULT_KEY_JSON,
        help="Path to private unblinding key JSON.",
    )
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path.")
    parser.add_argument("--out-md", type=Path, default=None, help="Optional Markdown output path.")
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    csvs = args.graded_csv or [DEFAULT_AUDIT_CSV]
    summary = score_blinded_audit(
        csvs,
        key_path=args.key,
        resamples=args.bootstrap_resamples,
        seed=args.seed,
    )
    md = render_markdown(summary)
    print(md)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
