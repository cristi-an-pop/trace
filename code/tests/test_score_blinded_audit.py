"""Unit tests for offline blinded clinician audit unblinding and scoring."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from retrieval.score_blinded_audit import (
    DEFAULT_AUDIT_CSV,
    DEFAULT_KEY_JSON,
    cohens_kappa,
    render_markdown,
    score_blinded_audit,
)


def _write_fixture(root: Path, rows_r1: list[dict], rows_r2: list[dict] | None = None):
    key_path = root / "key.json"
    key_payload = {
        "schema": "blinded-audit-key-v1",
        "items": [
            {
                "audit_id": "AUDIT-001",
                "dataset": "MIMIC-IV-ICU",
                "task_id": "mimic:1",
                "category": "icu_medication_check",
                "subtype": "icu_med_negative",
                "system_a_arm": "mimic_full_graph_8k",
                "system_b_arm": "mimic_flat_qwen_8k",
            },
            {
                "audit_id": "AUDIT-002",
                "dataset": "Synthea-HeldOut",
                "task_id": "eval:1",
                "category": "open_clinical_summary",
                "subtype": "open_clinical_summary",
                "system_a_arm": "arm1_flat_qwen_8k",
                "system_b_arm": "arm4a_full_gpt6_luna",
            },
            {
                "audit_id": "AUDIT-003",
                "dataset": "Synthea-HeldOut",
                "task_id": "eval:2",
                "category": "temporal_lab_trend",
                "subtype": "lab_extremes",
                "system_a_arm": "arm3_graph_no_repair",
                "system_b_arm": "arm4a_full_gpt6_luna",
            },
        ],
    }
    key_path.write_text(json.dumps(key_payload), encoding="utf-8")

    fieldnames = [
        "audit_id",
        "dataset",
        "category",
        "question",
        "verbalized_gold_evidence",
        "system_a_output",
        "system_b_output",
        "system_a_clinical_support_0_2",
        "system_a_omission_0_2",
        "system_a_safe_abstention_NA_0_1",
        "system_b_clinical_support_0_2",
        "system_b_omission_0_2",
        "system_b_safe_abstention_NA_0_1",
        "overall_preference_A_B_Tie",
        "reviewer_notes",
    ]

    def _dump(path: Path, rows: list[dict]) -> Path:
        with path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            for r in rows:
                base = {k: "" for k in fieldnames}
                base.update(r)
                w.writerow(base)
        return path

    csv1 = _dump(root / "rater1.csv", rows_r1)
    csv2 = _dump(root / "rater2.csv", rows_r2) if rows_r2 is not None else None
    return key_path, csv1, csv2


class TestScoreBlindedAudit(unittest.TestCase):
    def test_real_ungraded_template_reports_pending_without_fabrication(self) -> None:
        if not DEFAULT_AUDIT_CSV.exists() or not DEFAULT_KEY_JSON.exists():
            self.skipTest("Blinded audit artifacts not present")
        res = score_blinded_audit(
            [DEFAULT_AUDIT_CSV], key_path=DEFAULT_KEY_JSON, resamples=200
        )
        self.assertEqual(res["status"], "pending_human_grading")
        self.assertEqual(res["total_key_items"], 100)
        self.assertEqual(res["unique_graded_items"], 0)
        self.assertEqual(res["llm_spend_usd"], 0.0)
        self.assertIn("Pending clinician grading", res["latex_table_row"])

    def test_unblinding_mapping_bootstrap_and_multirater_kappa(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # AUDIT-001: Graph is A, Baseline is B -> A wins
            # AUDIT-002: Graph is B, Baseline is A -> B wins
            # AUDIT-003: Graph is B, Baseline is A -> Tie
            r1 = [
                {
                    "audit_id": "AUDIT-001",
                    "system_a_clinical_support_0_2": "2",
                    "system_a_omission_0_2": "2",
                    "system_a_safe_abstention_NA_0_1": "1",
                    "system_b_clinical_support_0_2": "1",
                    "system_b_omission_0_2": "0",
                    "system_b_safe_abstention_NA_0_1": "0",
                    "overall_preference_A_B_Tie": "A",
                },
                {
                    "audit_id": "AUDIT-002",
                    "system_a_clinical_support_0_2": "1",
                    "system_a_omission_0_2": "0",
                    "system_a_safe_abstention_NA_0_1": "NA",
                    "system_b_clinical_support_0_2": "2",
                    "system_b_omission_0_2": "2",
                    "system_b_safe_abstention_NA_0_1": "NA",
                    "overall_preference_A_B_Tie": "B",
                },
                {
                    "audit_id": "AUDIT-003",
                    "system_a_clinical_support_0_2": "1",
                    "system_a_omission_0_2": "2",
                    "system_a_safe_abstention_NA_0_1": "NA",
                    "system_b_clinical_support_0_2": "2",
                    "system_b_omission_0_2": "2",
                    "system_b_safe_abstention_NA_0_1": "NA",
                    "overall_preference_A_B_Tie": "Tie",
                },
            ]
            # Rater 2 agrees on AUDIT-001 & AUDIT-002, prefers B on AUDIT-003
            r2 = [dict(x) for x in r1]
            r2[2]["overall_preference_A_B_Tie"] = "B"

            key_path, csv1, csv2 = _write_fixture(root, r1, r2)

            single = score_blinded_audit([csv1], key_path=key_path, resamples=500, seed=7)
            self.assertEqual(single["status"], "complete_human_grading")
            self.assertEqual(single["overall"]["n"], 3)
            self.assertEqual(single["overall"]["preference"]["graph_wins"], 2)
            self.assertEqual(single["overall"]["preference"]["baseline_wins"], 0)
            self.assertEqual(single["overall"]["preference"]["ties"], 1)
            self.assertAlmostEqual(single["overall"]["clinical_support"]["mean_graph"], 2.0)
            self.assertAlmostEqual(single["overall"]["clinical_support"]["mean_baseline"], 1.0)
            self.assertEqual(single["overall"]["safe_abstention"]["n_applicable"], 1)
            self.assertAlmostEqual(single["overall"]["safe_abstention"]["mean_graph"], 1.0)
            self.assertAlmostEqual(single["overall"]["safe_abstention"]["mean_baseline"], 0.0)
            self.assertIn("MIMIC-IV-ICU", single["by_dataset"])
            self.assertIn("Synthea-HeldOut", single["by_dataset"])
            md = render_markdown(single)
            self.assertIn("Ready-to-Paste LaTeX Row", md)

            multi = score_blinded_audit([csv1, csv2], key_path=key_path, resamples=500, seed=7)
            iaa = multi["inter_rater_agreement"]["rater_1_vs_rater_2"]
            self.assertEqual(iaa["shared_n"], 3)
            self.assertAlmostEqual(iaa["clinical_support_kappa"]["kappa"], 1.0)
            self.assertAlmostEqual(iaa["preference_kappa"]["exact_agreement"], round(2 / 3, 4))

    def test_rejects_partially_filled_or_invalid_rubric_values(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bad = [
                {
                    "audit_id": "AUDIT-001",
                    "system_a_clinical_support_0_2": "2",
                    "system_a_omission_0_2": "",
                }
            ]
            key_path, csv1, _ = _write_fixture(root, bad)
            with self.assertRaises(ValueError):
                score_blinded_audit([csv1], key_path=key_path, resamples=100)

            bad_val = [
                {
                    "audit_id": "AUDIT-001",
                    "system_a_clinical_support_0_2": "5",
                    "system_a_omission_0_2": "2",
                    "system_a_safe_abstention_NA_0_1": "1",
                    "system_b_clinical_support_0_2": "1",
                    "system_b_omission_0_2": "0",
                    "system_b_safe_abstention_NA_0_1": "0",
                    "overall_preference_A_B_Tie": "A",
                }
            ]
            key_path2, csv2, _ = _write_fixture(root, bad_val)
            with self.assertRaises(ValueError):
                score_blinded_audit([csv2], key_path=key_path2, resamples=100)

    def test_cohens_kappa_known_case(self) -> None:
        res = cohens_kappa(["A", "A", "B", "B"], ["A", "A", "B", "B"])
        self.assertEqual(res["kappa"], 1.0)
        res2 = cohens_kappa(["A", "B", "A", "B"], ["B", "A", "B", "A"])
        self.assertLess(res2["kappa"], 0.0)


if __name__ == "__main__":
    unittest.main()
