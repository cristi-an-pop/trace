import json
import unittest

from data_eda.splits import assert_dev_only
from retrieval.dev_query_dataset import build_dev_query_dataset
from retrieval.eval_benchmark import build_benchmark, summarize_benchmark


class EvalBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev_bench = build_benchmark(split="development")
        cls.summary = summarize_benchmark(cls.dev_bench)

    def test_dev_benchmark_reproducible_and_no_eval_leakage(self):
        self.assertEqual(self.dev_bench["patient_count"], 80)
        self.assertEqual(self.dev_bench["task_count"], 400)
        pids = {t["patient_id"] for t in self.dev_bench["tasks"]}
        self.assertEqual(len(pids), 80)
        assert_dev_only(pids)

        bench_again = build_benchmark(split="development")
        self.assertEqual(self.dev_bench["tasks"], bench_again["tasks"])

    def test_all_categories_subtypes_and_zero_template_overlap(self):
        subtypes = self.summary["subtypes"]
        expected_subtypes = {
            "collision_extremes",
            "lab_extremes",
            "synonym_med_and_allergy",
            "negative_med_and_allergy",
            "condition_episode_join",
            "open_clinical_summary",
            "unindexed_billing_claim",
            "v2_rare_clinical",
        }
        self.assertTrue(expected_subtypes <= set(subtypes.keys()), subtypes)
        self.assertEqual(self.summary["empty_direct_count"], 0)
        self.assertEqual(self.summary["empty_scope_count"], 0)

        dev_train_questions = {ex["question"] for ex in build_dev_query_dataset()}
        bench_questions = {t["question"] for t in self.dev_bench["tasks"]}
        self.assertEqual(dev_train_questions & bench_questions, set())

    def test_negative_drugs_absent_and_synonyms_distinct_from_raw(self):
        path_map = {p["patient_id"]: p["path"] for p in self.dev_bench["patients"]}
        raw_cache = {}
        for t in self.dev_bench["tasks"]:
            if t["subtype"] == "negative_med_and_allergy":
                pid = t["patient_id"]
                if pid not in raw_cache:
                    from pathlib import Path
                    raw_cache[pid] = Path(path_map[pid]).read_text(encoding="utf-8").lower()
                raw = raw_cache[pid]
                self.assertNotIn(t["expected_facts"]["drug_query_term"].lower(), raw)
                self.assertNotIn(t["expected_facts"]["drug_query_alias"].lower(), raw)
            elif t["subtype"] == "synonym_med_and_allergy":
                syn = t["expected_facts"]["drug_query_term"]
                base = t["expected_facts"]["base_drug"]
                self.assertIn(syn, t["question"])
                self.assertNotIn(base.lower(), t["question"].lower())


if __name__ == "__main__":
    unittest.main()
