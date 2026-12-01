import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from data_eda.splits import assert_dev_only, get_split_ids, get_split_patients
from retrieval.dev_query_dataset import (
    QUERY_FAMILIES,
    RESOURCE_TYPES,
    build_dev_query_dataset,
    build_paraphrase_and_ambiguity_probes,
)
from retrieval.router import QueryRouter


def _synthetic_dataset(n_patients=10):
    rng = np.random.default_rng(7)
    queries, embs, fams, res_lists, groups = [], [], [], [], []
    templates = {
        "temporal_lab_trend": ("earliest and latest creatinine observation trend delta", ["Observation", "Encounter"]),
        "medication_allergy_check": ("active medication request and allergy intolerance check", ["MedicationRequest", "AllergyIntolerance"]),
        "condition_episode_join": ("condition encounter procedure imaging device careplan join", ["Condition", "Encounter", "Procedure"]),
        "open_clinical_summary": ("comprehensive patient clinical summary problems meds labs", ["Patient", "Condition", "MedicationRequest", "Observation"]),
        "unindexed_option_a": ("insurance claim explanationofbenefit billing provenance totals", ["Patient"]),
    }
    base_vecs = np.eye(len(QUERY_FAMILIES), 16)
    for p in range(n_patients):
        pid = f"p{p}"
        for fam_idx, fam in enumerate(QUERY_FAMILIES):
            q_base, base_res = templates[fam]
            for j in range(3):
                queries.append(f"{q_base} variant {j} patient {p}")
                vec = base_vecs[fam_idx] + rng.normal(0, 0.05, size=16)
                embs.append(vec)
                fams.append([fam])
                # Ensure all 17 resource types appear across synthetic positives
                extra = [RESOURCE_TYPES[(p * 4 + fam_idx + j) % len(RESOURCE_TYPES)]]
                res_lists.append(sorted(set(base_res + extra)))
                groups.append(pid)
        # Include synthetic multi-intent examples
        queries.append(f"earliest and latest creatinine trend plus allergy check and billing claim {p}")
        embs.append((base_vecs[0] + base_vecs[1] + base_vecs[4]) + rng.normal(0, 0.03, size=16))
        fams.append(["temporal_lab_trend", "medication_allergy_check", "unindexed_option_a"])
        res_lists.append(["Observation", "AllergyIntolerance", "MedicationRequest", "Patient"])
        groups.append(pid)
    return queries, np.vstack(embs), fams, res_lists, groups


class RouterTests(unittest.TestCase):
    def test_assert_dev_only_blocks_evaluation_and_unknown_patients(self):
        dev = get_split_patients("development")
        ev = get_split_patients("evaluation")
        self.assertEqual(len(dev), 80)
        self.assertEqual(len(ev), 32)
        dev_ids = get_split_ids("development")
        eval_ids = get_split_ids("evaluation")
        self.assertFalse(dev_ids & eval_ids)
        assert_dev_only(list(dev_ids)[:5])
        with self.assertRaises(ValueError):
            assert_dev_only([])
        with self.assertRaisesRegex(ValueError, "leakage"):
            assert_dev_only([next(iter(eval_ids))])
        with self.assertRaises(ValueError):
            assert_dev_only(["unknown-patient-id"])

    def test_dev_dataset_is_dev_only_balanced_and_covers_all_17_types(self):
        examples = build_dev_query_dataset(seed=42, include_reviewed=True)
        dev_ids = get_split_ids("development")
        eval_ids = get_split_ids("evaluation")
        ex_pids = {ex["patient_id"] for ex in examples}
        self.assertEqual(ex_pids, dev_ids)
        self.assertFalse(ex_pids & eval_ids)
        fam_counts = {
            f: sum(1 for ex in examples if f in (ex.get("query_families") or [ex["query_family"]]))
            for f in QUERY_FAMILIES
        }
        for fam, count in fam_counts.items():
            self.assertGreaterEqual(count, 240, fam)
        type_counts = {rt: sum(1 for ex in examples if rt in ex["target_resource_types"]) for rt in RESOURCE_TYPES}
        for rt, count in type_counts.items():
            self.assertGreaterEqual(count, 10, f"Low dev support for {rt}: {count}")
        probes = build_paraphrase_and_ambiguity_probes()
        self.assertEqual(len(probes["paraphrases"]), 30)
        self.assertGreaterEqual(len(probes["multi_intent"]), 6)
        self.assertGreaterEqual(len(probes["ambiguous"]), 8)

    def test_router_fit_predict_parity_and_sub_5ms_latency(self):
        queries, embs, fams, res_lists, _ = _synthetic_dataset()
        router = QueryRouter(feature_mode="hybrid")
        router.fit(queries, embs, fams, res_lists)

        X = router._build_features(queries[:6], embs[:6], fit=False)
        sklearn_fam_probs = router.family_clf.predict_proba(X)
        sklearn_res_probs = router.resource_clf.predict_proba(X)

        for i in range(6):
            pred = router.predict(queries[i], embs[i])
            self.assertLess(pred["inference_ms"], 5.0)
            for f_idx, fam in enumerate(QUERY_FAMILIES):
                self.assertAlmostEqual(pred["family_probabilities"][fam], float(sklearn_fam_probs[i, f_idx]), places=5)
            for r_idx, rt in enumerate(RESOURCE_TYPES):
                self.assertAlmostEqual(pred["resource_probabilities"][rt], float(sklearn_res_probs[i, r_idx]), places=5)

        times = sorted(router.predict(queries[i % len(queries)], embs[i % len(queries)])["inference_ms"] for i in range(100))
        self.assertLess(times[95], 5.0)

    def test_router_multilabel_and_billing_class(self):
        queries, embs, fams, res_lists, _ = _synthetic_dataset()
        router = QueryRouter(feature_mode="hybrid", multi_family_threshold=0.40)
        router.fit(queries, embs, fams, res_lists)

        multi_idx = next(i for i, flist in enumerate(fams) if len(flist) > 1)
        mpred = router.predict(queries[multi_idx], embs[multi_idx])
        self.assertTrue(mpred["is_multi_intent"])
        self.assertGreaterEqual(len(mpred["predicted_families"]), 2)
        self.assertIn("unindexed_option_a", mpred["predicted_families"])

        bill_idx = next(i for i, flist in enumerate(fams) if flist == ["unindexed_option_a"])
        bpred = router.predict(queries[bill_idx], embs[bill_idx])
        self.assertEqual(bpred["query_family"], "unindexed_option_a")

        # Confident unindexed_option_a must not fall back for empty clinical resource mask.
        billing_router = QueryRouter(family_threshold=0.10, multi_family_threshold=0.90, resource_threshold=0.999999)
        billing_router.fit(queries, embs, fams, res_lists)
        bpred2 = billing_router.predict(queries[bill_idx], embs[bill_idx])
        self.assertEqual(bpred2["query_family"], "unindexed_option_a")
        self.assertFalse(bpred2["fallback_to_hybrid"])
        self.assertIsNone(bpred2["fallback_reason"])

    def test_router_confidence_fallback_gating(self):
        queries, embs, fams, res_lists, _ = _synthetic_dataset()
        low_fam_router = QueryRouter(family_threshold=0.9999, resource_threshold=0.40)
        low_fam_router.fit(queries, embs, fams, res_lists)
        pred = low_fam_router.predict(queries[0], embs[0])
        self.assertTrue(pred["fallback_to_hybrid"])
        self.assertEqual(pred["fallback_reason"], "low_family_confidence")
        self.assertEqual(pred["effective_resource_types"], list(RESOURCE_TYPES))

        empty_mask_router = QueryRouter(family_threshold=0.10, resource_threshold=0.999999)
        empty_mask_router.fit(queries, embs, fams, res_lists)
        pred2 = empty_mask_router.predict(queries[0], embs[0])
        self.assertTrue(pred2["fallback_to_hybrid"])
        self.assertEqual(pred2["fallback_reason"], "empty_resource_mask")
        self.assertEqual(pred2["effective_resource_types"], list(RESOURCE_TYPES))

    def test_router_save_load_and_tamper_detection(self):
        queries, embs, fams, res_lists, _ = _synthetic_dataset()
        router = QueryRouter(feature_mode="hybrid")
        router.fit(queries, embs, fams, res_lists)
        expected = router.predict(queries[1], embs[1])
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "router.joblib"
            receipt = router.save(model_path, metadata={"note": "test"})
            self.assertTrue(Path(receipt["artifact_path"]).exists())
            reloaded = QueryRouter.load(model_path)
            actual = reloaded.predict(queries[1], embs[1])
            self.assertEqual(actual["query_family"], expected["query_family"])
            self.assertEqual(actual["predicted_families"], expected["predicted_families"])
            self.assertEqual(actual["predicted_resource_types"], expected["predicted_resource_types"])
            self.assertAlmostEqual(actual["family_confidence"], expected["family_confidence"], places=7)

            # Tamper artifact bytes -> SHA-256 check must reject
            data = model_path.read_bytes()
            model_path.write_bytes(data[:-1] + (b"\x00" if data[-1:] != b"\x00" else b"\x01"))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                QueryRouter.load(model_path)

    def test_patient_disjoint_cv_has_zero_patient_overlap(self):
        queries, embs, fams, res_lists, groups = _synthetic_dataset(n_patients=10)
        primary_fams = [fl[0] for fl in fams]
        sgkf = StratifiedGroupKFold(n_splits=5)
        for tr_idx, va_idx in sgkf.split(queries, primary_fams, groups=groups):
            tr_groups = {groups[i] for i in tr_idx}
            va_groups = {groups[i] for i in va_idx}
            self.assertFalse(tr_groups & va_groups)


if __name__ == "__main__":
    unittest.main()
