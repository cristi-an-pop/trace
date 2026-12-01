import json
import unittest
from pathlib import Path

from data_eda.evidence import Snapshot
from data_eda.normalize import project, render_units
from data_eda.splits import get_split_patients
from retrieval.fhir_tools import (
    build_completeness_certificate,
    discover_patient_codes,
    filter_resources,
    hybrid_search,
    join_references,
    query_unindexed_resources,
    safety_context,
    temporal_extremes,
)
from retrieval.retrieval import BM25


class FhirToolsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stanley_case = json.loads(Path("data_eda/config/cases/stanley.json").read_text())
        cls.stanley_snap = Snapshot(cls.stanley_case["source_path"], cls.stanley_case["source_sha256"])
        cls.stanley_proj = project(cls.stanley_snap, schema="v2")

        cls.gregoria_case = json.loads(Path("data_eda/config/cases/gregoria.json").read_text())
        cls.gregoria_snap = Snapshot(cls.gregoria_case["source_path"], cls.gregoria_case["source_sha256"])
        cls.gregoria_proj = project(cls.gregoria_snap, schema="v2")

        dev = get_split_patients("development")
        indira_row = next(p for p in dev if "Indira327" in p["path"])
        cls.indira_snap = Snapshot(indira_row["path"], indira_row["sha256"])
        cls.indira_proj = project(cls.indira_snap, schema="v2")

    def test_safety_context_demographics_and_allergies(self):
        stanley_safety = safety_context(self.stanley_proj, self.stanley_snap)
        self.assertEqual(stanley_safety["allergy_count"], 0)
        self.assertEqual(stanley_safety["raw_allergy_count"], 0)
        self.assertIn("[SAFETY CONTEXT]", stanley_safety["banner_text"])
        self.assertIn("0/0 AllergyIntolerance", stanley_safety["banner_text"])
        self.assertEqual(len(stanley_safety["patient_entries"]), 1)

        indira_safety = safety_context(self.indira_proj, self.indira_snap)
        self.assertGreater(indira_safety["allergy_count"], 0)
        self.assertEqual(indira_safety["allergy_count"], indira_safety["raw_allergy_count"])
        self.assertEqual(set(indira_safety["patient_entries"] + indira_safety["allergy_entries"]), set(indira_safety["entries"]))

    def test_discover_patient_codes_paracetamol_to_acetaminophen(self):
        # Zero hardcoded synonym dict: planner expanded terms match Gregoria's Acetaminophen entries.
        res = discover_patient_codes(
            self.gregoria_proj,
            ["paracetamol", "acetaminophen", "APAP"],
            resource_types=["MedicationRequest", "Medication", "MedicationAdministration"],
        )
        self.assertIn(4, res["matched_entries"])
        self.assertIn(248, res["matched_entries"])
        self.assertTrue(any("Acetaminophen" in m["display"] for m in res["matches"]))
        self.assertGreater(len(res["matched_codes"]), 0)

    def test_filter_resources_and_join_references(self):
        active_orders = filter_resources(self.stanley_proj, resource_types=["MedicationRequest"], status="active")
        self.assertEqual(active_orders["scanned_total"], 7)
        self.assertEqual(active_orders["matched_total"], 1)
        self.assertEqual(active_orders["entries"], [577])

        med_ref_join = join_references(self.stanley_proj, self.stanley_snap, seed_entries=[461], directions=("outgoing",))
        self.assertIn(460, med_ref_join["joined_entries"])

        obs_enc_join = join_references(self.stanley_proj, self.stanley_snap, seed_entries=[559], directions=("outgoing",))
        self.assertIn(556, obs_enc_join["joined_entries"])

        darin_case = json.loads(Path("retrieval/tests/fixtures/darin-source.json").read_text())
        darin_snap = Snapshot(darin_case["source_path"], darin_case["source_sha256"])
        darin_proj = project(darin_snap, schema="v2")
        darin_join = join_references(darin_proj, darin_snap, seed_entries=[730], directions=("outgoing",))
        self.assertEqual(set(darin_join["joined_entries"]), {359, 718, 729})

    def test_temporal_extremes_and_collision_flagging(self):
        ext = temporal_extremes(self.stanley_proj, self.stanley_snap, code="38483-4")
        self.assertEqual(len(ext["series"]), 1)
        s = ext["series"][0]
        self.assertEqual(s["count"], 12)
        self.assertEqual(s["earliest"]["id"], "e53")
        self.assertEqual(s["earliest"]["value"], "1.27")
        self.assertEqual(s["latest"]["id"], "e559")
        self.assertEqual(s["latest"]["value"], "2.6491")
        self.assertEqual(s["delta"], "1.3791")
        self.assertEqual(s["delta_status"], "computed")
        self.assertEqual(len(s["collisions"]), 1)
        self.assertEqual(s["collisions"][0]["evidence_ids"], ["e169", "e192"])
        self.assertEqual(set(s["collisions"][0]["values"]), {"2.5828", "1.33"})
        self.assertEqual({53, 169, 192, 559}, set(ext["endpoint_and_collision_entries"]))

        # Endpoint collision refuses arbitrary subtraction.
        subset = [e for e in s["entries"] if e >= 169]
        colliding_ext = temporal_extremes(self.stanley_proj, self.stanley_snap, entries=subset, code="38483-4")
        self.assertEqual(colliding_ext["series"][0]["delta_status"], "insufficient_endpoint_collision")
        self.assertIsNone(colliding_ext["series"][0]["delta"])

    def test_temporal_extremes_deduplicates_repeated_entries(self):
        base = temporal_extremes(self.stanley_proj, self.stanley_snap, code="38483-4")
        raw_entries = base["series"][0]["entries"]
        duplicated = raw_entries + raw_entries
        deduped = temporal_extremes(self.stanley_proj, self.stanley_snap, entries=duplicated, code="38483-4")
        self.assertEqual(len(deduped["series"]), 1)
        s = deduped["series"][0]
        self.assertEqual(s["count"], 12)
        self.assertEqual(s["delta_status"], "computed")
        self.assertEqual(s["delta"], "1.3791")

    def test_query_unindexed_resources_claims_and_absent_type(self):
        claims = query_unindexed_resources(self.stanley_snap, ["Claim"], max_entries=10)
        self.assertEqual(claims["raw_counts_by_type"], {"Claim": 31})
        self.assertEqual(claims["matched_total"], 31)
        self.assertEqual(claims["returned_count"], 10)
        self.assertTrue(claims["truncated"])
        self.assertEqual(len(claims["units"]), 10)
        self.assertEqual(claims["units"][0]["fields"]["resourceType"], "Claim")

        absent = query_unindexed_resources(self.stanley_snap, ["FamilyMemberHistory"])
        self.assertEqual(absent["raw_counts_by_type"], {"FamilyMemberHistory": 0})
        self.assertEqual(absent["matched_total"], 0)
        self.assertEqual(absent["entries"], [])

    def test_hybrid_search_and_completeness_certificate(self):
        units = self.stanley_proj["units"]
        state = {
            "projection_v2": self.stanley_proj,
            "fragments_v2": [{"entry_index": u["entry_index"]} for u in units],
            "bm25_v2": BM25([render_units([u]) for u in units]),
        }
        hs = hybrid_search(state, "creatinine 38483-4", resource_types=["Observation"], top_k=15)
        self.assertFalse(hs["used_dense"])
        self.assertGreater(len(hs["entries"]), 0)

        safety = safety_context(self.stanley_proj, self.stanley_snap)
        flt = filter_resources(self.stanley_proj, resource_types=["MedicationRequest"], status="active")
        ext = temporal_extremes(self.stanley_proj, self.stanley_snap, code="38483-4")
        cert = build_completeness_certificate([flt, ext], self.stanley_proj, [53, 559, 577], safety)
        self.assertIn("[COMPLETENESS CERTIFICATE]", cert["certificate_text"])
        self.assertIn("scanned 7 -> 1 matched", cert["certificate_text"])
        self.assertIn("SAME-TIME COLLISION retained", cert["certificate_text"])
        self.assertGreater(cert["omitted_matched_count"], 0)

    def test_recent_first_sorting_filter_and_unindexed_claims(self):
        all_claims = query_unindexed_resources(self.stanley_snap, ["Claim"], max_entries=100)
        top5 = query_unindexed_resources(self.stanley_snap, ["Claim"], max_entries=5)
        self.assertEqual(top5["entries"], all_claims["entries"][:5])
        dates = [u["fields"].get("created") or u["fields"].get("billablePeriod", {}).get("start", "") for u in top5["units"]]
        self.assertGreater(dates[0], dates[-1])

        meds = filter_resources(self.stanley_proj, resource_types=["MedicationRequest"])
        self.assertEqual(meds["entries"][0], 577)  # Stanley's active MedicationRequest comes first
        conds = filter_resources(self.stanley_proj, resource_types=["Condition"])
        # Active conditions precede resolved ones and sort newest-first within status
        statuses = [
            next(u["fields"]["clinicalStatus"]["coding"][0]["code"] for u in self.stanley_proj["units"] if u["entry_index"] == idx)
            for idx in conds["entries"]
        ]
        resolved_seen = False
        for st in statuses:
            if st != "active":
                resolved_seen = True
            elif resolved_seen:
                self.fail(f"Active condition appeared after non-active condition: {statuses}")

    def test_discover_patient_codes_word_boundary_prevents_substring_false_positives(self):
        synth_proj = {
            "units": [
                {
                    "id": "e0",
                    "entry_index": 0,
                    "fields": {
                        "resourceType": "MedicationRequest",
                        "medicationCodeableConcept": {
                            "text": "sodium fluoride 0.25 MG",
                            "coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": "111", "display": "sodium fluoride 0.25 MG"}],
                        },
                    },
                },
                {
                    "id": "e1",
                    "entry_index": 1,
                    "fields": {
                        "resourceType": "Medication",
                        "code": {
                            "text": "placebo control tablet",
                            "coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": "222", "display": "placebo control tablet"}],
                        },
                    },
                },
            ]
        }
        false_hits = discover_patient_codes(synth_proj, ["flu", "ace"])
        self.assertEqual(false_hits["matched_entries"], [])
        self.assertEqual(false_hits["matched_codes"], [])

        exact_phrase = discover_patient_codes(synth_proj, ["sodium fluoride"])
        self.assertEqual(exact_phrase["matched_entries"], [0])

    def test_temporal_extremes_deduplicates_identical_value_ties(self):
        synth_proj = {
            "units": [
                {
                    "id": "e10",
                    "entry_index": 10,
                    "fields": {
                        "resourceType": "Observation",
                        "status": "final",
                        "code": {"coding": [{"system": "http://loinc.org", "code": "6598-7", "display": "Troponin T"}]},
                        "effectiveDateTime": "2024-01-10T08:00:00+00:00",
                        "valueQuantity": {"value": 0.04, "system": "http://unitsofmeasure.org", "code": "ng/mL"},
                    },
                },
                {
                    "id": "e11",
                    "entry_index": 11,
                    "fields": {
                        "resourceType": "Observation",
                        "status": "final",
                        "code": {"coding": [{"system": "http://loinc.org", "code": "6598-7", "display": "Troponin T"}]},
                        "effectiveDateTime": "2024-01-10T08:00:00+00:00",
                        "valueQuantity": {"value": 0.04, "system": "http://unitsofmeasure.org", "code": "ng/mL"},
                    },
                },
                {
                    "id": "e12",
                    "entry_index": 12,
                    "fields": {
                        "resourceType": "Observation",
                        "status": "final",
                        "code": {"coding": [{"system": "http://loinc.org", "code": "6598-7", "display": "Troponin T"}]},
                        "effectiveDateTime": "2024-02-10T08:00:00+00:00",
                        "valueQuantity": {"value": 0.09, "system": "http://unitsofmeasure.org", "code": "ng/mL"},
                    },
                },
            ]
        }
        ext = temporal_extremes(synth_proj, code="6598-7")
        self.assertEqual(len(ext["series"]), 1)
        s = ext["series"][0]
        self.assertEqual(s["count"], 2)
        self.assertEqual(s["delta_status"], "computed")
        self.assertEqual(s["delta"], "0.05")
        self.assertEqual(ext["total_collisions"], 0)

    def test_temporal_extremes_and_discover_flattens_bp_components(self):
        bp_ext = temporal_extremes(self.stanley_proj, self.stanley_snap, code="85354-9")
        codes = {s["code"]: s for s in bp_ext["series"]}
        self.assertIn("8480-6", codes)
        self.assertIn("8462-4", codes)
        self.assertEqual(codes["8480-6"]["count"], 6)
        self.assertEqual(codes["8480-6"]["delta"], "5")
        self.assertEqual(codes["8462-4"]["count"], 6)
        self.assertEqual(codes["8462-4"]["delta"], "-3")
        self.assertEqual(codes["8480-6"]["delta_status"], "computed")
        self.assertEqual(codes["8480-6"]["unit_code"], "mm[Hg]")

        sys_only = temporal_extremes(self.stanley_proj, self.stanley_snap, code="8480-6")
        self.assertEqual(len(sys_only["series"]), 1)
        self.assertEqual(sys_only["series"][0]["code"], "8480-6")

        disc = discover_patient_codes(self.stanley_proj, ["systolic"], resource_types=["Observation"])
        self.assertIn("8480-6", disc["matched_codes"])


if __name__ == "__main__":
    unittest.main()
