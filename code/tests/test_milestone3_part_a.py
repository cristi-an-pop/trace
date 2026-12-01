import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from answer_demo.agent import ContextRouterAgent
from answer_demo.generation import check_answer, read_json
from answer_demo.planner import parse_planner_output
from answer_demo.verifier import check_tier3_entailment, verify_answer
from data_eda.evidence import Snapshot
from data_eda.mimic_fhir import build_mimic_patient_bundles
from data_eda.normalize import project
from retrieval.fhir_graph import PatientTemporalGraph
from retrieval.graph_dsl import GraphOp, execute_graph_plan
from retrieval.stratified_packer import pack_stratified_subgraph


class _WordTokenizer:
    def encode(self, text, add_special_tokens=False, truncation=False, verbose=False):
        return (text or "").split()


def _write_bundle(tmp_dir: str, entries: list[dict], name: str = "m3_bundle.json") -> tuple[Path, Snapshot]:
    bundle = {"resourceType": "Bundle", "type": "collection", "entry": entries}
    raw = json.dumps(bundle, indent=2).encode("utf-8")
    p = Path(tmp_dir) / name
    p.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    return p, Snapshot(str(p), sha)


def _mock_llm_resp(content_obj, model="global.openai.gpt-6-luna"):
    return {
        "model": model,
        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(content_obj)}}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165},
    }


class _StubNLIVerifier:
    """Fast deterministic NLI stub for unit-testing Tier-3 -> 1-shot repair integration without loading GPU weights."""

    model_name = "stub-nli-v1"

    def score_pairs(self, pairs, batch_size=16):
        out = []
        for premise, hyp in pairs:
            h_low = hyp.lower()
            if "never" in h_low and "active" in premise.lower():
                out.append({"entailment": 0.02, "neutral": 0.03, "contradiction": 0.95, "label": "contradiction"})
            elif "caused" in h_low and "caused" not in premise.lower():
                out.append({"entailment": 0.05, "neutral": 0.90, "contradiction": 0.05, "label": "neutral"})
            else:
                out.append({"entailment": 0.94, "neutral": 0.04, "contradiction": 0.02, "label": "entailment"})
        return out


class Milestone3PartATests(unittest.TestCase):
    def test_planner_parses_graph_ops_and_rejects_invalid_op(self):
        raw_ok = json.dumps({
            "expanded_terms": ["paracetamol", "acetaminophen"],
            "graph_ops": [
                {"op": "CONCEPT_FILTER", "params": {"resource_types": ["AllergyIntolerance"], "terms": None}, "weight": 0.25},
                {"op": "CONCEPT_FILTER", "params": {"resource_types": ["MedicationRequest"], "terms": ["paracetamol"]}, "weight": 0.50},
                {"op": "HYBRID_SEARCH", "params": {"query": "paracetamol", "top_k": 10}, "weight": 0.25},
            ],
            "needs_hybrid_fallback": False,
            "rationale": "Check allergies and paracetamol/acetaminophen orders.",
        })
        parsed = parse_planner_output(raw_ok)
        self.assertEqual(parsed["plan_mode"], "graph_dsl")
        self.assertEqual(len(parsed["graph_ops"]), 3)
        self.assertEqual(parsed["graph_ops"][0]["op"], "CONCEPT_FILTER")

        raw_bad = json.dumps({
            "expanded_terms": [],
            "graph_ops": [{"op": "DROP_TABLE", "params": {}}],
            "needs_hybrid_fallback": False,
            "rationale": "invalid op",
        })
        with self.assertRaises(ValueError):
            parse_planner_output(raw_bad)

    def test_cert_n_provenance_verification_and_scoped_counts(self):
        entries = [
            {"resource": {"resourceType": "Patient", "id": "p1", "name": [{"family": "Ionescu"}]}},
            {
                "resource": {
                    "resourceType": "MedicationRequest",
                    "id": "m1",
                    "status": "active",
                    "medicationCodeableConcept": {"text": "Lisinopril 10 MG Oral Tablet"},
                    "authoredOn": "2025-02-10",
                }
            },
            {
                "resource": {
                    "resourceType": "Claim",
                    "id": "cl-1",
                    "status": "active",
                    "created": "2025-02-10",
                }
            },
            {
                "resource": {
                    "resourceType": "Claim",
                    "id": "cl-2",
                    "status": "active",
                    "created": "2025-03-10",
                }
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            _, snap = _write_bundle(tmp, entries)
            proj = project(snap, schema="v2")
            graph = PatientTemporalGraph(snap, proj)
            ops = [
                GraphOp(op="CONCEPT_FILTER", params={"resource_types": ["MedicationRequest"], "terms": ["vancomycin"]}),
                GraphOp(op="UNINDEXED_SCAN", params={"resource_types": ["Claim"], "limit": 10}),
            ]
            op_res = execute_graph_plan(ops, graph)
            packed = pack_stratified_subgraph(op_res, graph, _WordTokenizer(), budget=2048)
            cert = packed["certificate"]
            admitted = [graph.nodes[i].to_unit() for i in packed["entries"]]

            # 1) Valid #cert_1 VERIFIED_ABSENCE + #cert_2 COMPLETE count citation passes Tier-1 & Tier-2
            good_ans = json.dumps({
                "claims": [
                    {
                        "text": "Vancomycin has 0 matching prescriptions across 1 scanned MedicationRequest record.",
                        "citations": [{"id": "#cert_1", "fields": ["VERIFIED_ABSENCE", "matched_count", "scanned_count"]}],
                    },
                    {
                        "text": "The raw FHIR bundle contains 2 Claim billing records.",
                        "citations": [{"id": "#cert_2", "fields": ["COMPLETE", "raw_counts_by_type"]}],
                    },
                ],
                "gaps": [],
            })
            checked = check_answer(good_ans, snap, admitted, certificate=cert)
            self.assertTrue(checked["citation_integrity"])
            v_ok = verify_answer(good_ans, snap, admitted, certificate=cert)
            self.assertTrue(v_ok["all_passed"], v_ok)

            # 2) Fabricated #cert_99 fails Tier-1
            bad_id = json.dumps({
                "claims": [{"text": "No vancomycin.", "citations": [{"id": "#cert_99", "fields": ["VERIFIED_ABSENCE"]}]}],
                "gaps": [],
            })
            self.assertFalse(verify_answer(bad_id, snap, admitted, certificate=cert)["tier1_passed"])

            # 3) Mismatched status (claiming VERIFIED_ABSENCE on #cert_2 which is COMPLETE) fails Tier-1
            bad_status = json.dumps({
                "claims": [{"text": "No claims.", "citations": [{"id": "#cert_2", "fields": ["VERIFIED_ABSENCE"]}]}],
                "gaps": [],
            })
            self.assertFalse(verify_answer(bad_status, snap, admitted, certificate=cert)["tier1_passed"])

            # 4) Hallucinated number (99) citing #cert_1 fails Tier-2
            bad_count = json.dumps({
                "claims": [{"text": "There were 99 vancomycin orders.", "citations": [{"id": "#cert_1", "fields": ["VERIFIED_ABSENCE"]}]}],
                "gaps": [],
            })
            v_bad_num = verify_answer(bad_count, snap, admitted, certificate=cert)
            self.assertTrue(v_bad_num["tier1_passed"])
            self.assertFalse(v_bad_num["tier2_passed"])

    def test_agent_graph_dsl_high_conf_shortcut_and_tier3_nli_repair_loop(self):
        entries = [
            {"resource": {"resourceType": "Patient", "id": "p1", "name": [{"family": "Popescu"}], "gender": "female"}},
            {
                "resource": {
                    "resourceType": "Condition",
                    "id": "c1",
                    "clinicalStatus": {"coding": [{"code": "active"}]},
                    "code": {"text": "Type 2 diabetes mellitus"},
                    "onsetDateTime": "2023-06-15",
                }
            },
            {
                "resource": {
                    "resourceType": "MedicationRequest",
                    "id": "m1",
                    "status": "active",
                    "medicationCodeableConcept": {"text": "Metformin 500 MG Oral Tablet"},
                    "authoredOn": "2023-06-15",
                }
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            bpath, snap = _write_bundle(tmp, entries)
            proj = project(snap, schema="v2")
            state = {
                "case": {"patient_id": "p1", "source_path": str(bpath), "source_sha256": snap.sha256},
                "snapshot": snap,
                "projection_v2": proj,
                "unit_tokens": {},
                "_precomputed_query_vector": None,
                "_precomputed_router_prediction": {
                    "query_family": "open_clinical_summary",
                    "predicted_families": ["open_clinical_summary"],
                    "is_multi_intent": False,
                    "family_confidence": 0.99,
                    "predicted_resource_types": ["Condition", "MedicationRequest", "Patient"],
                    "effective_resource_types": ["Condition", "MedicationRequest", "Patient"],
                    "fallback_to_hybrid": False,
                },
            }

            calls = []

            def repair_caller(req, call_id, provider_config=None):
                calls.append(call_id)
                if call_id.endswith("-sum"):
                    # Draft 1 passes Tier-1 & Tier-2, but fabricates causality ("Metformin caused Type 2 diabetes") -> caught by Tier-3 NLI!
                    return _mock_llm_resp({
                        "claims": [{
                            "text": "Metformin caused Type 2 diabetes mellitus on 2023-06-15.",
                            "citations": [
                                {"id": "e1", "fields": ["code/text", "onsetDateTime"]},
                                {"id": "e2", "fields": ["medicationCodeableConcept/text", "authoredOn"]},
                            ],
                        }],
                        "gaps": [],
                    })
                # Repair 1 fixes the unsupported causality claim!
                return _mock_llm_resp({
                    "claims": [{
                        "text": "Type 2 diabetes mellitus was active on 2023-06-15 and Metformin 500 MG Oral Tablet was ordered on 2023-06-15.",
                        "citations": [
                            {"id": "e1", "fields": ["code/text", "onsetDateTime"]},
                            {"id": "e2", "fields": ["medicationCodeableConcept/text", "authoredOn"]},
                        ],
                    }],
                    "gaps": [],
                })

            agent = ContextRouterAgent(
                budget_tokenizer=_WordTokenizer(),
                generation_config=read_json("answer_demo/config/generation.json"),
                provider_config={"backend": "portkey", "api_key": "test"},
                llm_caller=repair_caller,
                nli_verifier=_StubNLIVerifier(),
            )
            res = agent.run(
                state,
                "Summarize active conditions and medications.",
                budget=4096,
                call_id="m3-nli",
                planner_shortcut_confidence=0.95,
                enable_tier3_nli=True,
            )

            # High confidence (0.99 >= 0.95) skipped Planner LLM ($0 planning), then Tier-3 caught causality & 1-shot repair succeeded!
            self.assertEqual(calls, ["icr-m3-nli-sum", "icr-m3-nli-repair"])
            self.assertTrue(res["plan"]["shortcut_used"])
            self.assertTrue(res["verification"]["initial"]["tier1_passed"])
            self.assertTrue(res["verification"]["initial"]["tier2_passed"])
            self.assertFalse(res["verification"]["initial"]["tier3_passed"])
            self.assertEqual(res["verification"]["repair_attempts"], 1)
            self.assertTrue(res["verification"]["final"]["tier3_passed"])
            self.assertEqual(res["status"], "passed_integrity")

    def test_mimic_ndjson_bundle_grouping_and_pointer_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_fhir = Path(tmp) / "raw" / "fhir"
            raw_fhir.mkdir(parents=True)
            bundles_dir = Path(tmp) / "bundles"

            def _write_gz(fname, objs):
                with gzip.open(raw_fhir / fname, "wt", encoding="utf-8") as fh:
                    for o in objs:
                        fh.write(json.dumps(o) + "\n")

            _write_gz("MimicPatient.ndjson.gz", [{"resourceType": "Patient", "id": "mimic-p1", "gender": "male"}])
            _write_gz("MimicMedication.ndjson.gz", [
                {"resourceType": "Medication", "id": "med-vanc", "code": {"coding": [{"system": "http://hl7.org/fhir/sid/ndc", "code": "0409-6533-01", "display": "Vancomycin"}]}},
                {"resourceType": "Medication", "id": "med-unused", "code": {"text": "Unused Drug"}},
            ])
            _write_gz("MimicEncounterICU.ndjson.gz", [
                {"resourceType": "Encounter", "id": "enc-icu-1", "status": "finished", "subject": {"reference": "Patient/mimic-p1"}, "period": {"start": "2180-05-01T08:00:00Z", "end": "2180-05-04T12:00:00Z"}},
            ])
            _write_gz("MimicCondition.ndjson.gz", [
                {"resourceType": "Condition", "id": "cond-1", "subject": {"reference": "Patient/mimic-p1"}, "encounter": {"reference": "Encounter/enc-icu-1"}, "code": {"coding": [{"system": "http://hl7.org/fhir/sid/icd-10-cm", "code": "A419", "display": "Sepsis, unspecified organism"}]}},
            ])
            _write_gz("MimicMedicationDispense.ndjson.gz", [
                {"resourceType": "MedicationDispense", "id": "disp-1", "status": "completed", "subject": {"reference": "Patient/mimic-p1"}, "context": {"reference": "Encounter/enc-icu-1"}, "medicationReference": {"reference": "Medication/med-vanc"}, "whenHandedOver": "2180-05-01T09:00:00Z"},
            ])
            _write_gz("MimicObservationLabevents.ndjson.gz", [
                {"resourceType": "Observation", "id": "lab-1", "status": "final", "subject": {"reference": "Patient/mimic-p1"}, "encounter": {"reference": "Encounter/enc-icu-1"}, "code": {"coding": [{"code": "50912", "display": "Creatinine"}]}, "effectiveDateTime": "2180-05-01T10:00:00Z", "valueQuantity": {"value": 1.8, "unit": "mg/dL"}},
                {"resourceType": "Observation", "id": "lab-2", "status": "final", "subject": {"reference": "Patient/mimic-p1"}, "encounter": {"reference": "Encounter/enc-icu-1"}, "code": {"coding": [{"code": "50912", "display": "Creatinine"}]}, "effectiveDateTime": "2180-05-03T10:00:00Z", "valueQuantity": {"value": 1.2, "unit": "mg/dL"}},
            ])

            man = build_mimic_patient_bundles(raw_dir=Path(tmp) / "raw", bundles_dir=bundles_dir)
            self.assertEqual(man["patient_count"], 1)
            p_rec = man["patients"][0]
            # Referenced med-vanc attached; med-unused NOT attached
            self.assertEqual(p_rec["resource_type_counts"]["Medication"], 1)

            snap = Snapshot(p_rec["path"], p_rec["sha256"])
            graph = PatientTemporalGraph(snap)
            ver = graph.verify_pointers()
            self.assertEqual(ver["verified_nodes"], p_rec["entry_count"])
            # Relative Encounter & Medication references resolved cleanly
            disp_idx = next(i for i, n in graph.nodes.items() if n.resource_type == "MedicationDispense")
            self.assertIn("Vancomycin", graph.verbalize_node(disp_idx))


if __name__ == "__main__":
    unittest.main()
