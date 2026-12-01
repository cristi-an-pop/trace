import base64
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from answer_demo.generation import check_answer
from data_eda.evidence import Snapshot
from data_eda.normalize import project, verify_projection
from retrieval.eval_benchmark import _build_episode_join_task
from retrieval.eval_benchmark_v2 import _build_episode_join_task_v2
from retrieval.fhir_graph import PatientTemporalGraph
from retrieval.graph_dsl import (
    GraphOp,
    compile_deterministic_plan,
    execute_graph_plan,
)
from retrieval.stratified_packer import pack_stratified_subgraph


class _WhitespaceTokenizer:
    def encode(self, text, add_special_tokens=False, truncation=False, verbose=False):
        return (text or "").split()


def _build_snapshot(tmp_dir: str, entries: list[dict], name: str = "dsl_bundle.json") -> Snapshot:
    bundle = {"resourceType": "Bundle", "type": "collection", "entry": entries}
    raw = json.dumps(bundle, indent=2).encode("utf-8")
    p = Path(tmp_dir) / name
    p.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    return Snapshot(str(p), sha)


class GraphDslAndStratifiedPackerTests(unittest.TestCase):
    def test_diagnostic_report_presented_form_lossless_decoding_and_tier1_citation(self):
        report_text = "FINAL RADIOLOGY REPORT: Left lower lobe consolidation resolved; no pleural effusion."
        report_b64 = base64.b64encode(report_text.encode("utf-8")).decode("ascii")
        entries = [
            {"resource": {"resourceType": "Patient", "id": "p1", "name": [{"family": "Marin"}]}},
            {
                "resource": {
                    "resourceType": "DiagnosticReport",
                    "id": "dr-chest",
                    "status": "final",
                    "code": {"text": "Chest X-ray Study"},
                    "subject": {"reference": "Patient/p1"},
                    "effectiveDateTime": "2025-10-01T11:00:00Z",
                    "presentedForm": [
                        {"contentType": "text/plain; charset=utf-8", "data": report_b64}
                    ],
                }
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            snap = _build_snapshot(tmp, entries)
            proj = project(snap, schema="v2")
            self.assertEqual(proj["coverage"]["decoded_attachments_count"], 1)
            self.assertGreater(verify_projection(snap, proj), 0)

            graph = PatientTemporalGraph(snap, proj)
            self.assertIn("consolidation resolved", graph.verbalize_node("e1"))
            self.assertNotIn(report_b64[:20], graph.verbalize_node("e1"))

            # Tier-1 check_answer verifies compact citation to presentedForm/0/data against raw Base64
            admitted = [graph.nodes[1].to_unit()]
            answer_json = json.dumps({
                "claims": [
                    {
                        "text": "Chest X-ray showed left lower lobe consolidation resolved.",
                        "citations": [{"id": "e1", "fields": ["presentedForm/0/data"]}],
                    }
                ],
                "gaps": [],
            })
            checked = check_answer(answer_json, snap, admitted)
            self.assertTrue(checked["citation_integrity"])
            self.assertEqual(checked["resolved_citations"][0]["decoded_value"], report_text)

    def test_hybrid_search_with_expand_hops_attaches_surrounding_encounter(self):
        note_txt = "Patient presented with severe nocturnal wheezing after cold air exposure; nebulized bronchodilator given."
        note_b64 = base64.b64encode(note_txt.encode("utf-8")).decode("ascii")
        entries = [
            {"resource": {"resourceType": "Patient", "id": "p1"}},
            {
                "resource": {
                    "resourceType": "Encounter",
                    "id": "enc-ed",
                    "status": "finished",
                    "class": {"display": "emergency department visit"},
                    "subject": {"reference": "Patient/p1"},
                    "period": {"start": "2025-11-02T02:00:00Z", "end": "2025-11-02T05:00:00Z"},
                }
            },
            {
                "resource": {
                    "resourceType": "Encounter",
                    "id": "enc-other",
                    "status": "finished",
                    "class": {"display": "routine dental checkup"},
                    "subject": {"reference": "Patient/p1"},
                    "period": {"start": "2022-04-01T10:00:00Z", "end": "2022-04-01T10:30:00Z"},
                }
            },
            {
                "resource": {
                    "resourceType": "DocumentReference",
                    "id": "doc-wheeze",
                    "status": "current",
                    "type": {"text": "Emergency Progress Note"},
                    "subject": {"reference": "Patient/p1"},
                    "date": "2025-11-02T04:30:00Z",
                    "context": {"encounter": [{"reference": "Encounter/enc-ed"}]},
                    "content": [{"attachment": {"contentType": "text/plain", "data": note_b64}}],
                }
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            snap = _build_snapshot(tmp, entries)
            graph = PatientTemporalGraph(snap)
            plan = [
                GraphOp(
                    op="HYBRID_SEARCH",
                    params={"query": "nocturnal wheezing cold air bronchodilator", "top_k": 3, "expand_hops": 1},
                )
            ]
            serialized = [op.to_dict() for op in plan]
            roundtripped = [GraphOp.from_dict(d) for d in serialized]
            res = execute_graph_plan(roundtripped, graph)
            self.assertEqual(len(res), 1)
            # Top hit is DocumentReference (3), and expand_hops=1 attaches Encounter/enc-ed (1) without Patient (0) or enc-other (2)
            self.assertEqual(res[0].matched_entries[0], 3)
            self.assertIn(1, res[0].matched_entries)
            self.assertNotIn(2, res[0].matched_entries)

    def test_citable_cert_n_verified_absence_and_multi_intent_non_starvation(self):
        entries = [
            {"resource": {"resourceType": "Patient", "id": "p1", "name": [{"family": "Stanciu"}]}},
            {
                "resource": {
                    "resourceType": "Observation",
                    "id": "cr-1",
                    "status": "final",
                    "code": {"coding": [{"system": "http://loinc.org", "code": "2160-0", "display": "Creatinine"}]},
                    "effectiveDateTime": "2024-01-10T08:00:00Z",
                    "valueQuantity": {"value": 1.0, "code": "mg/dL"},
                }
            },
            {
                "resource": {
                    "resourceType": "Observation",
                    "id": "cr-2",
                    "status": "final",
                    "code": {"coding": [{"system": "http://loinc.org", "code": "2160-0", "display": "Creatinine"}]},
                    "effectiveDateTime": "2025-01-10T08:00:00Z",
                    "valueQuantity": {"value": 1.5, "code": "mg/dL"},
                }
            },
        ]
        # Add 30 Claim records so UNINDEXED_SCAN could easily starve other operators without quota stratification
        for k in range(30):
            entries.append({
                "resource": {
                    "resourceType": "Claim",
                    "id": f"cl-{k}",
                    "status": "active",
                    "patient": {"reference": "Patient/p1"},
                    "created": f"2025-01-{(k % 28) + 1:02d}T12:00:00Z",
                    "total": {"value": 100 + k, "currency": "USD"},
                }
            })

        with tempfile.TemporaryDirectory() as tmp:
            snap = _build_snapshot(tmp, entries)
            graph = PatientTemporalGraph(snap)
            router_pred = {
                "query_family": "temporal_lab_trend",
                "predicted_families": ["temporal_lab_trend", "medication_allergy_check", "unindexed_option_a"],
                "is_multi_intent": True,
                "family_confidence": 0.91,
                "predicted_resource_types": ["Observation", "MedicationRequest", "AllergyIntolerance", "Claim"],
                "fallback_to_hybrid": False,
            }
            q = "Check creatinine 2160-0 trend, verify whether vancomycin was ever prescribed, and summarize Claim billing"
            plan = compile_deterministic_plan(q, router_pred, graph)
            op_names = [op.op for op in plan]
            self.assertIn("TEMPORAL_SERIES", op_names)
            self.assertIn("CONCEPT_FILTER", op_names)
            self.assertIn("UNINDEXED_SCAN", op_names)

            op_results = execute_graph_plan(plan, graph)
            tok = _WhitespaceTokenizer()
            packed = pack_stratified_subgraph(op_results, graph, tok, budget=1024)

            self.assertLessEqual(packed["tokens"], 1024)
            # Both Creatinine endpoints (1, 2) AND Claim boundary entries must survive alongside each other!
            self.assertIn(1, packed["entries"])
            self.assertIn(2, packed["entries"])
            self.assertTrue(any(graph.nodes[i].resource_type == "Claim" for i in packed["entries"]))

            # Verify formal #cert_N VERIFIED_ABSENCE receipt was emitted for absent vancomycin & absent allergies
            cert = packed["certificate"]
            self.assertTrue(cert["citable_absence_ids"])
            for cid in cert["citable_absence_ids"]:
                self.assertTrue(cid.startswith("#cert_"))
                self.assertIn(f"{cid} VERIFIED_ABSENCE", cert["certificate_text"])

    def test_v2_episode_benchmark_includes_docref_and_hop1_reason_ref(self):
        note_b64 = base64.b64encode(b"Operative summary: uncomplicated laparoscopic appendectomy.").decode("ascii")
        entries = [
            {"resource": {"resourceType": "Patient", "id": "p1"}},
            {
                "resource": {
                    "resourceType": "Encounter",
                    "id": "enc-1",
                    "status": "finished",
                    "subject": {"reference": "Patient/p1"},
                    "period": {"start": "2025-05-01T08:00:00Z", "end": "2025-05-02T10:00:00Z"},
                }
            },
            {
                "resource": {
                    "resourceType": "Condition",
                    "id": "cond-app",
                    "clinicalStatus": {"coding": [{"code": "active"}]},
                    "code": {"text": "Acute appendicitis (disorder)"},
                    "subject": {"reference": "Patient/p1"},
                    "encounter": {"reference": "Encounter/enc-1"},
                    "onsetDateTime": "2025-05-01T08:15:00Z",
                }
            },
        ]
        # Four unlinked Hop-2 co-encounter procedures at lower indices (3..6)
        for k in range(4):
            entries.append({
                "resource": {
                    "resourceType": "Procedure",
                    "id": f"proc-hop2-{k}",
                    "status": "completed",
                    "code": {"text": f"Routine nursing check {k}"},
                    "subject": {"reference": "Patient/p1"},
                    "encounter": {"reference": "Encounter/enc-1"},
                    "performedDateTime": "2025-05-01T09:00:00Z",
                }
            })
        # Hop-1 reasonReference procedure at index 7 + nested context.encounter DocumentReference at index 8
        entries.append({
            "resource": {
                "resourceType": "Procedure",
                "id": "proc-appendectomy",
                "status": "completed",
                "code": {"text": "Laparoscopic appendectomy"},
                "subject": {"reference": "Patient/p1"},
                "encounter": {"reference": "Encounter/enc-1"},
                "reasonReference": [{"reference": "Condition/cond-app"}],
                "performedDateTime": "2025-05-01T11:00:00Z",
            }
        })
        entries.append({
            "resource": {
                "resourceType": "DocumentReference",
                "id": "doc-opnote",
                "status": "current",
                "type": {"text": "Operative Note"},
                "subject": {"reference": "Patient/p1"},
                "context": {"encounter": [{"reference": "Encounter/enc-1"}]},
                "content": [{"attachment": {"contentType": "text/plain", "data": note_b64}}],
            }
        })

        with tempfile.TemporaryDirectory() as tmp:
            snap = _build_snapshot(tmp, entries)
            proj = project(snap, schema="v2")
            graph = PatientTemporalGraph(snap, proj)

            v1_task = _build_episode_join_task("p1-test-id", 0, proj, snap)
            v2_task = _build_episode_join_task_v2("p1-test-id", 0, proj, snap, graph)

            self.assertEqual(v1_task["question"], v2_task["question"])
            self.assertEqual(v1_task["expected_facts"]["condition_entry"], 2)
            self.assertEqual(v2_task["expected_facts"]["condition_entry"], 2)

            # Legacy v1 missed DocumentReference (8) and dropped Hop-1 reasonReference Procedure (7)
            self.assertNotIn(8, v1_task["scope_entries"])
            self.assertNotIn(7, v1_task["scope_entries"])

            # Corrected v2 includes DocumentReference (8) and prioritizes Hop-1 Procedure (7)
            self.assertIn(8, v2_task["scope_entries"])
            self.assertIn(7, v2_task["scope_entries"])


if __name__ == "__main__":
    unittest.main()
