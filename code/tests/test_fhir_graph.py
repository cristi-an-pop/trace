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

from data_eda.evidence import Snapshot
from data_eda.normalize import expand_compressed, project, render_compressed
from retrieval.fhir_graph import PatientTemporalGraph


def _make_snapshot(tmp_dir: str, entries: list[dict], filename: str = "bundle.json") -> Snapshot:
    bundle = {"resourceType": "Bundle", "type": "collection", "entry": entries}
    raw = json.dumps(bundle, indent=2).encode("utf-8")
    path = Path(tmp_dir) / filename
    path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    return Snapshot(str(path), sha)


class PatientTemporalGraphTests(unittest.TestCase):
    def test_relative_and_rest_references_plus_unseen_resource_types(self):
        note_plain = "Assessment: acute renal colic managed with IV hydration and low-sodium renal diet."
        note_b64 = base64.b64encode(note_plain.encode("utf-8")).decode("ascii")

        entries = [
            {
                "resource": {
                    "resourceType": "Patient",
                    "id": "1",
                    "name": [{"given": ["Elena"], "family": "Popescu"}],
                    "gender": "female",
                    "birthDate": "1980-05-15",
                }
            },
            {
                "resource": {
                    "resourceType": "Encounter",
                    "id": "42",
                    "status": "finished",
                    "class": {"code": "IMP", "display": "inpatient encounter"},
                    "subject": {"reference": "Patient/1"},
                    "period": {"start": "2025-05-10T08:00:00Z", "end": "2025-05-12T16:00:00Z"},
                }
            },
            {
                "resource": {
                    "resourceType": "Encounter",
                    "id": "99",
                    "status": "finished",
                    "class": {"code": "AMB", "display": "outpatient visit"},
                    "subject": {"reference": "Patient/1"},
                    "period": {"start": "2023-01-05T09:00:00Z", "end": "2023-01-05T09:30:00Z"},
                }
            },
            {
                "resource": {
                    "resourceType": "Condition",
                    "id": "cond-9",
                    "clinicalStatus": {"coding": [{"code": "active"}]},
                    "code": {"coding": [{"system": "http://snomed.info/sct", "code": "7093002", "display": "Renal colic"}]},
                    "subject": {"reference": "Patient/1"},
                    "encounter": {"reference": "Encounter/42"},
                    "onsetDateTime": "2025-05-10T08:30:00Z",
                }
            },
            {
                "resource": {
                    "resourceType": "Condition",
                    "id": "cond-unrelated",
                    "clinicalStatus": {"coding": [{"code": "resolved"}]},
                    "code": {"text": "Seasonal rhinitis"},
                    "subject": {"reference": "Patient/1"},
                    "encounter": {"reference": "Encounter/99"},
                    "onsetDateTime": "2023-01-05T09:10:00Z",
                    "abatementDateTime": "2023-02-01T00:00:00Z",
                }
            },
            {
                # Unseen FHIR R4 type #1 using full REST URL with _history suffix
                "resource": {
                    "resourceType": "ServiceRequest",
                    "id": "sr-ct",
                    "status": "active",
                    "intent": "order",
                    "code": {"text": "Non-contrast CT abdomen and pelvis"},
                    "subject": {"reference": "Patient/1"},
                    "encounter": {"reference": "https://ehr.hospital.org/fhir/r4/Encounter/42/_history/1"},
                    "reasonReference": [{"reference": "Condition/cond-9"}],
                    "authoredOn": "2025-05-10T09:00:00Z",
                }
            },
            {
                # Unseen FHIR R4 type #2
                "resource": {
                    "resourceType": "NutritionOrder",
                    "id": "nutr-1",
                    "status": "active",
                    "intent": "order",
                    "patient": {"reference": "Patient/1"},
                    "encounter": {"reference": "Encounter/42"},
                    "dateTime": "2025-05-10T11:00:00Z",
                    "oralDiet": {"type": [{"text": "Low-sodium 2g renal diet"}]},
                }
            },
            {
                # Nested context.encounter[].reference in DocumentReference
                "resource": {
                    "resourceType": "DocumentReference",
                    "id": "doc-42",
                    "status": "current",
                    "type": {"text": "Discharge Summary"},
                    "subject": {"reference": "Patient/1"},
                    "date": "2025-05-12T15:30:00Z",
                    "context": {"encounter": [{"reference": "Encounter/42"}]},
                    "content": [{"attachment": {"contentType": "text/plain; charset=utf-8", "data": note_b64}}],
                }
            },
            {
                # Unseen FHIR R4 type #3 on unrelated Encounter/99 (must NOT leak via Patient/1 super-hub)
                "resource": {
                    "resourceType": "QuestionnaireResponse",
                    "id": "qr-99",
                    "status": "completed",
                    "subject": {"reference": "Patient/1"},
                    "encounter": {"reference": "Encounter/99"},
                    "authored": "2023-01-05T09:15:00Z",
                }
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            snap = _make_snapshot(tmp, entries)
            proj_v2 = project(snap, schema="v2")
            graph = PatientTemporalGraph(snap, proj_v2)

            ver = graph.verify_pointers()
            self.assertTrue(ver["passed"])
            self.assertEqual(ver["verified_nodes"], 9)

            # 2-hop walk from Condition/cond-9 captures Encounter/42 + ServiceRequest + NutritionOrder + DocumentReference
            # and strictly blocks Patient/1 super-hub leakage into Encounter/99 or QuestionnaireResponse/qr-99.
            nb = graph.neighborhood(["Condition/cond-9"], max_hops=2)
            nb_Set = set(nb["entries"])
            self.assertEqual(nb_Set, {1, 3, 5, 6, 7})
            self.assertNotIn(0, nb_Set)  # Patient super-hub excluded
            self.assertNotIn(2, nb_Set)  # Unrelated Encounter/99 excluded
            self.assertNotIn(4, nb_Set)  # Unrelated Condition excluded
            self.assertNotIn(8, nb_Set)  # Unrelated QuestionnaireResponse excluded

            # Unseen resource types convert cleanly to projection units and round-trip through render_compressed.
            units = [graph.nodes[i].to_unit() for i in nb["entries"]]
            packed_text = render_compressed(units, patient_ref="Patient/1")
            expanded = expand_compressed(packed_text)
            expanded_types = {u["fields"]["resourceType"] for u in expanded["units"]}
            self.assertIn("ServiceRequest", expanded_types)
            self.assertIn("NutritionOrder", expanded_types)

            # Verbalizer produces clean 1-line English sentences without raw Base64.
            v_pat = graph.verbalize_node("Patient/1")
            v_sr = graph.verbalize_node("ServiceRequest/sr-ct")
            v_nutr = graph.verbalize_node("/entry/6/resource")
            v_doc = graph.verbalize_node("e7")
            for sent in (v_pat, v_sr, v_nutr, v_doc):
                self.assertNotIn("\n", sent)
                self.assertTrue(sent.endswith("."))
            self.assertIn("Elena Popescu", v_pat)
            self.assertIn("Non-contrast CT abdomen and pelvis", v_sr)
            self.assertIn("Low-sodium 2g renal diet", v_nutr)
            self.assertIn("acute renal colic", v_doc)
            self.assertNotIn(note_b64[:20], v_doc)

    def test_schema_safe_temporal_containment_blocks_metadata_dates(self):
        entries = [
            {
                "resource": {
                    "resourceType": "Patient",
                    "id": "p1",
                    "birthDate": "2025-05-10",  # Same day as encounter; must NOT create DURING_ENCOUNTER
                }
            },
            {
                "resource": {
                    "resourceType": "Encounter",
                    "id": "enc-1",
                    "status": "finished",
                    "subject": {"reference": "Patient/p1"},
                    "period": {"start": "2025-05-10T10:00:00Z", "end": "2025-05-10T14:00:00Z"},
                }
            },
            {
                # Unreferenced AllergyIntolerance using recordedDate inside window -> DURING_ENCOUNTER
                "resource": {
                    "resourceType": "AllergyIntolerance",
                    "id": "alg-1",
                    "clinicalStatus": {"coding": [{"code": "active"}]},
                    "criticality": "high",
                    "code": {"text": "Penicillin"},
                    "patient": {"reference": "Patient/p1"},
                    "recordedDate": "2025-05-10T11:30:00Z",
                }
            },
            {
                # Unreferenced SupplyDelivery within +3h of encounter end -> DURING_ENCOUNTER
                "resource": {
                    "resourceType": "SupplyDelivery",
                    "id": "sup-1",
                    "status": "completed",
                    "patient": {"reference": "Patient/p1"},
                    "occurrenceDateTime": "2025-05-10T17:00:00Z",
                    "suppliedItem": {"itemCodeableConcept": {"text": "Sterile IV tubing"}},
                }
            },
            {
                # Device with manufactureDate, expirationDate, and meta.lastUpdated all inside Encounter window!
                # Must produce ZERO DURING_ENCOUNTER edges.
                "resource": {
                    "resourceType": "Device",
                    "id": "dev-1",
                    "status": "active",
                    "patient": {"reference": "Patient/p1"},
                    "manufactureDate": "2025-05-10T11:00:00Z",
                    "expirationDate": "2025-05-10T12:00:00Z",
                    "meta": {"lastUpdated": "2025-05-10T12:15:00Z"},
                    "deviceName": [{"name": "Implantable Loop Recorder", "type": "user-friendly-name"}],
                }
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            snap = _make_snapshot(tmp, entries)
            graph = PatientTemporalGraph(snap)

            alg_temporal = [e for e in graph.outgoing[2] if e.kind == "DURING_ENCOUNTER"]
            sup_temporal = [e for e in graph.outgoing[3] if e.kind == "DURING_ENCOUNTER"]
            dev_temporal = [e for e in graph.outgoing[4] if e.kind == "DURING_ENCOUNTER"]
            pat_temporal = [e for e in graph.outgoing[0] if e.kind == "DURING_ENCOUNTER"]

            self.assertEqual(len(alg_temporal), 1)
            self.assertEqual(alg_temporal[0].target, 1)
            self.assertEqual(len(sup_temporal), 1)
            self.assertEqual(sup_temporal[0].target, 1)
            self.assertEqual(dev_temporal, [])
            self.assertEqual(pat_temporal, [])

            # Bundle without any Encounters degrades gracefully with 0 temporal edges.
            no_enc_snap = _make_snapshot(tmp, [entries[0], entries[2], entries[4]], filename="no_enc.json")
            no_enc_graph = PatientTemporalGraph(no_enc_snap)
            self.assertEqual(no_enc_graph.summary_stats()["edge_counts"].get("DURING_ENCOUNTER", 0), 0)

    def test_generic_observation_series_components_replays_and_collisions(self):
        entries = [
            {"resource": {"resourceType": "Patient", "id": "p1"}},
            # Custom hospital lab code + exact duplicate replay + endpoint collision
            {
                "resource": {
                    "resourceType": "Observation",
                    "id": "trop-1",
                    "status": "final",
                    "code": {"coding": [{"system": "http://hospital.local/labs", "code": "TROP-HS", "display": "Troponin I HS"}]},
                    "effectiveDateTime": "2025-06-01T01:00:00Z",
                    "valueQuantity": {"value": 14.0, "unit": "ng/L", "code": "ng/L"},
                }
            },
            {
                # Exact duplicate EHR replay at same timestamp -> deduplicated
                "resource": {
                    "resourceType": "Observation",
                    "id": "trop-1-dup",
                    "status": "final",
                    "code": {"coding": [{"system": "http://hospital.local/labs", "code": "TROP-HS", "display": "Troponin I HS"}]},
                    "effectiveDateTime": "2025-06-01T01:00:00Z",
                    "valueQuantity": {"value": 14.0, "unit": "ng/L", "code": "ng/L"},
                }
            },
            {
                "resource": {
                    "resourceType": "Observation",
                    "id": "trop-2",
                    "status": "final",
                    "code": {"coding": [{"system": "http://hospital.local/labs", "code": "TROP-HS", "display": "Troponin I HS"}]},
                    "effectiveDateTime": "2025-06-01T04:00:00Z",
                    "valueQuantity": {"value": 52.5, "unit": "ng/L", "code": "ng/L"},
                }
            },
            # Multi-component Blood Pressure (no top-level valueQuantity)
            {
                "resource": {
                    "resourceType": "Observation",
                    "id": "bp-1",
                    "status": "final",
                    "code": {"coding": [{"system": "http://loinc.org", "code": "85354-9", "display": "Blood pressure"}]},
                    "effectiveDateTime": "2025-06-01T01:00:00Z",
                    "component": [
                        {"code": {"coding": [{"code": "8480-6", "display": "Systolic BP"}]}, "valueQuantity": {"value": 150, "code": "mm[Hg]"}},
                        {"code": {"coding": [{"code": "8462-4", "display": "Diastolic BP"}]}, "valueQuantity": {"value": 95, "code": "mm[Hg]"}},
                    ],
                }
            },
            {
                "resource": {
                    "resourceType": "Observation",
                    "id": "bp-2",
                    "status": "final",
                    "code": {"coding": [{"system": "http://loinc.org", "code": "85354-9", "display": "Blood pressure"}]},
                    "effectiveDateTime": "2025-06-01T05:00:00Z",
                    "component": [
                        {"code": {"coding": [{"code": "8480-6", "display": "Systolic BP"}]}, "valueQuantity": {"value": 128, "code": "mm[Hg]"}},
                        {"code": {"coding": [{"code": "8462-4", "display": "Diastolic BP"}]}, "valueQuantity": {"value": 82, "code": "mm[Hg]"}},
                    ],
                }
            },
            # Text-only uncoded POC lab with same-timestamp collision
            {
                "resource": {
                    "resourceType": "Observation",
                    "id": "lac-1",
                    "status": "final",
                    "code": {"text": "POC Arterial Lactate"},
                    "effectiveDateTime": "2025-06-01T02:00:00Z",
                    "valueQuantity": {"value": 2.1, "unit": "mmol/L"},
                }
            },
            {
                "resource": {
                    "resourceType": "Observation",
                    "id": "lac-2-col",
                    "status": "final",
                    "code": {"text": "POC Arterial Lactate"},
                    "effectiveDateTime": "2025-06-01T02:00:00Z",
                    "valueQuantity": {"value": 3.4, "unit": "mmol/L"},
                }
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            snap = _make_snapshot(tmp, entries)
            graph = PatientTemporalGraph(snap)

            trop = graph.series_by_code["TROP-HS"][0]
            self.assertEqual(trop["count"], 2)
            self.assertEqual(trop["deduplicated_replays"], 1)
            self.assertEqual(trop["delta_status"], "computed")
            self.assertEqual(trop["delta"], "38.5")

            sbp = graph.series_by_code["8480-6"][0]
            dbp = graph.series_by_code["8462-4"][0]
            self.assertEqual(sbp["delta"], "-22")
            self.assertEqual(dbp["delta"], "-13")

            lac = graph.series_by_code["poc arterial lactate"][0]
            self.assertEqual(len(lac["collisions"]), 1)
            self.assertEqual(lac["delta_status"], "ambiguous_endpoint_collision")
            self.assertIsNone(lac["delta"])

            # Verify NEXT_READING edge connects trop-1 (idx 1) -> trop-2 (idx 3)
            next_edges = [e for e in graph.outgoing[1] if e.kind == "NEXT_READING"]
            self.assertEqual(len(next_edges), 1)
            self.assertEqual(next_edges[0].target, 3)

    def test_active_clinical_snapshot_and_billing_isolation(self):
        entries = [
            {"resource": {"resourceType": "Patient", "id": "p1", "name": [{"family": "Ionescu"}]}},
            {
                "resource": {
                    "resourceType": "Encounter",
                    "id": "enc-recent",
                    "status": "finished",
                    "subject": {"reference": "Patient/p1"},
                    "period": {"start": "2025-08-01T09:00:00Z", "end": "2025-08-01T10:00:00Z"},
                }
            },
            {
                "resource": {
                    "resourceType": "Condition",
                    "id": "c-active",
                    "clinicalStatus": {"coding": [{"code": "active"}]},
                    "code": {"text": "Chronic heart failure"},
                    "subject": {"reference": "Patient/p1"},
                    "encounter": {"reference": "Encounter/enc-recent"},
                }
            },
            {
                "resource": {
                    "resourceType": "Condition",
                    "id": "c-old",
                    "clinicalStatus": {"coding": [{"code": "resolved"}]},
                    "code": {"text": "Acute bronchitis"},
                    "subject": {"reference": "Patient/p1"},
                    "abatementDateTime": "2019-03-10T00:00:00Z",
                }
            },
            {
                "resource": {
                    "resourceType": "Medication",
                    "id": "med-furo",
                    "code": {"text": "Furosemide 40 MG Oral Tablet"},
                }
            },
            {
                "resource": {
                    "resourceType": "MedicationRequest",
                    "id": "mr-active",
                    "status": "active",
                    "intent": "order",
                    "medicationReference": {"reference": "Medication/med-furo"},
                    "subject": {"reference": "Patient/p1"},
                    "encounter": {"reference": "Encounter/enc-recent"},
                    "authoredOn": "2025-08-01T09:30:00Z",
                }
            },
            {
                "resource": {
                    "resourceType": "ServiceRequest",
                    "id": "sr-echo",
                    "status": "active",
                    "intent": "order",
                    "code": {"text": "Transthoracic echocardiogram"},
                    "subject": {"reference": "Patient/p1"},
                    "encounter": {"reference": "Encounter/enc-recent"},
                }
            },
            {
                # Billing Claim linking both c-active and c-old; must NOT create clinical shortcuts by default.
                "resource": {
                    "resourceType": "Claim",
                    "id": "claim-1",
                    "status": "active",
                    "patient": {"reference": "Patient/p1"},
                    "diagnosis": [
                        {"sequence": 1, "diagnosisReference": {"reference": "Condition/c-active"}},
                        {"sequence": 2, "diagnosisReference": {"reference": "Condition/c-old"}},
                    ],
                    "total": {"value": 450.0, "currency": "USD"},
                }
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            snap = _make_snapshot(tmp, entries)
            graph = PatientTemporalGraph(snap)

            act = graph.active_clinical_snapshot()
            self.assertEqual(act["active_conditions"], [2])
            self.assertIn(5, act["active_medications"])
            self.assertIn(4, act["active_medications"])  # 1-hop Medication definition included
            self.assertIn(6, act["active_other_clinical"])  # Unseen active ServiceRequest included
            self.assertNotIn(7, act["entries"])  # Billing Claim excluded from clinical snapshot

            # Default neighborhood from Condition/c-active must NOT jump through Claim/claim-1 to Condition/c-old
            nb_clin = graph.neighborhood(["Condition/c-active"], max_hops=2)
            self.assertNotIn(7, nb_clin["entries"])
            self.assertNotIn(3, nb_clin["entries"])

            # Explicit billing query CAN inspect Claim neighbors when requested
            nb_bill = graph.neighborhood(["Condition/c-active"], max_hops=1, allowed_types={"Claim"})
            self.assertEqual(nb_bill["entries"], [7])

    def test_pointer_formats_and_episode_star_round_robin_under_vital_flood(self):
        entries = [
            {"resource": {"resourceType": "Patient", "id": "p-icu"}},
            {
                "resource": {
                    "resourceType": "Encounter",
                    "id": "enc-icu",
                    "status": "finished",
                    "subject": {"reference": "Patient/p-icu"},
                    "period": {"start": "2025-09-01T00:00:00Z", "end": "2025-09-03T00:00:00Z"},
                }
            },
            {
                "resource": {
                    "resourceType": "Condition",
                    "id": "cond-sepsis",
                    "clinicalStatus": {"coding": [{"code": "active"}]},
                    "code": {"text": "Sepsis"},
                    "subject": {"reference": "Patient/p-icu"},
                    "encounter": {"reference": "Encounter/enc-icu"},
                }
            },
        ]
        # Add 35 repetitive vital Observations on enc-icu before high-signal singletons
        for k in range(35):
            entries.append({
                "resource": {
                    "resourceType": "Observation",
                    "id": f"hr-{k}",
                    "status": "final",
                    "code": {"coding": [{"code": "8867-4", "display": "Heart rate"}]},
                    "subject": {"reference": "Patient/p-icu"},
                    "encounter": {"reference": "Encounter/enc-icu"},
                    "effectiveDateTime": f"2025-09-01T{(k % 24):02d}:00:00Z",
                    "valueQuantity": {"value": 80 + (k % 15), "code": "/min"},
                }
            })
        # Add concise high-signal episode actions at the end of the bundle
        proc_idx = len(entries)
        entries.append({
            "resource": {
                "resourceType": "Procedure",
                "id": "proc-cvc",
                "status": "completed",
                "code": {"text": "Central venous catheter insertion"},
                "subject": {"reference": "Patient/p-icu"},
                "encounter": {"reference": "Encounter/enc-icu"},
            }
        })
        med_idx = len(entries)
        entries.append({
            "resource": {
                "resourceType": "MedicationRequest",
                "id": "med-norepi",
                "status": "active",
                "intent": "order",
                "medicationCodeableConcept": {"text": "Norepinephrine infusion"},
                "subject": {"reference": "Patient/p-icu"},
                "encounter": {"reference": "Encounter/enc-icu"},
            }
        })
        sr_idx = len(entries)
        entries.append({
            "resource": {
                "resourceType": "ServiceRequest",
                "id": "sr-culture",
                "status": "active",
                "intent": "order",
                "code": {"text": "Blood culture x2"},
                "subject": {"reference": "Patient/p-icu"},
                "encounter": {"reference": "Encounter/enc-icu"},
            }
        })

        with tempfile.TemporaryDirectory() as tmp:
            snap = _make_snapshot(tmp, entries)
            graph = PatientTemporalGraph(snap)

            # Verify all pointer/id resolution formats resolve identically
            self.assertEqual(graph.resolve_index(2), 2)
            self.assertEqual(graph.resolve_index("e2"), 2)
            self.assertEqual(graph.resolve_index("/entry/2/resource"), 2)
            self.assertEqual(graph.resolve_index("/entry/2/resource/code/text"), 2)
            self.assertEqual(graph.resolve_index("Condition/cond-sepsis"), 2)

            # Even with max_nodes=10, inverse-frequency round-robin places Procedure, MedicationRequest,
            # and ServiceRequest ahead of the 35-item Observation flood.
            nb = graph.neighborhood(["/entry/2/resource"], max_hops=2, max_nodes=10)
            top10 = set(nb["entries"])
            self.assertIn(1, top10)  # Encounter/enc-icu
            self.assertIn(proc_idx, top10)
            self.assertIn(med_idx, top10)
            self.assertIn(sr_idx, top10)
            self.assertTrue(nb["truncated_by_max_nodes"])


if __name__ == "__main__":
    unittest.main()
