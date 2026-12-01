"""Backend tests for v15 Declarative Generative UI blocks and persistent Clinical Snapshot."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import HTTPServer
from pathlib import Path
from urllib.request import urlopen

from webapp.engine import ClinicalEngine
from webapp.server import make_handler
from webapp.ui_blocks import build_citation_previews, build_ui_blocks


class DeclarativeUiBlocksTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.engine = ClinicalEngine(
            uploads_dir=Path(cls.tmp.name) / "uploads",
            sessions_dir=Path(cls.tmp.name) / "sessions",
            preload_encoder=False,
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_patient_snapshot_endpoint_and_allergy_criticality_sorting(self):
        # 1. HTTP /api/patients/stanley/snapshot + overview inclusion
        srv = HTTPServer(("127.0.0.1", 0), make_handler(self.engine))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/api/patients/stanley/snapshot") as resp:
                self.assertEqual(resp.status, 200)
                snap = json.loads(resp.read().decode("utf-8"))
        finally:
            srv.shutdown()
            srv.server_close()

        self.assertEqual(snap["schema"], "clinical-snapshot-v1")
        self.assertEqual(snap["identity"]["source"], "Synthea")
        self.assertGreater(snap["identity"]["total_resources"], 100)
        self.assertTrue(snap["allergies"]["verified_zero"])
        self.assertGreater(snap["latest_vitals_labs"]["total_series"], 0)

        ov = self.engine.get_patient_overview("stanley")
        self.assertIn("clinical_snapshot", ov)
        self.assertEqual(ov["clinical_snapshot"]["identity"]["patient_id"], snap["identity"]["patient_id"])

        # 2. Source entry now carries verbalize_node() English summary
        src = self.engine.get_source_entry("stanley", 0)
        self.assertIsInstance(src.get("verbalized"), str)
        self.assertIn("Patient [e0]", src["verbalized"])

        # 3. Synthetic bundle with low + high criticality allergies verifies high-first sorting
        bundle = {
            "resourceType": "Bundle",
            "type": "collection",
            "entry": [
                {
                    "fullUrl": "urn:uuid:pat-allergy",
                    "resource": {
                        "resourceType": "Patient",
                        "id": "pat-allergy",
                        "gender": "female",
                        "birthDate": "1978-04-12",
                        "name": [{"given": ["Mara"], "family": "Popescu"}],
                    },
                },
                {
                    "fullUrl": "urn:uuid:alg-low",
                    "resource": {
                        "resourceType": "AllergyIntolerance",
                        "id": "alg-low",
                        "clinicalStatus": {"coding": [{"code": "active"}]},
                        "criticality": "low",
                        "code": {"text": "Latex"},
                        "patient": {"reference": "urn:uuid:pat-allergy"},
                        "recordedDate": "2024-05-01T10:00:00Z",
                    },
                },
                {
                    "fullUrl": "urn:uuid:alg-high",
                    "resource": {
                        "resourceType": "AllergyIntolerance",
                        "id": "alg-high",
                        "clinicalStatus": {"coding": [{"code": "active"}]},
                        "criticality": "high",
                        "code": {"text": "Penicillin G"},
                        "patient": {"reference": "urn:uuid:pat-allergy"},
                        "reaction": [{"manifestation": [{"text": "Anaphylaxis"}]}],
                        "recordedDate": "2023-02-01T10:00:00Z",
                    },
                },
            ],
        }
        created = self.engine.upload_bundle("allergy_sort.json", json.dumps(bundle).encode("utf-8"))
        snap_u = self.engine.get_patient_snapshot(created["patient_id"])
        self.assertEqual(snap_u["identity"]["source"], "Uploaded")
        self.assertFalse(snap_u["allergies"]["verified_zero"])
        self.assertEqual(snap_u["allergies"]["total_count"], 2)
        self.assertEqual(snap_u["allergies"]["items"][0]["label"], "Penicillin G")
        self.assertEqual(snap_u["allergies"]["items"][0]["criticality"], "high")
        self.assertEqual(snap_u["allergies"]["items"][0]["reaction"], "Anaphylaxis")
        self.assertEqual(snap_u["allergies"]["items"][1]["label"], "Latex")

    def test_temporal_series_ui_block_decimal_deltas_roles_and_collisions(self):
        res = self.engine.stream_query(
            "stanley",
            "What are the earliest and latest blood creatinine values (LOINC 38483-4), their exact difference, and any same-timestamp collisions?",
            mode="router_preview",
            budget="adaptive",
        )
        blocks = res.get("ui_blocks") or []
        chart_blocks = [b for b in blocks if b["type"] == "temporal_series_chart"]
        self.assertGreater(len(chart_blocks), 0)

        chart = chart_blocks[0]
        self.assertGreater(len(chart["series"]), 0)
        s0 = chart["series"][0]
        self.assertEqual(s0["code"], "38483-4")
        self.assertGreater(len(s0["points"]), 2)
        self.assertEqual(s0["points"][0]["role"], "Earliest")
        self.assertEqual(s0["points"][0]["delta_from_earliest"], "0")
        self.assertIn(s0["points"][-1]["role"], {"Latest", "Same-Time Collision"})
        self.assertTrue(s0["points"][0]["pointer"].startswith("/entry/"))
        self.assertTrue(bool(s0["points"][0]["verbalized"]))
        self.assertGreater(len(s0["collisions"]), 0)
        self.assertTrue(any(p["role"] == "Same-Time Collision" for p in s0["points"]))

        # Proof certificates block must always accompany v15 execution
        cert_blocks = [b for b in blocks if b["type"] == "proof_certificates"]
        self.assertEqual(len(cert_blocks), 1)
        self.assertGreater(len(cert_blocks[0]["certificates"]), 0)

    def test_dual_series_blood_pressure_component_panel(self):
        bp_bundle = {
            "resourceType": "Bundle",
            "type": "collection",
            "entry": [
                {
                    "fullUrl": "urn:uuid:bp-pat",
                    "resource": {
                        "resourceType": "Patient",
                        "id": "bp-pat",
                        "gender": "male",
                        "birthDate": "1965-01-10",
                        "name": [{"given": ["Ion"], "family": "Radu"}],
                    },
                },
                {
                    "fullUrl": "urn:uuid:bp-1",
                    "resource": {
                        "resourceType": "Observation",
                        "id": "bp-1",
                        "status": "final",
                        "code": {"coding": [{"system": "http://loinc.org", "code": "85354-9", "display": "Blood Pressure"}]},
                        "subject": {"reference": "urn:uuid:bp-pat"},
                        "effectiveDateTime": "2024-01-10T08:00:00Z",
                        "component": [
                            {
                                "code": {"coding": [{"system": "http://loinc.org", "code": "8480-6", "display": "Systolic Blood Pressure"}]},
                                "valueQuantity": {"value": 122, "unit": "mm[Hg]", "code": "mm[Hg]"},
                            },
                            {
                                "code": {"coding": [{"system": "http://loinc.org", "code": "8462-4", "display": "Diastolic Blood Pressure"}]},
                                "valueQuantity": {"value": 78, "unit": "mm[Hg]", "code": "mm[Hg]"},
                            },
                        ],
                    },
                },
                {
                    "fullUrl": "urn:uuid:bp-2",
                    "resource": {
                        "resourceType": "Observation",
                        "id": "bp-2",
                        "status": "final",
                        "code": {"coding": [{"system": "http://loinc.org", "code": "85354-9", "display": "Blood Pressure"}]},
                        "subject": {"reference": "urn:uuid:bp-pat"},
                        "effectiveDateTime": "2025-06-15T09:30:00Z",
                        "component": [
                            {
                                "code": {"coding": [{"system": "http://loinc.org", "code": "8480-6", "display": "Systolic Blood Pressure"}]},
                                "valueQuantity": {"value": 134, "unit": "mm[Hg]", "code": "mm[Hg]"},
                            },
                            {
                                "code": {"coding": [{"system": "http://loinc.org", "code": "8462-4", "display": "Diastolic Blood Pressure"}]},
                                "valueQuantity": {"value": 84, "unit": "mm[Hg]", "code": "mm[Hg]"},
                            },
                        ],
                    },
                },
            ],
        }
        created = self.engine.upload_bundle("bp_panel.json", json.dumps(bp_bundle).encode("utf-8"))
        state = self.engine.get_patient_state(created["patient_id"])
        trace = [
            {
                "op": "TEMPORAL_SERIES",
                "tool": "temporal_extremes",
                "cert_id": "#cert_1",
                "series": state["graph"].series_list,
            }
        ]
        blocks = build_ui_blocks(state, trace, None, [1, 2])
        charts = [b for b in blocks if b["type"] == "temporal_series_chart"]
        self.assertEqual(len(charts), 1)
        bp_chart = charts[0]
        self.assertTrue(bp_chart["is_multi_series"])
        self.assertEqual(len(bp_chart["series"]), 2)
        self.assertEqual([s["code"] for s in bp_chart["series"]], ["8480-6", "8462-4"])
        by_code = {s["code"]: s for s in bp_chart["series"]}
        self.assertEqual(by_code["8480-6"]["signed_delta"], "+12")
        self.assertEqual(by_code["8462-4"]["signed_delta"], "+6")
        self.assertEqual(by_code["8480-6"]["points"][1]["pointer"], "/entry/2/resource/component/0/valueQuantity/value")
        self.assertEqual(by_code["8462-4"]["points"][1]["pointer"], "/entry/2/resource/component/1/valueQuantity/value")

    def test_active_snapshot_and_episode_timeline_and_verified_absence_blocks(self):
        # 1. ACTIVE_SNAPSHOT block
        sum_res = self.engine.stream_query(
            "stanley",
            "Provide a comprehensive clinical summary of active conditions, medications, allergies, and recent encounters.",
            mode="router_preview",
            budget="adaptive",
        )
        sum_blocks = sum_res.get("ui_blocks") or []
        snap_blocks = [b for b in sum_blocks if b["type"] == "active_snapshot_card"]
        self.assertEqual(len(snap_blocks), 1)
        sections = snap_blocks[0]["sections"]
        self.assertTrue(
            len(sections["conditions"]) > 0
            or len(sections["medications"]) > 0
            or len(sections["encounters"]) > 0
        )

        # 2. NEIGHBORHOOD -> episode_timeline block
        state = self.engine.get_patient_state("stanley")
        cond_idx = next(i for i, n in state["graph"].nodes.items() if n.resource_type == "Condition")
        nbr = state["graph"].neighborhood([cond_idx], max_hops=2, max_nodes=40)
        ep_blocks = build_ui_blocks(
            state,
            [
                {
                    "op": "NEIGHBORHOOD",
                    "tool": "join_references",
                    "cert_id": "#cert_1",
                    "params": {"resolved_seeds": [f"e{cond_idx}"]},
                    "matched_entries": nbr["entries"],
                }
            ],
            None,
            nbr["entries"],
        )
        ep_cards = [b for b in ep_blocks if b["type"] == "episode_timeline"]
        self.assertEqual(len(ep_cards), 1)
        self.assertGreater(len(ep_cards[0]["seeds"]), 0)
        self.assertGreater(len(ep_cards[0]["episodes"]), 0)

        # 3. VERIFIED_ABSENCE #cert_N proof pill + citation preview
        abs_res = self.engine.stream_query(
            "stanley",
            "Has the patient ever been prescribed clozapine or lithium, and are any allergies recorded?",
            mode="router_preview",
            budget="adaptive",
        )
        cert_blocks = [b for b in (abs_res.get("ui_blocks") or []) if b["type"] == "proof_certificates"]
        self.assertEqual(len(cert_blocks), 1)
        certs = cert_blocks[0]["certificates"]
        self.assertTrue(any(c["status"] == "VERIFIED_ABSENCE" for c in certs))
        previews = build_citation_previews(
            state,
            {
                "claims": [
                    {
                        "text": "0 matching clozapine records were found.",
                        "citations": [{"id": certs[0]["cert_id"], "pointer": f"{certs[0]['cert_id']}/status"}],
                    }
                ]
            },
            abs_res.get("certificate"),
            abs_res.get("verification"),
        )
        self.assertIn(certs[0]["cert_id"], previews)
        self.assertEqual(previews[certs[0]["cert_id"]]["kind"], "certificate")


if __name__ == "__main__":
    unittest.main()
