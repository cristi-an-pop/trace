import base64
import copy
import importlib.util
import json
import unittest
from pathlib import Path

from data_eda.evidence import Snapshot
from data_eda.normalize import (
    BILLING_ADMIN_TYPES,
    SUPPORTED_V2,
    expand_compressed,
    project,
    render_compressed,
    render_units,
    verify_projection,
)


class ProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        case = json.loads(Path("data_eda/config/cases/stanley.json").read_text())
        cls.snapshot = Snapshot(case["source_path"], case["source_sha256"])
        cls.projection = project(cls.snapshot)

    def test_complete_coverage_partition_and_preserved_values(self):
        p = self.projection
        included = {u["entry_index"] for u in p["units"]}
        excluded = {int(e["pointer"].split('/')[2]) for e in p["coverage"]["excluded_resources"]}
        self.assertFalse(included & excluded)
        self.assertEqual(included | excluded, set(range(587)))
        self.assertGreater(verify_projection(self.snapshot, p), 0)
        by_index = {u["entry_index"]: u for u in p["units"]}
        self.assertEqual(by_index[169]["fields"]["valueQuantity"]["value"], 2.5828)
        self.assertEqual(by_index[192]["fields"]["valueQuantity"]["value"], 1.33)
        self.assertEqual(by_index[577]["fields"]["status"], "active")
        # Preserve complex fields, not just scalar measurements.
        for u in p["units"]:
            r = self.snapshot.entries[u["entry_index"]]["resource"]
            for field in ("component", "valueCodeableConcept", "dosageInstruction", "medicationReference"):
                if field in r:
                    self.assertEqual(u["fields"][field], r[field])

    def test_altered_projection_or_coverage_detected(self):
        for key in ("units", "coverage"):
            p = copy.deepcopy(self.projection)
            if key == "units":
                p["units"].pop()
            else:
                p["coverage"]["excluded_resources"].pop()
            with self.assertRaises(ValueError):
                verify_projection(self.snapshot, p)

    def test_rendered_ids_and_review_scope_resolve(self):
        units = self.projection["units"]
        rows = [json.loads(line) for line in render_units(units).splitlines()]
        self.assertEqual(len(rows), len(units))
        by_index = {u["entry_index"]: u for u in units}
        seed = json.loads(Path("data_eda/tests/fixtures/review-seed.json").read_text())
        self.assertEqual(seed["status"], "assistant_proposed_not_human_reviewed")
        for card in seed["cards"]:
            for i in card["direct_evidence_entries"] + card["selection_scope_entries"]:
                self.assertIn(i, by_index)
        active = [u["entry_index"] for u in units if u["fields"]["resourceType"] == "MedicationRequest" and u["fields"]["status"] == "active"]
        self.assertEqual(active, [577])

    def test_v2_projection_covers_17_clinical_types_and_decodes_docrefs(self):
        p = project(self.snapshot, schema="v2")
        self.assertEqual(p["schema"], "structured-projection-v2")
        self.assertEqual(len(SUPPORTED_V2), 17)
        self.assertFalse(SUPPORTED_V2 & BILLING_ADMIN_TYPES)
        included = {u["entry_index"] for u in p["units"]}
        excluded = {int(e["pointer"].split("/")[2]) for e in p["coverage"]["excluded_resources"]}
        self.assertFalse(included & excluded)
        self.assertEqual(included | excluded, set(range(587)))
        self.assertEqual(set(p["coverage"]["excluded_counts"]), BILLING_ADMIN_TYPES)
        docref_atts = sum(
            len(u.get("decoded_attachments", []))
            for u in p["units"]
            if u["fields"]["resourceType"] == "DocumentReference"
        )
        diag_atts = sum(
            len(u.get("decoded_attachments", []))
            for u in p["units"]
            if u["fields"]["resourceType"] == "DiagnosticReport"
        )
        self.assertEqual(docref_atts, 24)
        self.assertEqual(diag_atts, 24)
        self.assertEqual(p["coverage"]["decoded_attachments_count"], 48)
        self.assertEqual(p["coverage"]["raw_bundle_type_counts"]["DiagnosticReport"], 63)
        self.assertGreater(verify_projection(self.snapshot, p), 0)

        tampered = copy.deepcopy(p)
        docref = next(u for u in tampered["units"] if u.get("decoded_attachments"))
        docref["decoded_attachments"][0]["text"] += " tampered"
        with self.assertRaises(ValueError):
            verify_projection(self.snapshot, tampered)

    def test_lossless_compression_roundtrip_and_savings(self):
        p = project(self.snapshot, schema="v2")
        compressed = render_compressed(p["units"])
        expanded = expand_compressed(compressed)
        self.assertEqual(len(expanded["units"]), len(p["units"]))
        self.assertIsNotNone(expanded["patient_ref"])
        by_id = {u["id"]: u for u in p["units"]}
        med_reqs_checked = 0
        for item in expanded["units"]:
            orig = by_id[item["id"]]
            orig_fields = orig["fields"]
            exp_fields = item["fields"]
            if orig_fields["resourceType"] == "MedicationRequest":
                self.assertIn("requester", exp_fields)
                med_reqs_checked += 1
            for key, orig_val in orig_fields.items():
                if key == "subject" and key not in exp_fields:
                    self.assertEqual(orig_val, {"reference": expanded["patient_ref"]})
                elif orig_fields["resourceType"] == "DocumentReference" and key == "content":
                    decoded_by_idx = {
                        int(a["field"].split("/")[1]): a["text"]
                        for a in orig.get("decoded_attachments", [])
                    }
                    for k, content_item in enumerate(orig_val):
                        if k in decoded_by_idx:
                            raw_b64 = content_item["attachment"]["data"]
                            self.assertEqual(
                                base64.b64decode(raw_b64, validate=True).decode("utf-8"),
                                exp_fields["content"][k]["attachment"]["data"],
                            )
                        else:
                            self.assertEqual(exp_fields["content"][k], content_item)
                elif orig_fields["resourceType"] == "DiagnosticReport" and key == "presentedForm":
                    decoded_pf_by_idx = {
                        int(a["field"].split("/")[1]): a["text"]
                        for a in orig.get("decoded_attachments", [])
                        if a["field"].startswith("presentedForm/")
                    }
                    for k, pf_item in enumerate(orig_val):
                        if k in decoded_pf_by_idx:
                            raw_b64 = pf_item["data"]
                            self.assertEqual(
                                base64.b64decode(raw_b64, validate=True).decode("utf-8"),
                                exp_fields["presentedForm"][k]["data"],
                            )
                        else:
                            self.assertEqual(exp_fields["presentedForm"][k], pf_item)
                else:
                    self.assertEqual(exp_fields[key], orig_val)
        self.assertEqual(med_reqs_checked, 7)
        if importlib.util.find_spec("tiktoken"):
            import tiktoken

            enc = tiktoken.get_encoding("cl100k_base")
            v2_jsonl_tok = len(enc.encode_ordinary(render_units(p["units"])))
            v2_comp_tok = len(enc.encode_ordinary(compressed))
            self.assertLess(v2_comp_tok, v2_jsonl_tok)
