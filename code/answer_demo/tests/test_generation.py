import copy
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from answer_demo.generation import (
    call_portkey,
    check_answer,
    read_json,
    request_for,
    reserve_attempt,
    validate_response,
    verified_evidence,
    write_new,
)
from data_eda.evidence import Snapshot
from data_eda.normalize import project, render_compressed, render_units


def _synthetic_stanley_orders_pack(case):
    snapshot = Snapshot(case["source_path"], case["source_sha256"])
    by_idx = {u["entry_index"]: u for u in project(snapshot)["units"]}
    entries = [577, 236, 278, 351, 461, 491]
    selected = [by_idx[i] for i in entries]
    text = render_units(selected)
    return {
        "entries": entries,
        "skipped_for_budget": [],
        "text": text,
        "tokens": len(text),
        "source_sha256": snapshot.sha256,
        "source_path": case["source_path"],
    }


class GenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = read_json("answer_demo/config/generation.json")
        cls.case = read_json("data_eda/config/cases/stanley.json")
        mvp_pack = Path("data/mvp/stanley-orders.json")
        cls.pack = read_json(mvp_pack) if mvp_pack.exists() else _synthetic_stanley_orders_pack(cls.case)
        cls.snapshot, cls.selected = verified_evidence(cls.case, cls.pack)

    def answer(self, pointer="/entry/577/resource/status", evidence_id="e577"):
        return json.dumps({
            "claims": [{
                "text": "The supplied order has active status.",
                "citations": [{"evidence_id": evidence_id, "pointer": pointer}],
            }],
            "gaps": [],
        })

    def compact_answer(self, cid="e577", fields=("status",)):
        return json.dumps({
            "claims": [{
                "text": "The supplied order has active status.",
                "citations": [{"id": cid, "fields": list(fields)}],
            }],
            "gaps": [],
        })

    def test_source_tampering_and_unadmitted_fields_rejected(self):
        altered = copy.deepcopy(self.pack)
        altered["text"] = altered["text"].replace('"active"', '"completed"')
        with self.assertRaises(ValueError):
            verified_evidence(self.case, altered)
        for pointer, evidence_id in (("/entry/381/resource/status", "e381"),
                                     ("/entry/577/resource/text", "e577"),
                                     ("/entry/577/resource", "e577"),
                                     ("/entry/491/resource/status", "e577")):
            with self.assertRaises((ValueError, KeyError)):
                check_answer(self.answer(pointer, evidence_id), self.snapshot, self.selected)
        checked = check_answer(self.answer(), self.snapshot, self.selected)
        self.assertEqual(checked["resolved_citations"][0]["value"], "active")
        self.assertEqual(checked["semantic_support"], "not_established_by_pointer_checks")

    def test_compact_citation_expansion_and_rejection(self):
        checked = check_answer(
            self.compact_answer("e577", ["status", "/authoredOn", "medicationCodeableConcept/text"]),
            self.snapshot,
            self.selected,
        )
        self.assertTrue(checked["citation_integrity"])
        self.assertEqual(checked["citations"], 3)
        pointers = [c["pointer"] for c in checked["resolved_citations"]]
        self.assertEqual(
            pointers,
            [
                "/entry/577/resource/status",
                "/entry/577/resource/authoredOn",
                "/entry/577/resource/medicationCodeableConcept/text",
            ],
        )
        self.assertEqual(checked["resolved_citations"][0]["value"], "active")
        self.assertEqual(
            checked["canonical_claims"][0]["citations"],
            [{"evidence_id": "e577", "pointer": p} for p in pointers],
        )
        for bad_cid, bad_fields in (
            ("e381", ["status"]),
            ("e577", []),
            ("e577", [""]),
            ("e577", ["/"]),
            ("e577", ["/entry/577/resource/status"]),
            ("e577", ["entry/577/resource/status"]),
            ("e577", ["evidence_id"]),
            ("e577", ["../status"]),
            ("e577", ["text"]),
        ):
            with self.subTest(bad_cid=bad_cid, bad_fields=bad_fields), self.assertRaises((ValueError, KeyError)):
                check_answer(self.compact_answer(bad_cid, bad_fields), self.snapshot, self.selected)

    def test_compressed_v2_pack_and_docref_citation_verification(self):
        v2_proj = project(self.snapshot, schema="v2")
        docref = next(
            u for u in v2_proj["units"]
            if u["fields"].get("resourceType") == "DocumentReference" and u.get("decoded_attachments")
        )
        patient = next(u for u in v2_proj["units"] if u["fields"]["resourceType"] == "Patient")
        chosen = [patient, docref]
        pack_text = render_compressed(chosen, patient_ref=patient["full_url"])
        pack = {
            "schema": "structured-projection-v2",
            "render_mode": "compressed",
            "patient_ref": patient["full_url"],
            "entries": [u["entry_index"] for u in chosen],
            "skipped_for_budget": [],
            "text": pack_text,
            "tokens": len(pack_text),
            "source_sha256": self.snapshot.sha256,
            "source_path": self.case["source_path"],
        }
        snapshot, selected = verified_evidence(self.case, pack)
        ans = json.dumps({
            "claims": [{
                "text": "Clinical note records no complaints.",
                "citations": [{"id": docref["id"], "fields": ["content/0/attachment/data", "date"]}],
            }],
            "gaps": [],
        })
        checked = check_answer(ans, snapshot, selected)
        self.assertTrue(checked["citation_integrity"])
        self.assertIn("Chief Complaint", checked["resolved_citations"][0]["decoded_value"])

        altered = copy.deepcopy(pack)
        altered["text"] = altered["text"].replace("Chief Complaint", "Altered Complaint")
        with self.assertRaises(ValueError):
            verified_evidence(self.case, altered)

    def test_request_whitelist_has_no_labels_and_enforces_size(self):
        question = "Which orders are active?"
        request = request_for(question, self.pack["text"], self.config)
        payload = json.loads(request["messages"][1]["content"])
        self.assertEqual(payload, {"question": question, "evidence": self.pack["text"]})
        self.assertNotIn("missing_scope", json.dumps(request))
        with self.assertRaises(ValueError):
            request_for(question, "x" * 65536, self.config)

    def test_concurrent_and_interrupted_attempts_cannot_reuse_slot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "attempts").mkdir()
            write_new(root / "manifest.json", {"call_ids": ["first", "second"]})
            def attempt(_):
                try:
                    reserve_attempt(root, "first", {"model": "test"}, self.config)
                    return True
                except FileExistsError:
                    return False
            with ThreadPoolExecutor(max_workers=2) as pool:
                self.assertEqual(sorted(pool.map(attempt, range(2))), [False, True])
            self.assertEqual(read_json(root / "attempts/first/reservation.json")["reserved_usd"], "0.1")
            with self.assertRaises(FileExistsError):
                reserve_attempt(root, "first", {}, self.config)
            with self.assertRaises(ValueError):
                reserve_attempt(root, "extra", {}, self.config)
            with self.assertRaises(ValueError):
                reserve_attempt(root, "second", {}, {**self.config, "total_authorized_usd": 0.1})

    def test_truncation_missing_usage_wrong_model_and_output_limit_fail(self):
        request = {"max_tokens": 128}
        raw = {"model": "gpt-6-luna", "choices": [{"finish_reason": "stop", "message": {"content": self.answer()}}],
               "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}
        _, cost = validate_response(raw, request, self.config)
        self.assertGreater(cost["provider_cost_upper_estimate_usd"], 0)
        self.assertIsNone(cost["account_billed_cost_usd"])
        for mutation in ("truncation", "usage", "model", "limit"):
            bad = copy.deepcopy(raw)
            if mutation == "truncation":
                bad["choices"][0]["finish_reason"] = "length"
            elif mutation == "usage":
                bad["usage"] = None
            elif mutation == "model":
                bad["model"] = "unexpected-fallback"
            else:
                bad["usage"] = {"prompt_tokens": 100, "completion_tokens": 129, "total_tokens": 229}
            with self.assertRaises(ValueError):
                validate_response(bad, request, self.config)

    def test_actual_sdk_transport_does_not_retry_or_send_labels(self):
        import httpx
        import portkey_ai
        factory = portkey_ai.Portkey
        received = []
        def handler(request):
            received.append(json.loads(request.content))
            return httpx.Response(500, json={"error": {"message": "test failure"}})
        transport = httpx.Client(transport=httpx.MockTransport(handler))
        def client(**kwargs):
            return factory(**kwargs, http_client=transport)
        request = request_for("Which orders?", self.pack["text"], self.config)
        with patch.dict("os.environ", {"PORTKEY_API_KEY": "test-key"}), patch.object(portkey_ai, "Portkey", client):
            with self.assertRaises(Exception):
                call_portkey(request, "test-call")
        self.assertEqual(received, [request])


if __name__ == "__main__":
    unittest.main()
