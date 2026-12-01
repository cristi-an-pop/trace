import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from data_eda.evidence import Snapshot, build_pack, compare, pointer_get, verify_pack


class PointerTests(unittest.TestCase):
    def test_rfc6901_escaping_and_invalid_array_indices(self):
        doc = {"a/b": {"~key": [42]}}
        self.assertEqual(pointer_get(doc, "/a~1b/~0key/0"), 42)
        self.assertIs(pointer_get(doc, ""), doc)
        for pointer in ("/a~1b/~0key/-1", "/a~1b/~0key/00", "/bad~2", "a"):
            with self.subTest(pointer=pointer), self.assertRaises(ValueError):
                pointer_get(doc, pointer)


class PublishedBundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = json.loads(Path("data_eda/config/cases/stanley.json").read_text())
        if not Path(cls.case["source_path"]).exists():
            raise RuntimeError("Download published data first: python -m data_eda.dataset")
        cls.snapshot = Snapshot(cls.case["source_path"], cls.case["source_sha256"])
        cls.pack = build_pack(cls.snapshot, cls.case["query"])

    def test_published_series_and_independently_inspected_endpoints(self):
        self.assertEqual(len(self.pack["evidence"]), 12)
        self.assertEqual(self.pack["coverage"]["excluded_matching_observations"], [])
        claim = self.pack["endpoint_comparison"]
        self.assertEqual(claim["evidence_ids"], ["e53", "e559"])
        self.assertEqual(claim["delta"], "1.3791")
        self.assertEqual(self.pack["evidence"][0]["value"], "1.27")
        self.assertEqual(self.pack["evidence"][-1]["value"], "2.6491")
        self.assertEqual(verify_pack(self.pack)["status"], "passed")

    def test_real_same_time_discrepancy_is_preserved(self):
        conflicts = self.pack["discrepancies"]
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0]["evidence_ids"], ["e169", "e192"])
        self.assertEqual(conflicts[0]["time"], "2021-01-03T16:12:51+00:00")
        by_id = {e["id"]: e for e in self.pack["evidence"]}
        self.assertEqual([by_id[e]["value"] for e in conflicts[0]["evidence_ids"]], ["2.5828", "1.33"])

    def test_endpoint_collision_refuses_arbitrary_choice(self):
        # A subset of actual extracted evidence, never a modified patient record.
        series = [e for e in self.pack["evidence"] if e["entry_index"] >= 169]
        self.assertEqual(compare(series)["status"], "insufficient")

    def test_mixed_units_patient_or_context_refused(self):
        # Corrupt derived evidence objects only; source records remain unchanged.
        for key, value in (("unit_code", "umol/L"), ("patient_entry", -1),
                           ("comparison_context", {"method": "different"})):
            series = copy.deepcopy(self.pack["evidence"])
            series[-1][key] = value
            with self.subTest(key=key):
                self.assertEqual(compare(series)["status"], "insufficient")

    def test_missing_ambiguous_and_wrong_type_reference(self):
        snapshot = Snapshot(self.case["source_path"], self.case["source_sha256"])
        url = self.case["query"]["patient_full_url"]
        for reference, kind in (("urn:uuid:missing", "Patient"), (url, "Encounter")):
            with self.assertRaises(ValueError):
                snapshot.resolve(reference, kind)
        snapshot.by_url[url].append(0)  # Corrupt index only, not patient data.
        with self.assertRaises(ValueError):
            snapshot.resolve(url, "Patient")

    def test_wrong_query_patient_is_not_silently_accepted(self):
        query = dict(self.case["query"], patient_full_url="urn:uuid:other-patient")
        with self.assertRaises(ValueError):
            build_pack(self.snapshot, query)

    def test_tampered_claim_pointer_or_graph_detected(self):
        for kind in ("claim", "pointer", "graph"):
            pack = copy.deepcopy(self.pack)
            if kind == "claim":
                pack["endpoint_comparison"]["delta"] = "0"
            elif kind == "pointer":
                pack["evidence"][0]["fields"]["valueQuantity/value"]["value"] = 0
            else:
                pack["graph"]["edges"].pop()
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                verify_pack(pack)

    def test_changed_serialization_fails_snapshot_hash(self):
        # Append whitespace in an ephemeral copy; no clinical content is changed.
        with TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.json"
            path.write_bytes(Path(self.case["source_path"]).read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify_pack(self.pack, path)

    def test_graph_edges_resolve_and_unrelated_observations_not_cited(self):
        nodes = {n["id"] for n in self.pack["graph"]["nodes"]}
        for edge in self.pack["graph"]["edges"]:
            self.assertIn(edge["source"], nodes)
            self.assertIn(edge["target"], nodes)
        for e in self.pack["evidence"]:
            self.assertEqual(e["code"], "38483-4")
        self.assertEqual(len([n for n in self.pack["graph"]["nodes"] if n["kind"] == "evidence"]), 12)


if __name__ == "__main__":
    unittest.main()
