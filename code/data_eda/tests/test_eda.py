import importlib.util
import json
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("tiktoken") and importlib.util.find_spec("matplotlib"),
                     "Install requirements.txt for EDA checks")
class EdaTests(unittest.TestCase):
    def test_counts_and_discrepancy_against_published_source(self):
        from data_eda.eda import analyze_patient
        import tiktoken
        case = json.loads(Path("data_eda/config/cases/stanley.json").read_text())
        document = json.loads(Path(case["source_path"]).read_text())
        enc = tiktoken.get_encoding("cl100k_base")
        result = analyze_patient(document, lambda text: len(enc.encode_ordinary(text)))
        self.assertEqual(sum(result["resources"].values()), 587)
        self.assertEqual(result["resources"]["Observation"], 265)
        self.assertEqual(result["quality"]["observations"], 265)
        self.assertEqual(result["quality"]["decoded_plaintext_attachments"], 24)
        creatinine = result["codes"][("http://loinc.org", "38483-4")]
        self.assertEqual(creatinine["count"], 12)
        self.assertEqual(len(creatinine["times"]), 11)
        collision = next(c for c in result["collisions"] if c["observations"][0]["entry"] == 169)
        self.assertEqual(collision["kind"], "different_values")
        self.assertEqual(collision["observations"], [{"entry": 169, "value": 2.5828}, {"entry": 192, "value": 1.33}])

    def test_lossless_minification_and_literal_special_token_text(self):
        from data_eda.eda import compact, dated, distribution
        import tiktoken
        document = {"text": "é <|endoftext|>", "value": 1.27, "list": [None, True]}
        self.assertEqual(json.loads(compact(document)), document)
        self.assertGreater(len(tiktoken.get_encoding("cl100k_base").encode_ordinary(compact(document))), 0)
        self.assertIsNone(dated("2020"))
        self.assertIsNone(dated("2020-01-01T00:00:00"))
        self.assertEqual(dated("2020-01-01T01:00:00+01:00"), dated("2020-01-01T00:00:00Z"))
        self.assertEqual(distribution(range(1, 11)), {"min": 1, "median": 5.5, "p90_nearest_rank": 9, "max": 10})
