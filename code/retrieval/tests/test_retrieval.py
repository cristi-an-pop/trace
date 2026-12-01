import copy
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from data_eda.evidence import Snapshot
from data_eda.normalize import project, render_compressed, render_units
from data_eda.split import assignment
from retrieval.embeddings import EmbeddingModel, embed
from retrieval.retrieval import (
    BM25,
    build_encoder_units,
    evidence_metrics,
    exact_order,
    pack_resources,
    rank_resources,
    typed_dependencies,
    verify_encoder_units,
)


class CharacterTokenizer:
    """Deterministic test boundary; actual pinned tokenizers are checked in the run."""
    def encode(self, text, add_special_tokens=True, **kwargs):
        return list(text) + ([0, 0] if add_special_tokens else [])


class SpyTokenizer(CharacterTokenizer):
    def __init__(self):
        self.calls = 0

    def encode(self, text, add_special_tokens=True, **kwargs):
        self.calls += 1
        return super().encode(text, add_special_tokens=add_special_tokens, **kwargs)


class NonAdditiveTokenizer:
    """Simulates rare BPE boundary splits where joining adds tokens beyond sum of parts."""
    def encode(self, text, add_special_tokens=False, **kwargs):
        base = len(text)
        joins = text.count("\n") * 50
        return [0] * (base + joins)


class DummyBatch(dict):
    def to(self, device):
        return self


class DummyTokenizer:
    def __init__(self):
        self.padding_side = "right"

    def encode(self, text, add_special_tokens=True, **kwargs):
        return [1] * (len(text.split()) + (2 if add_special_tokens else 0))

    def __call__(self, batch, padding=True, truncation=False, return_tensors="pt"):
        max_len = max(len(t.split()) + 1 for t in batch)
        input_ids = []
        mask = []
        for t in batch:
            toks = [len(w) + (i + 1) for i, w in enumerate(t.split())]
            pad = max_len - len(toks)
            if self.padding_side == "left":
                input_ids.append([0] * pad + toks)
                mask.append([0] * pad + [1] * len(toks))
            else:
                input_ids.append(toks + [0] * pad)
                mask.append([1] * len(toks) + [0] * pad)
        return DummyBatch({
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        })


class DummyEncoder(torch.nn.Module):
    def __init__(self, dims=1024):
        super().__init__()
        self.dims = dims
        self.config = types.SimpleNamespace(use_cache=True)

    def forward(self, input_ids, attention_mask):
        bsz, seqlen = input_ids.shape
        out = torch.zeros((bsz, seqlen, self.dims), dtype=torch.float32)
        for b in range(bsz):
            for s in range(seqlen):
                val = float(input_ids[b, s].item()) + 1.0
                out[b, s, 0] = val
                out[b, s, 1] = (b + 1) * 0.5 + s
        return types.SimpleNamespace(last_hidden_state=out)


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        case = json.loads(Path("data_eda/config/cases/stanley.json").read_text())
        cls.snapshot = Snapshot(case["source_path"], case["source_sha256"])
        cls.projection = project(cls.snapshot)
        cls.cards = json.loads(Path("data_eda/tests/fixtures/review-seed.json").read_text())["cards"]

    def test_patient_assignment_reproduces_and_is_patient_disjoint(self):
        inventory = json.loads(Path(".context/datasets/synthea-sample/patients.json").read_text())
        config = json.loads(Path("data_eda/config/split.json").read_text())
        frozen = json.loads(Path("data_eda/config/patient-splits.json").read_text())
        result = assignment(list(reversed(inventory)), config, frozen["forced_development"][0])
        self.assertEqual(result["patients"], frozen["patients"])
        development = {p["patient_id"] for p in result["patients"] if p["split"] == "development"}
        evaluation = {p["patient_id"] for p in result["patients"] if p["split"] == "evaluation"}
        self.assertEqual((len(development), len(evaluation)), (80, 32))
        self.assertFalse(development & evaluation)
        self.assertIn(frozen["forced_development"][0], development)

    def test_fragment_boundaries_and_source_tampering(self):
        projection = copy.deepcopy(self.projection)
        projection["units"] = [u for u in projection["units"] if u["entry_index"] in (169, 192, 577)]
        tokenizers = {"test": CharacterTokenizer()}
        units = build_encoder_units(projection, tokenizers, {"test": 700})
        self.assertGreater(len(units["fragments"]), len(projection["units"]))
        self.assertGreater(verify_encoder_units(self.snapshot, projection, units, tokenizers), 0)
        values = [locator["value"] for f in units["fragments"] for locator in f["locators"]]
        self.assertIn(2.5828, values)
        self.assertIn(1.33, values)
        altered = copy.deepcopy(units)
        altered["fragments"][0]["text"] += " altered"
        with self.assertRaises(ValueError):
            verify_encoder_units(self.snapshot, projection, altered, tokenizers)
        tiny = build_encoder_units(projection, tokenizers, {"test": 5})
        self.assertTrue(tiny["oversized_atoms"])
        self.assertEqual(tiny["fragments"], [])

    def test_query_only_control_finds_codes_and_explicit_links(self):
        resources = self.projection["units"]
        order = exact_order(self.cards[0]["question"], resources, self.snapshot)
        self.assertEqual(set(order[:12]), set(self.cards[0]["selection_scope_entries"]))
        order = exact_order(self.cards[4]["question"], resources, self.snapshot)
        self.assertEqual(set(order[:2]), {559, 556})
        # BM25 uses source text, not an answer/evidence-index list.
        texts = [json.dumps(u["fields"]) for u in resources]
        scores = BM25(texts).scores("38483-4 creatinine")
        fragments = [{"entry_index": u["entry_index"]} for u in resources]
        order = rank_resources(fragments, scores)
        self.assertEqual(set(order[:12]), set(self.cards[0]["selection_scope_entries"]))

    def test_whole_resource_budget_and_completeness(self):
        tokenizer = CharacterTokenizer()
        resources = [u for u in self.projection["units"] if u["entry_index"] in (169, 192)]
        pack = pack_resources([169, 192], resources, tokenizer, 1400)
        self.assertLessEqual(pack["tokens"], 1400)
        self.assertEqual(len(pack["entries"]), 1)
        rows = [json.loads(line) for line in pack["text"].splitlines()]
        self.assertEqual(len(rows), 1)
        metrics = evidence_metrics(pack["entries"], [169, 192], [169, 192])
        self.assertEqual(metrics["direct_recall"], .5)
        self.assertFalse(metrics["direct_complete"])

    def test_typed_closure_charges_dependencies_and_rejects_bad_links(self):
        resources = [u for u in self.projection["units"] if u["entry_index"] in (559, 556)]
        by_id = {u["entry_index"]: u for u in resources}
        tokenizer = CharacterTokenizer()
        required = len(render_units([by_id[559], by_id[556]]))
        small = pack_resources([559, 556], resources, tokenizer, required - 1, "typed_closure", self.snapshot)
        self.assertNotIn(559, small["entries"])
        full = pack_resources([559, 556], resources, tokenizer, required, "typed_closure", self.snapshot)
        self.assertEqual(full["entries"], [559, 556])
        self.assertEqual(full["tokens"], required)
        self.assertEqual(full["skipped_for_budget"], [])
        altered = copy.deepcopy(resources)
        next(u for u in altered if u["entry_index"] == 559)["fields"]["encounter"]["reference"] = "missing"
        invalid = pack_resources([559, 556], altered, tokenizer, required, "typed_closure", self.snapshot)
        self.assertEqual(invalid["rejected_invalid_dependencies"], [559])
        self.assertNotIn(559, invalid["entries"])

    def test_medication_and_encounter_edges_resolve_without_query_labels(self):
        case = json.loads(Path("retrieval/tests/fixtures/darin-source.json").read_text())
        snapshot = Snapshot(case["source_path"], case["source_sha256"])
        dependencies, invalid = typed_dependencies(project(snapshot)["units"], snapshot)
        self.assertEqual(dependencies[730], [718, 729])
        self.assertNotIn(730, invalid)

    def test_prefix_packs_are_nested_and_expose_unused_capacity(self):
        resources = [u for u in self.projection["units"] if u["entry_index"] in (110, 169, 192)]
        order = [110, 169, 192]
        previous = set()
        for budget in (100, 1400, 10000, 20000):
            pack = pack_resources(order, resources, CharacterTokenizer(), budget, "rank_prefix")
            self.assertTrue(previous <= set(pack["entries"]))
            self.assertLessEqual(pack["tokens"], budget)
            previous = set(pack["entries"])
        prefix = pack_resources(order, resources, CharacterTokenizer(), 1400, "rank_prefix")
        baseline = pack_resources(order, resources, CharacterTokenizer(), 1400)
        self.assertEqual(prefix["entries"], [])
        self.assertTrue(baseline["entries"])

    def test_linear_packing_unit_cache_compressed_mode_and_final_guard(self):
        v2_units = project(self.snapshot, schema="v2")["units"]
        subset = v2_units[:20]
        order = [u["entry_index"] for u in subset]
        spy = SpyTokenizer()
        unit_tokens = {}
        pack1 = pack_resources(order, subset, spy, 4000, render_mode="compressed", unit_tokens=unit_tokens)
        first_calls = spy.calls
        self.assertLess(first_calls, 100)
        self.assertEqual(pack1["render_mode"], "compressed")
        self.assertLessEqual(pack1["tokens"], 4000)
        self.assertEqual(
            pack1["text"],
            render_compressed(
                [next(u for u in subset if u["entry_index"] == i) for i in pack1["entries"]],
                patient_ref=pack1.get("patient_ref"),
            ),
        )
        spy.calls = 0
        pack2 = pack_resources(list(reversed(order)), subset, spy, 4000, render_mode="compressed", unit_tokens=unit_tokens)
        self.assertLess(spy.calls, first_calls)
        self.assertLessEqual(pack2["tokens"], 4000)

        # Verify the single final guard handles rare non-additive BPE token merges.
        pair = [u for u in self.projection["units"] if u["entry_index"] in (169, 192)]
        guard_pack = pack_resources([169, 192], pair, NonAdditiveTokenizer(), 1400)
        self.assertLessEqual(guard_pack["tokens"], 1400)
        self.assertEqual(len(guard_pack["entries"]), 1)

    def test_embedding_model_cached_reuse_and_parity(self):
        spec = {"repo_id": "dummy/qwen", "revision": "rev1", "dimensions": 1024}
        config = {"device": "cpu", "dtype": "float32", "batch_size": 4, "encoder_max_tokens": {"qwen": 512}}
        tok = DummyTokenizer()
        with patch("transformers.AutoModel.from_pretrained", return_value=DummyEncoder()) as loader:
            cached = EmbeddingModel(spec, tok, "qwen", config)
            self.assertEqual(loader.call_count, 1)
            with tempfile.TemporaryDirectory() as tmp:
                cache = Path(tmp)
                v1, m1 = embed(["creatinine test"], spec, tok, "qwen", config, "src1", cache, model=cached)
                v2, m2 = embed(["active simvastatin"], spec, tok, "qwen", config, "src1", cache, model=cached)
                self.assertEqual(loader.call_count, 1)
                self.assertFalse(m1["model_reused"])
                self.assertTrue(m2["model_reused"])
                self.assertEqual(m2["load_seconds"], 0.0)
                self.assertEqual(v1.shape, (1, 1024))
                self.assertAlmostEqual(float(np.linalg.norm(v2[0])), 1.0, places=5)

                # Cache hit does not invoke model at all.
                v2_hit, m2_hit = embed(["active simvastatin"], spec, tok, "qwen", config, "src1", cache, model=None)
                self.assertTrue(m2_hit["cache_hit"])
                self.assertEqual(loader.call_count, 1)
                np.testing.assert_allclose(v2, v2_hit)


if __name__ == "__main__":
    unittest.main()
