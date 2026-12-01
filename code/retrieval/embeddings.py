import hashlib
import importlib.metadata
import json
import time

from .retrieval import token_count
from data_eda.serialization import fingerprint


def build_identity(texts, spec, config, source_hash):
    return {
        "model": spec,
        "texts_sha256": fingerprint(texts),
        "source_sha256": source_hash,
        "device": config["device"],
        "dtype": config["dtype"],
        "batch_size": config["batch_size"],
        "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "numpy")},
    }


def _load_cached(texts, spec, name, config, source_hash, cache):
    import numpy as np

    if cache is None or source_hash is None:
        return None
    identity = build_identity(texts, spec, config, source_hash)
    key = fingerprint(identity)
    target = cache / (name + "-" + key + ".npz")
    metadata = target.with_suffix(".json")
    if target.exists() and metadata.exists():
        meta = json.loads(metadata.read_text())
        if meta["identity"] != identity or meta["array_sha256"] != hashlib.sha256(target.read_bytes()).hexdigest():
            raise ValueError("Embedding cache integrity mismatch")
        vectors = np.load(target, allow_pickle=False)["vectors"]
        if vectors.shape != (len(texts), spec["dimensions"]) or not np.isfinite(vectors).all():
            raise ValueError("Invalid cached embedding array")
        return vectors, {**meta, "cache_hit": True}
    return None


class EmbeddingModel:
    """In-memory cached dense encoder preserving Seminar 4 cache identity and pooling."""

    def __init__(self, spec, tokenizer, name, config):
        import torch
        from transformers import AutoModel

        self.spec = spec
        self.tokenizer = tokenizer
        self.name = name
        self.config = config
        self.device = config["device"]
        if self.device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS unavailable; explicitly choose CPU and record the changed backend")
        torch.manual_seed(0)
        start = time.perf_counter()
        print(f"Loading {spec['repo_id']} at pinned revision on {self.device}…", flush=True)
        self.model = AutoModel.from_pretrained(
            spec["repo_id"],
            revision=spec["revision"],
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.float32,
            attn_implementation="eager",
        ).to(self.device).eval()
        if hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = False
        self.load_seconds = time.perf_counter() - start
        self._encoded_once = False
        self.tokenizer.padding_side = "left" if name == "qwen" else "right"

    def encode(self, texts, source_hash=None, cache=None):
        import numpy as np
        import torch

        cached = _load_cached(texts, self.spec, self.name, self.config, source_hash, cache)
        if cached is not None:
            return cached
        if not texts:
            empty = np.empty((0, self.spec["dimensions"]), dtype=np.float32)
            return empty, {
                "load_seconds": 0.0 if self._encoded_once else self.load_seconds,
                "encoding_seconds": 0.0,
                "inputs": 0,
                "dimensions": self.spec["dimensions"],
                "cache_hit": False,
                "model_reused": self._encoded_once,
            }
        self.tokenizer.padding_side = "left" if self.name == "qwen" else "right"
        batches = []
        start = time.perf_counter()
        batch_size = self.config["batch_size"]
        max_tokens = self.config["encoder_max_tokens"][self.name]
        with torch.inference_mode():
            for offset in range(0, len(texts), batch_size):
                batch = texts[offset:offset + batch_size]
                if any(token_count(self.tokenizer, text) > max_tokens for text in batch):
                    raise ValueError("Refusing oversized encoder input")
                inputs = self.tokenizer(batch, padding=True, truncation=False, return_tensors="pt").to(self.device)
                hidden = self.model(**inputs).last_hidden_state
                if self.name == "qwen":
                    pooled = hidden[:, -1, :]
                else:
                    mask = inputs["attention_mask"].unsqueeze(-1)
                    pooled = (hidden * mask).sum(1) / mask.sum(1)
                vectors = torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy()
                if not np.isfinite(vectors).all():
                    raise ValueError("Nonfinite embeddings")
                batches.append(vectors)
                if len(texts) > batch_size and offset % 80 == 0:
                    print(f"{self.name}: {min(offset + len(batch), len(texts))}/{len(texts)} inputs", flush=True)
        elapsed = time.perf_counter() - start
        result = np.concatenate(batches)
        if result.shape != (len(texts), self.spec["dimensions"]):
            raise ValueError("Unexpected embedding shape")
        effective_load = 0.0 if self._encoded_once else self.load_seconds
        meta = {
            "load_seconds": effective_load,
            "encoding_seconds": elapsed,
            "inputs": len(texts),
            "dimensions": result.shape[1],
            "cache_hit": False,
            "model_reused": self._encoded_once,
        }
        self._encoded_once = True
        if cache is not None and source_hash is not None:
            identity = build_identity(texts, self.spec, self.config, source_hash)
            key = fingerprint(identity)
            target = cache / (self.name + "-" + key + ".npz")
            metadata = target.with_suffix(".json")
            cache.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target, vectors=result)
            meta = {
                "identity": identity,
                "array_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                **meta,
            }
            metadata.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
        return result, meta

    def close(self):
        import torch

        if getattr(self, "model", None) is not None:
            del self.model
            self.model = None
        if self.device == "mps":
            torch.mps.empty_cache()


def embed(texts, spec, tokenizer, name, config, source_hash, cache, model=None):
    cached = _load_cached(texts, spec, name, config, source_hash, cache)
    if cached is not None:
        return cached
    if model is not None:
        return model.encode(texts, source_hash=source_hash, cache=cache)
    owned = EmbeddingModel(spec, tokenizer, name, config)
    try:
        return owned.encode(texts, source_hash=source_hash, cache=cache)
    finally:
        owned.close()
