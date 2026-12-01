import hashlib
import json
import time
from pathlib import Path

from data_eda.evidence import Snapshot
from data_eda.normalize import project, render_units
from retrieval.budget import validate_budget
from retrieval.embeddings import EmbeddingModel, embed
from retrieval.retrieval import BM25, pack_resources, rank_resources
from retrieval.router import QueryRouter

from .agent import ContextRouterAgent
from .generation import check_answer, read_json, request_for, verified_evidence, write_new
from .generation_gateway import (
    MODEL,
    call_llm,
    reserve_gateway_attempt,
    resolve_provider_config,
    validate_llm_response,
)


ROOT = Path("outputs/mvp-demo")
RUNTIME = Path("data/mvp/manifest.json")
ROUTER_ARTIFACT = Path("data/router/system1_router.joblib")


def ensure_demo_manifest(root, config, num_slots=None):
    """Initialize an ephemeral runtime manifest on clean clones when outputs/mvp-demo is absent."""
    root_path = Path(root)
    manifest_path = root_path / "manifest.json"
    if manifest_path.exists():
        return read_json(manifest_path)
    (root_path / "attempts").mkdir(parents=True, exist_ok=True)
    slots = int(num_slots if num_slots is not None else config.get("max_calls", 10))
    manifest = {
        "schema": "ephemeral-mvp-demo-v1",
        "call_ids": [f"query-{i:02d}" for i in range(1, slots + 1)],
        "config": config,
    }
    write_new(manifest_path, manifest)
    return manifest


def verify_runtime():
    """Verify the compact runtime independently of archived experiment freezes."""
    manifest = read_json(RUNTIME)
    for path, expected in manifest["files"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Runtime file changed: {path}")
    return manifest


class Workbench:
    def __init__(self, preload_encoder=True):
        import numpy as np
        from transformers import AutoTokenizer

        start = time.perf_counter()
        frozen = verify_runtime()
        self.models = read_json("retrieval/config/models.json")
        self.retrieval = read_json("retrieval/config/retrieval.json")
        self.provider_config = resolve_provider_config()
        self.config = {**read_json("answer_demo/config/generation.json"),
                       "model": MODEL, "max_calls": 10, "prior_reserved_usd": .9}
        specs = {"qwen": self.models["dense_retriever"], "budget": self.models["primary_generation_target"]}
        self.tokenizers = {name: AutoTokenizer.from_pretrained(s["repo_id"], revision=s["revision"], trust_remote_code=False)
                           for name, s in specs.items()}
        self.router = QueryRouter.load(ROUTER_ARTIFACT) if ROUTER_ARTIFACT.exists() else None
        self.patients = {}
        for name, spec in frozen["patients"].items():
            case = read_json(spec["case"])
            snapshot = Snapshot(case["source_path"], case["source_sha256"])
            units = read_json(spec["units"])
            fragments = units["fragments"]
            vectors = np.load(spec["vectors"], allow_pickle=False)["vectors"][:len(fragments)]
            assert vectors.shape == (len(fragments), 1024)
            projection = project(snapshot)
            projection_v2 = project(snapshot, schema="v2")
            raw_tokens = len(self.tokenizers["budget"].encode(Path(case["source_path"]).read_text(), add_special_tokens=False))
            billing_stripped_tokens = len(self.tokenizers["budget"].encode(render_units(projection_v2["units"]), add_special_tokens=False))
            v2_units = projection_v2["units"]
            self.patients[name] = {
                "case": case,
                "snapshot": snapshot,
                "projection": projection,
                "projection_v2": projection_v2,
                "fragments": fragments,
                "vectors": vectors,
                "fragments_v2": [{"entry_index": u["entry_index"]} for u in v2_units],
                "bm25_v2": BM25([render_units([u]) for u in v2_units], **self.retrieval["bm25"]),
                "raw_tokens": raw_tokens,
                "billing_stripped_tokens": billing_stripped_tokens,
                "unit_tokens": {},
                "bm25": BM25([f["text"] for f in fragments], **self.retrieval["bm25"]),
            }
        self.encoder_model = (
            EmbeddingModel(self.models["dense_retriever"], self.tokenizers["qwen"], "qwen", self.retrieval)
            if preload_encoder
            else None
        )
        self.initialization_seconds = time.perf_counter() - start
        manifest = ensure_demo_manifest(ROOT, self.config)
        assert manifest["config"] == self.config

    def ask(self, patient, question, method="agent", budget=4096):
        if patient not in self.patients or method not in {"agent", "qwen", "bm25"}:
            raise ValueError("Choose an available patient and retriever")
        if not isinstance(question, str) or not question.strip() or len(question) > 2000:
            raise ValueError("Question must contain 1–2,000 characters")
        validate_budget(budget)
        submission = {"patient": patient, "question": question, "method": method, "budget": budget}
        target = None
        for call_id in read_json(ROOT / "manifest.json")["call_ids"]:
            try:
                target = reserve_gateway_attempt(ROOT, call_id, submission, self.config)
                break
            except FileExistsError:
                continue
        if target is None:
            raise ValueError("All ten demo slots consumed")
        write_new(target / "submission.json", submission)
        start = time.perf_counter()
        state = self.patients[patient]
        result = {"call_id": call_id, **submission, "initialization_seconds": self.initialization_seconds,
                  "human_output_review": "pending", "status": "failed"}
        timings = {}
        try:
            # Recheck the published snapshot before each live request.
            Snapshot(state["case"]["source_path"], state["case"]["source_sha256"])
            provider_cfg = getattr(self, "provider_config", None) or resolve_provider_config()

            if method == "agent":
                if getattr(self, "encoder_model", None) is None:
                    self.encoder_model = EmbeddingModel(
                        self.models["dense_retriever"],
                        self.tokenizers["qwen"],
                        "qwen",
                        self.retrieval,
                    )
                agent = ContextRouterAgent(
                    router=getattr(self, "router", None),
                    encoder_model=self.encoder_model,
                    qwen_tokenizer=self.tokenizers["qwen"],
                    budget_tokenizer=self.tokenizers["budget"],
                    models_config=self.models,
                    retrieval_config=self.retrieval,
                    generation_config=self.config,
                    provider_config=provider_cfg,
                    llm_caller=call_llm,
                )
                agent_res = agent.run(
                    state,
                    question,
                    budget=budget,
                    call_id=call_id,
                    query_cache_dir=target / "query-cache",
                )
                pack = agent_res["pack"]
                write_new(target / "pack.json", pack)
                result.update({
                    "status": agent_res["status"],
                    "answer": agent_res["answer"],
                    "checks": agent_res["checks"],
                    "router": agent_res["router"],
                    "plan": agent_res["plan"],
                    "tool_trace": agent_res["tool_trace"],
                    "safety_context": agent_res["safety_context"],
                    "certificate": agent_res["certificate"],
                    "verification": agent_res["verification"],
                    "token_tiers": agent_res["token_tiers"],
                    "usage": agent_res["usage"],
                    "provider_cost_upper_estimate_usd": agent_res["provider_cost_upper_estimate_usd"],
                    "query_encoding": agent_res["query_encoding"],
                    "generation_seconds": agent_res["generation_seconds"],
                    "retrieval_seconds": agent_res["retrieval_seconds"],
                    "reduction_vs_raw": agent_res["reduction_vs_raw"],
                })
                timings = agent_res["timings"]
            else:
                embed_start = time.perf_counter()
                if method == "qwen":
                    spec = self.models["dense_retriever"]
                    text = spec["query_format"].format(instruction=spec["query_instruction"], question=question)
                    if getattr(self, "encoder_model", None) is None:
                        self.encoder_model = EmbeddingModel(spec, self.tokenizers["qwen"], "qwen", self.retrieval)
                    vector, receipt = embed(
                        [text],
                        spec,
                        self.tokenizers["qwen"],
                        "qwen",
                        self.retrieval,
                        state["snapshot"].sha256,
                        target / "query-cache",
                        model=self.encoder_model,
                    )
                    scores = state["vectors"] @ vector[0]
                    result["query_encoding"] = receipt
                else:
                    scores = state["bm25"].scores(question)
                timings["embed_seconds"] = time.perf_counter() - embed_start

                rank_start = time.perf_counter()
                order = rank_resources(state["fragments"], scores)
                timings["rank_seconds"] = time.perf_counter() - rank_start

                pack_start = time.perf_counter()
                pack = pack_resources(
                    order,
                    state["projection"]["units"],
                    self.tokenizers["budget"],
                    budget,
                    unit_tokens=state.get("unit_tokens"),
                )
                timings["pack_seconds"] = time.perf_counter() - pack_start
                pack.update({"source_sha256": state["snapshot"].sha256, "source_path": state["case"]["source_path"]})
                snapshot, selected = verified_evidence(state["case"], pack)
                write_new(target / "pack.json", pack)
                active_config = {**self.config, "model": provider_cfg["model"]}
                request = request_for(question, pack["text"], active_config)
                write_new(target / "request.json", request)
                result["retrieval_seconds"] = time.perf_counter() - start
                generation_start = time.perf_counter()
                raw = call_llm(request, "icr-demo-" + call_id, provider_config=provider_cfg)
                result["generation_seconds"] = time.perf_counter() - generation_start
                timings["generation_seconds"] = result["generation_seconds"]
                write_new(target / "response.json", raw)
                verify_start = time.perf_counter()
                content, accounting = validate_llm_response(raw, request, active_config, provider_config=provider_cfg)
                result.update(accounting)
                parsed = json.loads(content)
                checks = check_answer(content, snapshot, selected)
                timings["verify_seconds"] = time.perf_counter() - verify_start
                result["answer"] = {"claims": checks["canonical_claims"], "gaps": parsed["gaps"]}
                result["checks"] = checks
                result["status"] = "passed_integrity"
        except Exception as error:
            result["error_type"] = type(error).__name__
            result["message"] = "Request or output validation failed; retained artifacts are available for inspection."
        result["timings"] = timings
        result["end_to_end_seconds"] = time.perf_counter() - start
        if (target / "pack.json").exists():
            result["pack"] = {k: v for k, v in pack.items() if k != "text"}
            raw_tokens = state.get("raw_tokens")
            if raw_tokens is None:
                raw_tokens = len(self.tokenizers["budget"].encode(Path(state["case"]["source_path"]).read_text(), add_special_tokens=False))
            result["reduction_vs_raw"] = 1 - pack["tokens"] / raw_tokens
        write_new(target / "result.json", result)
        return result
