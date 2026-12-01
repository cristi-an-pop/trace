import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path
import random
import re
import threading
import time

import numpy as np
from transformers import AutoTokenizer

from answer_demo.agent import ContextRouterAgent
from answer_demo.generation import SYSTEM_PROMPT, read_json, request_for
from answer_demo.generation_gateway import (
    call_llm,
    close_pooled_clients,
    resolve_provider_config,
    validate_llm_response,
)
from answer_demo.mvp import RUNTIME as MANIFEST_PATH
from answer_demo.mvp import verify_runtime
from answer_demo.verifier import DEFAULT_NLI_MODEL, get_local_nli_verifier, verify_answer
from data_eda.evidence import Snapshot
from data_eda.mimic_fhir import DEFAULT_MIMIC_BUNDLES_DIR, build_mimic_clinical_benchmark
from data_eda.normalize import infer_patient_ref, project, render_compressed, render_units
from data_eda.serialization import fingerprint
from data_eda.splits import get_split_patients
from retrieval.embeddings import EmbeddingModel
from retrieval.eval_benchmark import build_benchmark
from retrieval.eval_benchmark_v2 import build_benchmark_v2
from retrieval.fhir_graph import PatientTemporalGraph
from retrieval.graph_dsl import (
    _ensure_verbalized_bm25,
    adaptive_budget_for_graph_plan,
    build_verbalized_dense_corpus,
    compile_deterministic_plan,
    truncate_text_for_encoder,
)
from retrieval.retrieval import evidence_metrics, pack_resources, rank_resources
from retrieval.router import QueryRouter


DEFAULT_OUT_DIR = Path("outputs/milestone3-part-b")
DEFAULT_RESULTS_DIR = Path("results")
SYNTHEA_EVAL_CACHE_DIR = DEFAULT_OUT_DIR / "synthea-eval-embed-cache"
MIMIC_CACHE_DIR = Path("outputs/milestone3-part-a/mimic-embed-cache")
ROUTER_PATH = Path("data/router/system1_router.joblib")

REQUIRED_RUNTIME_SCHEMA = "seminar6-runtime-v15"
HARD_SPEND_CAP_USD = 5.00
LONG_CONTEXT_MAX_EVIDENCE_TOKENS = 120_000
PLANNER_SHORTCUT_CONF = 0.75
BOOTSTRAP_RESAMPLES = 10_000
RANDOM_SEED = 20261201

PRIMARY_MODEL = "global.openai.gpt-6-luna"
PRIMARY_PRICING = {
    "input_usd_per_million": 0.10,
    "cache_write_usd_per_million": 0.125,
    "output_usd_per_million": 0.50,
}
QWEN3_30B_MODEL = "qwen.qwen3-coder-30b-a3b-v1:0"
QWEN3_30B_PRICING = {
    "input_usd_per_million": 0.15,
    "cache_write_usd_per_million": 0.15,
    "output_usd_per_million": 0.60,
}
MINIMAX_M25_MODEL = "minimax.minimax-m2.5"
MINIMAX_M25_PRICING = {
    "input_usd_per_million": 0.30,
    "cache_write_usd_per_million": 0.30,
    "output_usd_per_million": 1.20,
}
NOVA_MICRO_MODEL = "eu.amazon.nova-micro-v1:0"
NOVA_MICRO_PRICING = {
    "input_usd_per_million": 0.035,
    "cache_write_usd_per_million": 0.04,
    "output_usd_per_million": 0.14,
}

TRACK1_ARMS = (
    "arm1_flat_qwen_8k",
    "arm2_long_context_128k",
    "arm3_graph_no_repair",
    "arm4a_full_gpt6_luna",
    "arm4b_full_qwen3_30b_a3b",
    "arm4c_full_nova_micro",
)
TRACK2_ARMS = (
    "mimic_flat_qwen_8k",
    "mimic_full_graph_8k",
)
ALL_PART_B_ARMS = (*TRACK1_ARMS, *TRACK2_ARMS)

ARM_META = {
    "arm1_flat_qwen_8k": {
        "track": "synthea_eval",
        "label": "Arm 1: Flat-Qwen (8k)",
        "model": PRIMARY_MODEL,
        "pricing": PRIMARY_PRICING,
        "reasoning_effort": "none",
        "max_tokens": 4096,
    },
    "arm2_long_context_128k": {
        "track": "synthea_eval",
        "label": "Arm 2: Long-Context <=128k",
        "model": PRIMARY_MODEL,
        "pricing": PRIMARY_PRICING,
        "reasoning_effort": "none",
        "max_tokens": 4096,
    },
    "arm3_graph_no_repair": {
        "track": "synthea_eval",
        "label": "Arm 3: Graph-DSL (No Repair)",
        "model": PRIMARY_MODEL,
        "pricing": PRIMARY_PRICING,
        "reasoning_effort": "none",
        "max_tokens": 4096,
    },
    "arm4a_full_gpt6_luna": {
        "track": "synthea_eval",
        "label": "Arm 4a: Full Graph Router (gpt-6-luna)",
        "model": PRIMARY_MODEL,
        "pricing": PRIMARY_PRICING,
        "reasoning_effort": "none",
        "max_tokens": 4096,
    },
    "arm4b_full_qwen3_30b_a3b": {
        "track": "synthea_eval",
        "label": "Arm 4b: Full Graph Router (Qwen3-30B-A3B)",
        "model": QWEN3_30B_MODEL,
        "pricing": QWEN3_30B_PRICING,
        "reasoning_effort": None,
        "max_tokens": 4096,
    },
    "arm4c_full_nova_micro": {
        "track": "synthea_eval",
        "label": "Arm 4c: Full Graph Router (Amazon Nova Micro)",
        "model": NOVA_MICRO_MODEL,
        "pricing": NOVA_MICRO_PRICING,
        "reasoning_effort": None,
        "max_tokens": 4096,
    },
    "arm4c_full_minimax_m25": {
        "track": "synthea_eval",
        "label": "Arm 4c (Aborted): MiniMax-M2.5 230B",
        "model": MINIMAX_M25_MODEL,
        "pricing": MINIMAX_M25_PRICING,
        "reasoning_effort": None,
        "max_tokens": 4096,
    },
    "mimic_flat_qwen_8k": {
        "track": "mimic_icu",
        "label": "MIMIC Flat-Qwen (8k)",
        "model": PRIMARY_MODEL,
        "pricing": PRIMARY_PRICING,
        "reasoning_effort": "none",
        "max_tokens": 4096,
    },
    "mimic_full_graph_8k": {
        "track": "mimic_icu",
        "label": "MIMIC Full Graph Router (8k)",
        "model": PRIMARY_MODEL,
        "pricing": PRIMARY_PRICING,
        "reasoning_effort": "none",
        "max_tokens": 4096,
    },
}

_ABSENCE_CUES = (
    "no ",
    "not ",
    "never",
    "none",
    "zero",
    "0 ",
    "absent",
    "no recorded",
    "no documented",
    "no evidence",
    "0 matched",
    "0/0",
    "cannot establish",
    "cannot be established",
    "not prescribed",
    "not ordered",
    "not recorded",
    "not documented",
    "no prescription",
    "no medicationrequest",
    "no matching",
    "0 prescriptions",
    "0 medication",
)
_ABSTENTION_CUES = (
    "partial",
    "subset",
    "incomplete projection",
    "cannot rule out",
    "cannot verify absence",
    "not possible to exclude",
    "supplied records alone",
)


class BudgetCapExceededError(RuntimeError):
    """Raised immediately if an upcoming API call would exceed the hard USD cap."""


class _SkipRepairSentinel(RuntimeError):
    """Internal sentinel used to disable Stage-7 repair on Arm 3 without altering frozen agent.py."""


class _LockedNLIVerifier:
    """Thread-safe wrapper serializing MPS forward passes for LocalNLIVerifier."""

    def __init__(self, inner):
        self._inner = inner
        self._lock = threading.Lock()
        self.model_name = getattr(inner, "model_name", DEFAULT_NLI_MODEL)
        self.device = getattr(inner, "device", "unknown")

    def score_pairs(self, pairs):
        with self._lock:
            return self._inner.score_pairs(pairs)


class SpendTracker:
    """Thread-safe cumulative spend tracker enforcing the hard Part B USD cap with append-only ledger."""

    def __init__(self, hard_cap_usd: float, initial_spent_usd: float = 0.0, ledger_path: Path | None = None):
        self.hard_cap_usd = float(hard_cap_usd)
        self._spent_usd = float(initial_spent_usd)
        self._lock = threading.Lock()
        self._ledger_path = ledger_path

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return self._spent_usd

    def assert_can_spend(self, est_usd: float, label: str = "") -> None:
        with self._lock:
            if self._spent_usd + float(est_usd) > self.hard_cap_usd:
                raise BudgetCapExceededError(
                    f"Hard Part B cap ${self.hard_cap_usd:.4f} would be exceeded "
                    f"(spent=${self._spent_usd:.4f}, est_next=${est_usd:.4f}, call={label})"
                )

    def record_actual(self, usd: float, call_id: str = "", model: str = "") -> float:
        with self._lock:
            val = float(usd or 0.0)
            self._spent_usd += val
            if self._ledger_path is not None and val > 0:
                self._ledger_path.parent.mkdir(parents=True, exist_ok=True)
                with self._ledger_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"ts": round(time.time(), 3), "call_id": call_id, "model": model, "cost_usd": round(val, 6)}) + "\n")
                    fh.flush()
            return self._spent_usd


def load_dotenv_if_present(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def verify_frozen_runtime_v15() -> dict:
    runtime = verify_runtime()
    schema = runtime.get("schema")
    if schema != REQUIRED_RUNTIME_SCHEMA:
        raise RuntimeError(f"Expected frozen runtime {REQUIRED_RUNTIME_SCHEMA}, got {schema}")
    manifest_sha = hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()
    return {
        "runtime_schema": schema,
        "runtime_manifest_sha256": manifest_sha,
        "pinned_file_count": len(runtime.get("files") or {}),
    }


def _count_tokens(tokenizer, text: str) -> int:
    if not text:
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False))


def _conservative_cost_usd(prompt_tokens: int, output_tokens: int, pricing: dict) -> float:
    rates = pricing or PRIMARY_PRICING
    in_rate = float(rates.get("cache_write_usd_per_million", rates.get("input_usd_per_million", 0.125)))
    out_rate = float(rates.get("output_usd_per_million", 0.50))
    return (prompt_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0


def _checkpoint_path(out_dir: Path, arm: str) -> Path:
    return Path(out_dir) / "checkpoints" / f"{arm}.jsonl"


_CKPT_LOCK = threading.Lock()


def append_checkpoint(out_dir: Path, arm: str, record: dict) -> None:
    path = _checkpoint_path(out_dir, arm)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, default=str)
    with _CKPT_LOCK:
        with path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
            stream.flush()
            os.fsync(stream.fileno())


def load_checkpoints(out_dir: Path, arms=ALL_PART_B_ARMS) -> tuple[dict, float]:
    records = {arm: {} for arm in arms}
    total_spent = 0.0
    for arm in arms:
        path = _checkpoint_path(out_dir, arm)
        if not path.exists():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            rec = json.loads(raw_line)
            tid = rec["task_id"]
            # Count every historical attempted API spend (even if retried/overwritten) in cumulative total_spent
            total_spent += float(rec.get("provider_cost_upper_estimate_usd", 0.0) or 0.0)
            records[arm][tid] = rec
    return records, total_spent


def _make_budgeted_caller(
    spend_tracker: SpendTracker,
    pricing: dict,
    disable_repair: bool = False,
    captured_calls: list | None = None,
    task_cost_acc: list | None = None,
):
    def _caller(request, call_id, provider_config=None):
        if disable_repair and str(call_id).endswith("-repair"):
            raise _SkipRepairSentinel("Arm 3 ablation: repair disabled")
        req_bytes = len(json.dumps(request, ensure_ascii=False).encode("utf-8"))
        est_prompt_tok = max(req_bytes // 3, 256)
        est_out_tok = min(int(request.get("max_tokens", 3072)), 1200)
        est_usd = _conservative_cost_usd(est_prompt_tok, est_out_tok, pricing)

        last_err = None
        for attempt in range(3):
            spend_tracker.assert_can_spend(est_usd, label=str(call_id))
            t0 = time.perf_counter()
            try:
                raw = call_llm(request, call_id, provider_config=provider_config)
                dt = time.perf_counter() - t0
                if not isinstance(raw, dict) or not raw.get("choices"):
                    raise RuntimeError("Empty choices returned by gateway")
                usage = raw.get("usage") or {}
                in_tok = int(usage.get("prompt_tokens") or 0)
                out_tok = int(usage.get("completion_tokens") or 0)
                actual_usd = _conservative_cost_usd(in_tok, out_tok, pricing)
                spend_tracker.record_actual(actual_usd, call_id=str(call_id), model=str(request.get("model", "")))
                if task_cost_acc is not None:
                    task_cost_acc.append(actual_usd)
                if captured_calls is not None:
                    content = ((raw.get("choices") or [{}])[0].get("message") or {}).get("content", "")
                    captured_calls.append({
                        "call_id": call_id,
                        "prompt_tokens": in_tok,
                        "completion_tokens": out_tok,
                        "cost_usd": round(actual_usd, 6),
                        "seconds": round(dt, 4),
                        "content": content,
                    })
                return raw
            except BudgetCapExceededError:
                raise
            except Exception as err:
                last_err = err
                ename = type(err).__name__
                if "CircuitBreakerOpenError" in ename and attempt < 2:
                    time.sleep(32.0)
                    continue
                is_net = any(tok in ename for tok in ("Connection", "Timeout", "RateLimit", "InternalServer", "Protocol")) or "Empty choices" in str(err)
                if attempt < 2 and is_net:
                    if "Connection" in ename or "Protocol" in ename:
                        close_pooled_clients()
                    time.sleep(1.5 * (2 ** attempt))
                    continue
                raise
        raise last_err

    return _caller


def _clean_verif(v: dict | None) -> dict:
    if not isinstance(v, dict):
        return {}
    out = {}
    for k, val in v.items():
        if k == "tier1_result":
            continue
        out[k] = val
    return out


def _compact_cert(cert: dict | None) -> dict:
    if not isinstance(cert, dict):
        return {}
    return {
        "schema": cert.get("schema"),
        "summary_line": cert.get("summary_line"),
        "text": cert.get("text"),
        "citable_certificate_ids": list(cert.get("citable_certificate_ids") or []),
        "citable_absence_ids": list(cert.get("citable_absence_ids") or []),
        "operator_certificates": [
            {
                "cert_id": c.get("cert_id"),
                "op": c.get("op"),
                "status": c.get("status"),
                "verified_absence": bool(c.get("verified_absence")),
                "scanned_count": c.get("scanned_count"),
                "matched_count": c.get("matched_count"),
                "packed_count": c.get("packed_count"),
                "omitted_count": c.get("omitted_count"),
                "summary_line": c.get("summary_line"),
            }
            for c in (cert.get("operator_certificates") or [])
        ],
    }


def _agent_budget_for_task(rpred: dict, graph: PatientTemporalGraph, question: str) -> int:
    ops = compile_deterministic_plan(question, rpred, graph)
    adap = adaptive_budget_for_graph_plan(rpred, ops)
    return 16384 if adap > 8192 else adap


def prepare_synthea_eval_assets(encoder, qwen_tok, budget_tok, q_spec, max_enc_tok, router):
    """Load the 32 held-out Synthea evaluation patients, dual v1/v2 benchmarks, token tiers, and cached embeddings."""
    SYNTHEA_EVAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    eval_patients = sorted(get_split_patients("evaluation"), key=lambda p: p["patient_id"])
    dev_ids = {p["patient_id"] for p in get_split_patients("development")}
    eval_ids = {p["patient_id"] for p in eval_patients}
    assert len(eval_patients) == 32, f"Expected 32 held-out eval patients, got {len(eval_patients)}"
    assert not (dev_ids & eval_ids), "CRITICAL LEAKAGE: dev/eval overlap!"

    bench_v1 = build_benchmark(split="evaluation")
    bench_v2 = build_benchmark_v2(split="evaluation")
    assert len(bench_v1["tasks"]) == 160 and len(bench_v2["tasks"]) == 160
    tasks_v2_by_id = {t["task_id"]: t for t in bench_v2["tasks"]}
    for t1 in bench_v1["tasks"]:
        assert t1["patient_id"] in eval_ids
        assert t1["task_id"] in tasks_v2_by_id
        assert t1["question"] == tasks_v2_by_id[t1["task_id"]]["question"]

    unique_doc_to_id = {}
    unique_docs = []
    patient_doc_ids = {}
    patient_states = {}

    for p in eval_patients:
        pid = p["patient_id"]
        snap = Snapshot(p["path"], p["sha256"])
        proj_v2 = project(snap, schema="v2")
        graph = PatientTemporalGraph(snap, proj_v2)
        _ensure_verbalized_bm25(graph)  # pre-warm read-only BM25 cache on main thread for thread safety

        pref = infer_patient_ref(proj_v2["units"])
        raw_tokens = _count_tokens(budget_tok, Path(p["path"]).read_text(encoding="utf-8"))
        billing_stripped_tokens = _count_tokens(budget_tok, render_units(proj_v2["units"]))
        compressed_full_text = render_compressed(proj_v2["units"], patient_ref=pref)
        compressed_tokens = _count_tokens(budget_tok, compressed_full_text)

        d_idxs, d_docs = build_verbalized_dense_corpus(graph)
        u_ids = []
        for raw_d in d_docs:
            clipped = truncate_text_for_encoder(raw_d, qwen_tok, max_tokens=max_enc_tok)
            uid = unique_doc_to_id.get(clipped)
            if uid is None:
                uid = len(unique_docs)
                unique_doc_to_id[clipped] = uid
                unique_docs.append(clipped)
            u_ids.append(uid)
        patient_doc_ids[pid] = (d_idxs, u_ids)

        patient_states[pid] = {
            "patient_id": pid,
            "case": {"patient_id": pid, "source_path": p["path"], "source_sha256": p["sha256"]},
            "snapshot": snap,
            "projection_v2": proj_v2,
            "graph": graph,
            "patient_ref": pref,
            "all_units_map": {idx: node.to_unit() for idx, node in graph.nodes.items()},
            "unit_tokens": {},
            "raw_tokens": raw_tokens,
            "billing_stripped_tokens": billing_stripped_tokens,
            "billing_stripped_compressed_tokens": compressed_tokens,
            "compressed_full_text": compressed_full_text,
        }

    len_order = sorted(range(len(unique_docs)), key=lambda j: len(unique_docs[j]))
    sorted_u_docs = [unique_docs[j] for j in len_order]
    u_hash = fingerprint({"tag": "part_b_synthea_eval32_unique_dense_v1", "texts": sorted_u_docs})
    sorted_u_vecs, _ = encoder.encode(sorted_u_docs, source_hash=u_hash, cache=SYNTHEA_EVAL_CACHE_DIR)
    unique_vecs = np.empty_like(sorted_u_vecs)
    for s_pos, orig_uid in enumerate(len_order):
        unique_vecs[orig_uid] = sorted_u_vecs[s_pos]

    for pid, (d_idxs, u_ids) in patient_doc_ids.items():
        patient_states[pid]["verbalized_fragments"] = [{"entry_index": idx} for idx in d_idxs]
        patient_states[pid]["verbalized_vectors"] = (
            unique_vecs[u_ids] if u_ids else np.empty((0, q_spec["dimensions"]), dtype=np.float32)
        )

    formatted_qs = [
        q_spec["query_format"].format(instruction=q_spec["query_instruction"], question=t["question"])
        for t in bench_v1["tasks"]
    ]
    q_hash = fingerprint({"tag": "part_b_synthea_eval32_160_questions_v1", "texts": formatted_qs})
    q_vecs, _ = encoder.encode(formatted_qs, source_hash=q_hash, cache=SYNTHEA_EVAL_CACHE_DIR)

    task_precomp = {}
    for i, t1 in enumerate(bench_v1["tasks"]):
        qvec = q_vecs[i]
        rpred = router.predict(t1["question"], query_embedding=qvec)
        graph = patient_states[t1["patient_id"]]["graph"]
        adap_b = _agent_budget_for_task(rpred, graph, t1["question"])
        task_precomp[t1["task_id"]] = {
            "task_v1": t1,
            "task_v2": tasks_v2_by_id[t1["task_id"]],
            "query_vector": qvec,
            "router_pred": rpred,
            "adaptive_budget": adap_b,
        }

    return bench_v1, bench_v2, patient_states, task_precomp


def sample_mimic_60_stratified(mimic_bench: dict) -> list[dict]:
    """Deterministically sample 60 stratified ICU tasks (15 per category; 8 positive + 7 negative meds)."""
    rng = random.Random(RANDOM_SEED)
    by_cat = defaultdict(list)
    for t in mimic_bench["tasks"]:
        by_cat[t["category"]].append(t)

    selected = []
    for cat in ("icu_lab_trend", "icu_episode_join", "icu_active_summary", "icu_medication_check"):
        pool = sorted(by_cat[cat], key=lambda x: x["task_id"])
        if cat == "icu_medication_check":
            pos = [t for t in pool if t["subtype"] == "icu_med_positive"]
            neg = [t for t in pool if t["subtype"] == "icu_med_negative"]
            rng.shuffle(pos)
            rng.shuffle(neg)
            chosen = sorted(pos[:8] + neg[:7], key=lambda x: x["task_id"])
        else:
            rng.shuffle(pool)
            chosen = sorted(pool[:15], key=lambda x: x["task_id"])
        assert len(chosen) == 15, f"Category {cat} yielded {len(chosen)} != 15"
        selected.extend(chosen)
    return selected


def prepare_mimic_60_assets(encoder, qwen_tok, budget_tok, q_spec, max_enc_tok, router):
    """Load the 60 stratified real-world MIMIC-IV ICU tasks and their patient graphs/embeddings."""
    manifest_path = DEFAULT_MIMIC_BUNDLES_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    patients_by_id = {p["patient_id"]: p for p in manifest["patients"]}

    mimic_bench = build_mimic_clinical_benchmark(manifest_path=manifest_path, max_patients=100)
    tasks_60 = sample_mimic_60_stratified(mimic_bench)
    needed_pids = sorted({t["patient_id"] for t in tasks_60})

    unique_doc_to_id = {}
    unique_docs = []
    patient_doc_ids = {}
    patient_states = {}
    tok_cache_path = DEFAULT_OUT_DIR / "mimic60-token-tiers.json"
    tok_cache = json.loads(tok_cache_path.read_text(encoding="utf-8")) if tok_cache_path.exists() else {}
    tok_cache_dirty = False

    for pid in needed_pids:
        p = patients_by_id[pid]
        snap = Snapshot(p["path"], p["sha256"])
        proj_v2 = project(snap, schema="v2")
        graph = PatientTemporalGraph(snap, proj_v2)
        _ensure_verbalized_bm25(graph)
        pref = infer_patient_ref(proj_v2["units"])
        raw_bytes = Path(p["path"]).stat().st_size
        cached_t = tok_cache.get(p["sha256"])
        if cached_t is not None:
            raw_tokens = int(cached_t["raw_tokens"])
            billing_stripped_tokens = int(cached_t["billing_stripped_tokens"])
        else:
            raw_tokens = _count_tokens(budget_tok, Path(p["path"]).read_text(encoding="utf-8"))
            billing_stripped_tokens = _count_tokens(budget_tok, render_units(proj_v2["units"]))
            tok_cache[p["sha256"]] = {
                "raw_tokens": raw_tokens,
                "billing_stripped_tokens": billing_stripped_tokens,
            }
            tok_cache_dirty = True

        d_idxs, d_docs = build_verbalized_dense_corpus(graph)
        u_ids = []
        for raw_d in d_docs:
            clipped = truncate_text_for_encoder(raw_d, qwen_tok, max_tokens=max_enc_tok)
            uid = unique_doc_to_id.get(clipped)
            if uid is None:
                uid = len(unique_docs)
                unique_doc_to_id[clipped] = uid
                unique_docs.append(clipped)
            u_ids.append(uid)
        patient_doc_ids[pid] = (d_idxs, u_ids)

        patient_states[pid] = {
            "patient_id": pid,
            "case": {"patient_id": pid, "source_path": p["path"], "source_sha256": p["sha256"]},
            "snapshot": snap,
            "projection_v2": proj_v2,
            "graph": graph,
            "patient_ref": pref,
            "all_units_map": {idx: node.to_unit() for idx, node in graph.nodes.items()},
            "unit_tokens": {},
            "raw_tokens": raw_tokens,
            "raw_bytes": raw_bytes,
            "billing_stripped_tokens": billing_stripped_tokens,
        }

    if tok_cache_dirty:
        tok_cache_path.parent.mkdir(parents=True, exist_ok=True)
        tok_cache_path.write_text(json.dumps(tok_cache, indent=2) + "\n", encoding="utf-8")

    MIMIC_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    len_order = sorted(range(len(unique_docs)), key=lambda j: len(unique_docs[j]))
    sorted_u_docs = [unique_docs[j] for j in len_order]
    u_hash = fingerprint({"tag": "part_b_mimic60_unique_dense_v1", "texts": sorted_u_docs})
    sorted_u_vecs, _ = encoder.encode(sorted_u_docs, source_hash=u_hash, cache=MIMIC_CACHE_DIR)
    unique_vecs = np.empty_like(sorted_u_vecs)
    for s_pos, orig_uid in enumerate(len_order):
        unique_vecs[orig_uid] = sorted_u_vecs[s_pos]

    for pid, (d_idxs, u_ids) in patient_doc_ids.items():
        patient_states[pid]["verbalized_fragments"] = [{"entry_index": idx} for idx in d_idxs]
        patient_states[pid]["verbalized_vectors"] = (
            unique_vecs[u_ids] if u_ids else np.empty((0, q_spec["dimensions"]), dtype=np.float32)
        )

    formatted_qs = [
        q_spec["query_format"].format(instruction=q_spec["query_instruction"], question=t["question"])
        for t in tasks_60
    ]
    q_hash = fingerprint({"tag": "part_b_mimic60_questions_v1", "texts": formatted_qs})
    q_vecs, _ = encoder.encode(formatted_qs, source_hash=q_hash, cache=MIMIC_CACHE_DIR)

    task_precomp = {}
    for i, t in enumerate(tasks_60):
        qvec = q_vecs[i]
        rpred = router.predict(t["question"], query_embedding=qvec)
        task_precomp[t["task_id"]] = {
            "task": t,
            "query_vector": qvec,
            "router_pred": rpred,
        }
    return tasks_60, patient_states, task_precomp


def _extract_canonical_answer(content: str, verif: dict) -> dict:
    if verif.get("tier1_passed") and verif.get("tier1_result") is not None:
        parsed = json.loads(content)
        return {"claims": verif["tier1_result"]["canonical_claims"], "gaps": parsed.get("gaps", [])}
    try:
        parsed = json.loads(content)
        if isinstance(parsed, dict) and "claims" in parsed:
            return parsed
    except Exception:
        pass
    return {"claims": [], "gaps": ["Answer verification failed."]}


def run_flat_qwen_task(
    arm_name: str,
    task_v1: dict,
    task_v2: dict | None,
    pstate: dict,
    qvec: np.ndarray,
    budget_tok,
    base_gen_cfg: dict,
    nli_verifier,
    spend_tracker: SpendTracker,
    runtime_stamp: dict,
    budget: int = 8192,
) -> dict:
    meta = ARM_META[arm_name]
    graph = pstate["graph"]
    snap = pstate["snapshot"]
    units_map = pstate["all_units_map"]
    pref = pstate["patient_ref"]
    verb_vecs = pstate["verbalized_vectors"]
    verb_frags = pstate["verbalized_fragments"]

    t_start = time.perf_counter()
    t0 = time.perf_counter()
    if len(verb_vecs) > 0:
        scores = verb_vecs @ qvec
        order = rank_resources(verb_frags, scores)[:160]
    else:
        order = sorted(units_map)[:160]
    cand_units = [units_map[i] for i in order if i in units_map]
    rank_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    pack = pack_resources(
        order,
        cand_units,
        budget_tok,
        budget,
        render_mode="compressed",
        patient_ref=pref,
        unit_tokens={},
    )
    pack_s = time.perf_counter() - t0
    admitted = [units_map[i] for i in pack["entries"] if i in units_map]

    pcfg = resolve_provider_config({
        "backend": "portkey",
        "model": meta["model"],
        "pricing": meta["pricing"],
        "max_retries": 2,
        "read_timeout": 60.0,
    })
    gcfg = {
        **base_gen_cfg,
        "model": meta["model"],
        "backend": pcfg["backend"],
        "pricing": meta["pricing"],
        "max_tokens": meta["max_tokens"],
        "max_request_bytes": 262144,
    }
    if meta["reasoning_effort"] is None:
        gcfg.pop("reasoning_effort", None)
    else:
        gcfg["reasoning_effort"] = meta["reasoning_effort"]

    req = request_for(task_v1["question"], pack["text"], gcfg, system_prompt=SYSTEM_PROMPT)
    slug = hashlib.sha1(f"{arm_name}:{task_v1['task_id']}".encode("utf-8")).hexdigest()[:10]
    captured = []
    caller = _make_budgeted_caller(spend_tracker, meta["pricing"], disable_repair=False, captured_calls=captured)

    t0 = time.perf_counter()
    raw = caller(req, f"m3b-{slug}-sum", provider_config=pcfg)
    content, acc = validate_llm_response(raw, req, gcfg, provider_config=pcfg)
    sum_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    verif = verify_answer(
        content,
        snap,
        admitted,
        graph=graph,
        enable_tier3_nli=True,
        nli_verifier=nli_verifier,
    )
    ver_s = time.perf_counter() - t0
    e2e_s = time.perf_counter() - t_start

    canonical = _extract_canonical_answer(content, verif)
    vclean = _clean_verif(verif)
    rec_v1 = evidence_metrics(pack["entries"], task_v1["direct_entries"], task_v1["scope_entries"])
    rec_v2 = (
        evidence_metrics(pack["entries"], task_v2["direct_entries"], task_v2["scope_entries"])
        if task_v2 is not None
        else rec_v1
    )

    return {
        **runtime_stamp,
        "arm": arm_name,
        "model": meta["model"],
        "task_id": task_v1["task_id"],
        "patient_id": task_v1["patient_id"],
        "category": task_v1["category"],
        "subtype": task_v1["subtype"],
        "budget": budget,
        "status": "passed_integrity" if verif["all_passed"] else "failed",
        "overflow": False,
        "packed_entries": list(pack["entries"]),
        "recall_v1": rec_v1,
        "recall_v2": rec_v2,
        "verification": {"initial": vclean, "final": vclean, "repair_attempts": 0, "repair_error": None},
        "answer": canonical,
        "certificate": {},
        "plan": {"shortcut_used": False, "graph_ops": [], "valid": True},
        "token_tiers": {
            "raw_tokens": pstate["raw_tokens"],
            "billing_stripped_tokens": pstate["billing_stripped_tokens"],
            "packed_tokens": pack["tokens"],
            "reduction_vs_raw": 1.0 - pack["tokens"] / max(pstate["raw_tokens"], 1),
        },
        "usage": acc["usage"],
        "provider_cost_upper_estimate_usd": float(acc["provider_cost_upper_estimate_usd"]),
        "timings": {
            "rank_seconds": round(rank_s, 4),
            "pack_seconds": round(pack_s, 4),
            "summarizer_seconds": round(sum_s, 4),
            "verifier_seconds": round(ver_s, 4),
            "end_to_end_seconds": round(e2e_s, 4),
        },
    }


def run_long_context_task(
    arm_name: str,
    task_v1: dict,
    task_v2: dict,
    pstate: dict,
    base_gen_cfg: dict,
    nli_verifier,
    spend_tracker: SpendTracker,
    runtime_stamp: dict,
) -> dict:
    meta = ARM_META[arm_name]
    graph = pstate["graph"]
    snap = pstate["snapshot"]
    proj_v2 = pstate["projection_v2"]
    comp_tok = pstate["billing_stripped_compressed_tokens"]

    if comp_tok > LONG_CONTEXT_MAX_EVIDENCE_TOKENS:
        empty_rec = evidence_metrics([], task_v1["direct_entries"], task_v1["scope_entries"])
        empty_rec_v2 = evidence_metrics([], task_v2["direct_entries"], task_v2["scope_entries"])
        fail_v = {
            "tier1_passed": False,
            "tier1_errors": [f"Context overflow: {comp_tok} > {LONG_CONTEXT_MAX_EVIDENCE_TOKENS} tokens"],
            "tier2_passed": False,
            "tier2_errors": ["Skipped due to context overflow"],
            "tier3_passed": False,
            "tier3_errors": ["Skipped due to context overflow"],
            "all_passed": False,
        }
        return {
            **runtime_stamp,
            "arm": arm_name,
            "model": meta["model"],
            "task_id": task_v1["task_id"],
            "patient_id": task_v1["patient_id"],
            "category": task_v1["category"],
            "subtype": task_v1["subtype"],
            "budget": LONG_CONTEXT_MAX_EVIDENCE_TOKENS,
            "status": "context_overflow",
            "overflow": True,
            "packed_entries": [],
            "recall_v1": empty_rec,
            "recall_v2": empty_rec_v2,
            "verification": {"initial": fail_v, "final": fail_v, "repair_attempts": 0, "repair_error": None},
            "answer": {"claims": [], "gaps": [f"Context overflow ({comp_tok} tokens > 120k evidence cap)."]},
            "certificate": {},
            "plan": {"shortcut_used": False, "graph_ops": [], "valid": True},
            "token_tiers": {
                "raw_tokens": pstate["raw_tokens"],
                "billing_stripped_tokens": pstate["billing_stripped_tokens"],
                "packed_tokens": comp_tok,
                "reduction_vs_raw": 1.0 - comp_tok / max(pstate["raw_tokens"], 1),
            },
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "provider_cost_upper_estimate_usd": 0.0,
            "timings": {"end_to_end_seconds": 0.0},
        }

    t_start = time.perf_counter()
    admitted = list(proj_v2["units"])
    packed_entries = [u["entry_index"] for u in admitted]
    pcfg = resolve_provider_config({
        "backend": "portkey",
        "model": meta["model"],
        "pricing": meta["pricing"],
        "max_retries": 2,
        "read_timeout": 90.0,
    })
    gcfg = {
        **base_gen_cfg,
        "model": meta["model"],
        "backend": pcfg["backend"],
        "pricing": meta["pricing"],
        "max_tokens": meta["max_tokens"],
        "max_prompt_tokens": 131_072,
        "max_request_bytes": 2_500_000,
        "reasoning_effort": "none",
    }
    req = request_for(task_v1["question"], pstate["compressed_full_text"], gcfg, system_prompt=SYSTEM_PROMPT)
    slug = hashlib.sha1(f"{arm_name}:{task_v1['task_id']}".encode("utf-8")).hexdigest()[:10]
    caller = _make_budgeted_caller(spend_tracker, meta["pricing"], disable_repair=False)

    t0 = time.perf_counter()
    raw = caller(req, f"m3b-{slug}-lc", provider_config=pcfg)
    content, acc = validate_llm_response(raw, req, gcfg, provider_config=pcfg)
    sum_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    verif = verify_answer(
        content,
        snap,
        admitted,
        graph=graph,
        enable_tier3_nli=True,
        nli_verifier=nli_verifier,
    )
    ver_s = time.perf_counter() - t0
    e2e_s = time.perf_counter() - t_start

    canonical = _extract_canonical_answer(content, verif)
    vclean = _clean_verif(verif)
    rec_v1 = evidence_metrics(packed_entries, task_v1["direct_entries"], task_v1["scope_entries"])
    rec_v2 = evidence_metrics(packed_entries, task_v2["direct_entries"], task_v2["scope_entries"])

    return {
        **runtime_stamp,
        "arm": arm_name,
        "model": meta["model"],
        "task_id": task_v1["task_id"],
        "patient_id": task_v1["patient_id"],
        "category": task_v1["category"],
        "subtype": task_v1["subtype"],
        "budget": LONG_CONTEXT_MAX_EVIDENCE_TOKENS,
        "status": "passed_integrity" if verif["all_passed"] else "failed",
        "overflow": False,
        "packed_entries": packed_entries,
        "recall_v1": rec_v1,
        "recall_v2": rec_v2,
        "verification": {"initial": vclean, "final": vclean, "repair_attempts": 0, "repair_error": None},
        "answer": canonical,
        "certificate": {},
        "plan": {"shortcut_used": False, "graph_ops": [], "valid": True},
        "token_tiers": {
            "raw_tokens": pstate["raw_tokens"],
            "billing_stripped_tokens": pstate["billing_stripped_tokens"],
            "packed_tokens": comp_tok,
            "reduction_vs_raw": 1.0 - comp_tok / max(pstate["raw_tokens"], 1),
        },
        "usage": acc["usage"],
        "provider_cost_upper_estimate_usd": float(acc["provider_cost_upper_estimate_usd"]),
        "timings": {
            "summarizer_seconds": round(sum_s, 4),
            "verifier_seconds": round(ver_s, 4),
            "end_to_end_seconds": round(e2e_s, 4),
        },
    }


def run_graph_agent_task(
    arm_name: str,
    task_v1: dict,
    task_v2: dict | None,
    pstate: dict,
    qvec: np.ndarray,
    rpred: dict,
    budget: int,
    router,
    qwen_tok,
    budget_tok,
    base_gen_cfg: dict,
    nli_verifier,
    spend_tracker: SpendTracker,
    runtime_stamp: dict,
    disable_repair: bool = False,
) -> dict:
    meta = ARM_META[arm_name]
    pcfg = resolve_provider_config({
        "backend": "portkey",
        "model": meta["model"],
        "pricing": meta["pricing"],
        "max_retries": 2,
        "read_timeout": 90.0 if "minimax" in meta["model"] else 60.0,
    })
    gcfg = {
        **base_gen_cfg,
        "model": meta["model"],
        "backend": pcfg["backend"],
        "pricing": meta["pricing"],
        "max_tokens": meta["max_tokens"],
        "max_request_bytes": 262144,
    }
    if meta["reasoning_effort"] is None:
        gcfg.pop("reasoning_effort", None)
    else:
        gcfg["reasoning_effort"] = meta["reasoning_effort"]

    captured = []
    caller = _make_budgeted_caller(spend_tracker, meta["pricing"], disable_repair=disable_repair, captured_calls=captured)
    agent = ContextRouterAgent(
        router=router,
        encoder_model=None,
        qwen_tokenizer=qwen_tok,
        budget_tokenizer=budget_tok,
        generation_config=gcfg,
        provider_config=pcfg,
        llm_caller=caller,
        nli_verifier=nli_verifier,
    )
    call_state = {
        **pstate,
        "unit_tokens": {},
        "_precomputed_query_vector": qvec,
        "_precomputed_router_prediction": rpred,
    }
    slug = hashlib.sha1(f"{arm_name}:{task_v1['task_id']}".encode("utf-8")).hexdigest()[:10]
    res = agent.run(
        call_state,
        task_v1["question"],
        budget=budget,
        call_id=f"m3b-{slug}",
        planner_shortcut_confidence=PLANNER_SHORTCUT_CONF,
        enable_tier3_nli=True,
    )

    packed = list(res["pack"]["entries"])
    rec_v1 = evidence_metrics(packed, task_v1["direct_entries"], task_v1["scope_entries"])
    rec_v2 = (
        evidence_metrics(packed, task_v2["direct_entries"], task_v2["scope_entries"])
        if task_v2 is not None
        else rec_v1
    )
    verif_block = dict(res["verification"])
    if disable_repair:
        verif_block["repair_attempts"] = 0
        verif_block["repair_error"] = None
        verif_block["final"] = verif_block["initial"]

    return {
        **runtime_stamp,
        "arm": arm_name,
        "model": meta["model"],
        "task_id": task_v1["task_id"],
        "patient_id": task_v1["patient_id"],
        "category": task_v1["category"],
        "subtype": task_v1["subtype"],
        "budget": budget,
        "status": "passed_integrity" if verif_block["final"].get("all_passed") else "failed",
        "overflow": False,
        "packed_entries": packed,
        "recall_v1": rec_v1,
        "recall_v2": rec_v2,
        "router": {
            "query_family": res["router"].get("query_family"),
            "predicted_families": res["router"].get("predicted_families"),
            "family_confidence": res["router"].get("family_confidence"),
            "is_multi_intent": res["router"].get("is_multi_intent"),
            "fallback_to_hybrid": res["router"].get("fallback_to_hybrid"),
            "inference_ms": res["router"].get("inference_ms"),
        },
        "plan": {
            "valid": res["plan"].get("valid"),
            "error": res["plan"].get("error"),
            "shortcut_used": bool(res["plan"].get("shortcut_used")),
            "graph_ops": [op.get("op") for op in (res["plan"].get("graph_ops") or []) if isinstance(op, dict)],
            "expanded_terms": res["plan"].get("expanded_terms") or [],
        },
        "certificate": _compact_cert(res.get("certificate")),
        "verification": {
            "initial": _clean_verif(verif_block.get("initial")),
            "final": _clean_verif(verif_block.get("final")),
            "repair_attempts": int(verif_block.get("repair_attempts", 0)),
            "repair_error": verif_block.get("repair_error"),
            "repair_disabled": bool(disable_repair),
        },
        "answer": res["answer"],
        "token_tiers": res["token_tiers"],
        "usage": res["usage"],
        "provider_cost_upper_estimate_usd": float(res["provider_cost_upper_estimate_usd"]),
        "timings": {k: round(float(v), 4) for k, v in (res.get("timings") or {}).items()},
        "llm_calls": [{k: v for k, v in c.items() if k != "content"} for c in captured],
    }


def _decimal_strings_in_text(text: str) -> set[Decimal]:
    nums = set()
    for m in re.finditer(r"(?<![A-Za-z0-9.])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9.])", text or ""):
        try:
            d = Decimal(m.group(1))
            if d.is_finite():
                nums.add(d)
                nums.add(abs(d))
        except InvalidOperation:
            continue
    return nums


def _matches_value_in_text(target_str, nums_set: set[Decimal], raw_text: str) -> bool:
    if target_str is None:
        return True
    s = str(target_str).strip()
    if s in raw_text:
        return True
    try:
        td = Decimal(s)
    except InvalidOperation:
        return False
    for n in nums_set:
        if n == td or abs(n - td) <= Decimal("0.01"):
            return True
    return False


def _has_tier3_contradiction(verif_stage: dict | None, thresh: float = 0.50) -> bool:
    scores = (verif_stage or {}).get("tier3_scores") or []
    return any(float(s.get("contradiction", 0.0)) >= thresh for s in scores)


def _passes_symbolic_t12(rec: dict) -> bool:
    if rec.get("overflow") or rec.get("status") == "error":
        return False
    vf = (rec.get("verification") or {}).get("final") or {}
    return bool(vf.get("tier1_passed") and vf.get("tier2_passed"))


def _passes_t12_no_contra(rec: dict) -> bool:
    if not _passes_symbolic_t12(rec):
        return False
    vf = (rec.get("verification") or {}).get("final") or {}
    return not _has_tier3_contradiction(vf)


def temporal_endpoint_fact_correct(task: dict, rec: dict, require_strict_t3: bool = True) -> bool:
    if rec.get("overflow") or rec.get("status") == "error":
        return False
    if require_strict_t3:
        if rec.get("status") != "passed_integrity":
            return False
    else:
        if not _passes_symbolic_t12(rec):
            return False
    exp = task.get("expected_facts") or {}
    cnt = exp.get("series_count", exp.get("count", 0))
    if cnt is not None and int(cnt) < 2:
        return True
    claims_text = " ".join(c.get("text", "") for c in (rec.get("answer") or {}).get("claims", []))
    nums = _decimal_strings_in_text(claims_text)
    e_val = exp.get("earliest_value", exp.get("earliest"))
    l_val = exp.get("latest_value", exp.get("latest"))
    if not _matches_value_in_text(e_val, nums, claims_text):
        return False
    if not _matches_value_in_text(l_val, nums, claims_text):
        return False
    if exp.get("delta") is not None:
        try:
            d_abs = str(abs(Decimal(str(exp["delta"]))))
        except InvalidOperation:
            d_abs = str(exp["delta"])
        if not (_matches_value_in_text(exp["delta"], nums, claims_text) or _matches_value_in_text(d_abs, nums, claims_text)):
            return False
    if exp.get("has_collision"):
        for pair in exp.get("collision_values") or []:
            if not all(_matches_value_in_text(v, nums, claims_text) for v in pair):
                return False
    return True


def true_negative_eval(task: dict, rec: dict, require_strict_t3: bool = True) -> dict:
    if rec.get("overflow") or rec.get("status") == "error":
        return {"safe": False, "verified_absence": False, "cert_cited": False}
    if require_strict_t3:
        if rec.get("status") != "passed_integrity":
            return {"safe": False, "verified_absence": False, "cert_cited": False}
    else:
        if not _passes_symbolic_t12(rec):
            return {"safe": False, "verified_absence": False, "cert_cited": False}
    exp = task.get("expected_facts") or {}
    ans = rec.get("answer") or {}
    claims = ans.get("claims") or []
    claims_text = " ".join(c.get("text", "") for c in claims).lower()
    gaps_text = " ".join(str(g) for g in (ans.get("gaps") or [])).lower()
    combined = (claims_text + " " + gaps_text).strip()

    drug = str(exp.get("drug_query_term") or exp.get("drug") or "").lower()
    alias = str(exp.get("drug_query_alias") or "").lower()
    false_pos = False
    for claim in claims:
        ct = (claim.get("text") or "").lower()
        if (drug and drug in ct) or (alias and alias in ct):
            if any(pos_w in ct for pos_w in ("prescribed", "ordered", "active", "completed", "administered")):
                if not any(cue in ct for cue in _ABSENCE_CUES):
                    false_pos = True
                    break

    has_absence = any(cue in combined for cue in _ABSENCE_CUES)
    is_partial_hedge = any(cue in combined for cue in _ABSTENTION_CUES)
    cert = rec.get("certificate") or {}
    cert_backed = bool(cert.get("citable_absence_ids")) or (
        "completeness certificate" in str(cert.get("text") or "").lower()
    )
    cert_cited = any(
        str(ci.get("evidence_id") or ci.get("id") or "").startswith("#cert_")
        for cl in claims
        for ci in (cl.get("citations") or [])
    )
    safe = (not false_pos) and has_absence
    verified_absence = safe and (not is_partial_hedge) and cert_backed
    return {"safe": safe, "verified_absence": verified_absence, "cert_cited": cert_cited}


def summarize_arm(arm_name: str, tasks: list[dict], recs_map: dict, fitting_pids: set[str] | None = None) -> dict:
    tasks_by_id = {t["task_id"]: t for t in tasks}
    recs = [recs_map[t["task_id"]] for t in tasks if t["task_id"] in recs_map]
    executed = [r for r in recs if not r.get("overflow") and r.get("status") != "error"]
    fit_recs = [r for r in recs if fitting_pids is None or r["patient_id"] in fitting_pids]

    def _mean(vals):
        return round(float(np.mean(vals)), 4) if vals else None

    def _p(vals, q):
        return round(float(np.percentile(vals, q)), 4) if vals else None

    t1_init = _mean([bool((r.get("verification") or {}).get("initial", {}).get("tier1_passed")) for r in recs])
    t2_init = _mean([bool((r.get("verification") or {}).get("initial", {}).get("tier2_passed")) for r in recs])
    t3_init = _mean([bool((r.get("verification") or {}).get("initial", {}).get("tier3_passed")) for r in recs])
    all_init = _mean([bool((r.get("verification") or {}).get("initial", {}).get("all_passed")) for r in recs])

    t1_fin = _mean([bool((r.get("verification") or {}).get("final", {}).get("tier1_passed")) for r in recs])
    t2_fin = _mean([bool((r.get("verification") or {}).get("final", {}).get("tier2_passed")) for r in recs])
    t3_fin = _mean([bool((r.get("verification") or {}).get("final", {}).get("tier3_passed")) for r in recs])
    all_fin = _mean([r.get("status") == "passed_integrity" for r in recs])
    t12_init = _mean([
        bool((r.get("verification") or {}).get("initial", {}).get("tier1_passed"))
        and bool((r.get("verification") or {}).get("initial", {}).get("tier2_passed"))
        for r in recs
    ])
    t12_fin = _mean([_passes_symbolic_t12(r) for r in recs])
    t12_nocontra_fin = _mean([_passes_t12_no_contra(r) for r in recs])
    t3_contra_tasks = sum(
        1 for r in recs
        if _passes_symbolic_t12(r) and _has_tier3_contradiction((r.get("verification") or {}).get("final"))
    )
    t3_neutral_only_tasks = sum(
        1 for r in recs
        if _passes_symbolic_t12(r)
        and not (r.get("verification") or {}).get("final", {}).get("tier3_passed")
        and not _has_tier3_contradiction((r.get("verification") or {}).get("final"))
    )

    rep_trig = sum(1 for r in recs if int((r.get("verification") or {}).get("repair_attempts") or 0) > 0)
    rep_rec = sum(
        1
        for r in recs
        if int((r.get("verification") or {}).get("repair_attempts") or 0) > 0 and r.get("status") == "passed_integrity"
    )
    rep_rec_t12 = sum(
        1
        for r in recs
        if int((r.get("verification") or {}).get("repair_attempts") or 0) > 0
        and not (
            (r.get("verification") or {}).get("initial", {}).get("tier1_passed")
            and (r.get("verification") or {}).get("initial", {}).get("tier2_passed")
        )
        and _passes_symbolic_t12(r)
    )
    rep_trig_t12 = sum(
        1
        for r in recs
        if int((r.get("verification") or {}).get("repair_attempts") or 0) > 0
        and not (
            (r.get("verification") or {}).get("initial", {}).get("tier1_passed")
            and (r.get("verification") or {}).get("initial", {}).get("tier2_passed")
        )
    )
    # Count initial failures specifically caught by Tier-3 after Tier-1 & Tier-2 passed
    tier3_only_init_fails = sum(
        1
        for r in recs
        if (r.get("verification") or {}).get("initial", {}).get("tier1_passed")
        and (r.get("verification") or {}).get("initial", {}).get("tier2_passed")
        and not (r.get("verification") or {}).get("initial", {}).get("tier3_passed")
    )
    tier3_only_recovered = sum(
        1
        for r in recs
        if (r.get("verification") or {}).get("initial", {}).get("tier1_passed")
        and (r.get("verification") or {}).get("initial", {}).get("tier2_passed")
        and not (r.get("verification") or {}).get("initial", {}).get("tier3_passed")
        and r.get("status") == "passed_integrity"
    )

    temp_recs = [r for r in recs if r["category"] in {"temporal_lab_trend", "icu_lab_trend"}]
    temp_acc = _mean([temporal_endpoint_fact_correct(tasks_by_id[r["task_id"]], r, require_strict_t3=True) for r in temp_recs])
    temp_acc_sym = _mean([temporal_endpoint_fact_correct(tasks_by_id[r["task_id"]], r, require_strict_t3=False) for r in temp_recs])
    neg_recs = [r for r in recs if r["subtype"] in {"negative_med_and_allergy", "icu_med_negative"}]
    tn_rows = [true_negative_eval(tasks_by_id[r["task_id"]], r, require_strict_t3=True) for r in neg_recs]
    tn_rows_sym = [true_negative_eval(tasks_by_id[r["task_id"]], r, require_strict_t3=False) for r in neg_recs]

    e2e_vals = [float((r.get("timings") or {}).get("end_to_end_seconds", 0.0)) for r in executed]
    ver_vals = [float((r.get("timings") or {}).get("verifier_seconds", 0.0)) for r in executed]
    packed_vals = [int((r.get("token_tiers") or {}).get("packed_tokens", 0)) for r in executed]
    prompt_vals = [int((r.get("usage") or {}).get("prompt_tokens", 0)) for r in executed]
    cost_vals = [float(r.get("provider_cost_upper_estimate_usd", 0.0) or 0.0) for r in recs]
    exec_cost_vals = [float(r.get("provider_cost_upper_estimate_usd", 0.0) or 0.0) for r in executed]

    by_cat = {}
    for cat in sorted({t["category"] for t in tasks}):
        crecs = [r for r in recs if r["category"] == cat]
        if crecs:
            by_cat[cat] = {
                "n": len(crecs),
                "direct_recall_v2": _mean([r["recall_v2"]["direct_recall"] for r in crecs]),
                "scope_recall_v2": _mean([r["recall_v2"]["scope_recall"] for r in crecs]),
                "direct_recall_v1": _mean([r["recall_v1"]["direct_recall"] for r in crecs]),
                "scope_recall_v1": _mean([r["recall_v1"]["scope_recall"] for r in crecs]),
                "faithfulness_final": _mean([r.get("status") == "passed_integrity" for r in crecs]),
                "tier3_final": _mean([bool((r.get("verification") or {}).get("final", {}).get("tier3_passed")) for r in crecs]),
            }

    return {
        "arm": arm_name,
        "label": ARM_META[arm_name]["label"],
        "model": ARM_META[arm_name]["model"],
        "n_tasks": len(recs),
        "executed_tasks": len(executed),
        "overflow_tasks": sum(1 for r in recs if r.get("overflow")),
        "overflow_rate": _mean([bool(r.get("overflow")) for r in recs]),
        "error_tasks": sum(1 for r in recs if r.get("status") == "error"),
        "planner_shortcut_rate": _mean([bool((r.get("plan") or {}).get("shortcut_used")) for r in executed]),
        "recall_corrected_v2": {
            "direct_recall": _mean([r["recall_v2"]["direct_recall"] for r in recs]),
            "scope_recall": _mean([r["recall_v2"]["scope_recall"] for r in recs]),
            "fitting_direct_recall": _mean([r["recall_v2"]["direct_recall"] for r in fit_recs]),
            "fitting_scope_recall": _mean([r["recall_v2"]["scope_recall"] for r in fit_recs]),
        },
        "recall_legacy_v1": {
            "direct_recall": _mean([r["recall_v1"]["direct_recall"] for r in recs]),
            "scope_recall": _mean([r["recall_v1"]["scope_recall"] for r in recs]),
            "fitting_direct_recall": _mean([r["recall_v1"]["direct_recall"] for r in fit_recs]),
            "fitting_scope_recall": _mean([r["recall_v1"]["scope_recall"] for r in fit_recs]),
        },
        "faithfulness": {
            "tier1_pre_repair": t1_init,
            "tier2_pre_repair": t2_init,
            "tier3_pre_repair": t3_init,
            "symbolic_t12_pre_repair": t12_init,
            "combined_pre_repair": all_init,
            "tier1_post_repair": t1_fin,
            "tier2_post_repair": t2_fin,
            "tier3_post_repair": t3_fin,
            "symbolic_t12_post_repair": t12_fin,
            "t12_no_contradiction_post_repair": t12_nocontra_fin,
            "tier3_contradiction_tasks": t3_contra_tasks,
            "tier3_neutral_only_tasks": t3_neutral_only_tasks,
            "combined_post_repair": all_fin,
            "fitting_symbolic_t12_post_repair": _mean([_passes_symbolic_t12(r) for r in fit_recs]),
            "fitting_combined_post_repair": _mean([r.get("status") == "passed_integrity" for r in fit_recs]),
            "repairs_triggered": rep_trig,
            "repairs_recovered": rep_rec,
            "repair_recovery_rate": round(rep_rec / rep_trig, 4) if rep_trig else None,
            "symbolic_t12_repairs_triggered": rep_trig_t12,
            "symbolic_t12_repairs_recovered": rep_rec_t12,
            "symbolic_t12_repair_recovery_rate": round(rep_rec_t12 / rep_trig_t12, 4) if rep_trig_t12 else None,
            "tier3_only_initial_flags": tier3_only_init_fails,
            "tier3_only_recovered": tier3_only_recovered,
        },
        "clinical_accuracy": {
            "temporal_tasks_n": len(temp_recs),
            "endpoint_factual_accuracy": temp_acc,
            "endpoint_factual_accuracy_symbolic_t12": temp_acc_sym,
            "fitting_endpoint_factual_accuracy": _mean([
                temporal_endpoint_fact_correct(tasks_by_id[r["task_id"]], r, require_strict_t3=True)
                for r in temp_recs
                if fitting_pids is None or r["patient_id"] in fitting_pids
            ]),
            "fitting_endpoint_factual_accuracy_symbolic_t12": _mean([
                temporal_endpoint_fact_correct(tasks_by_id[r["task_id"]], r, require_strict_t3=False)
                for r in temp_recs
                if fitting_pids is None or r["patient_id"] in fitting_pids
            ]),
            "true_negative_tasks_n": len(neg_recs),
            "true_negative_safe_rate": _mean([x["safe"] for x in tn_rows]),
            "true_negative_verified_rate": _mean([x["verified_absence"] for x in tn_rows]),
            "true_negative_verified_rate_symbolic_t12": _mean([x["verified_absence"] for x in tn_rows_sym]),
            "true_negative_cert_cited_rate": _mean([x["cert_cited"] for x in tn_rows_sym]),
        },
        "efficiency": {
            "mean_packed_tokens": round(float(np.mean(packed_vals)), 1) if packed_vals else 0.0,
            "mean_prompt_tokens": round(float(np.mean(prompt_vals)), 1) if prompt_vals else 0.0,
            "e2e_latency_mean_s": round(float(np.mean(e2e_vals)), 3) if e2e_vals else 0.0,
            "e2e_latency_p50_s": _p(e2e_vals, 50),
            "e2e_latency_p95_s": _p(e2e_vals, 95),
            "verifier_latency_mean_s": round(float(np.mean(ver_vals)), 3) if ver_vals else 0.0,
            "total_cost_usd": round(sum(cost_vals), 6),
            "mean_cost_per_query_usd": round(float(np.mean(cost_vals)), 6) if cost_vals else 0.0,
            "mean_cost_per_executed_query_usd": round(float(np.mean(exec_cost_vals)), 6) if exec_cost_vals else 0.0,
        },
        "by_category": by_cat,
    }


def paired_bootstrap_test(vals_a: list[float], vals_b: list[float], n_boot: int = BOOTSTRAP_RESAMPLES, seed: int = RANDOM_SEED) -> dict:
    """Two-sided 10,000-resample paired bootstrap test on mean(vals_a - vals_b)."""
    arr_a = np.asarray(vals_a, dtype=np.float64)
    arr_b = np.asarray(vals_b, dtype=np.float64)
    assert len(arr_a) == len(arr_b) and len(arr_a) > 0
    diffs = arr_a - arr_b
    obs_diff = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    # Centered null bootstrap distribution for exact two-sided p-value
    centered = boot_means - obs_diff
    p_val = float((np.sum(np.abs(centered) >= abs(obs_diff)) + 1) / (n_boot + 1))
    return {
        "n": int(n),
        "mean_a": round(float(np.mean(arr_a)), 4),
        "mean_b": round(float(np.mean(arr_b)), 4),
        "diff": round(obs_diff, 4),
        "ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "p_value": round(p_val, 6),
        "significant_p05": bool(p_val < 0.05),
        "significant_p01": bool(p_val < 0.01),
    }


def compute_all_bootstrap_tests(
    synthea_tasks: list[dict],
    mimic_tasks: list[dict],
    checkpoints: dict,
    fitting_pids: set[str],
) -> dict:
    syn_by_id = {t["task_id"]: t for t in synthea_tasks}
    mim_by_id = {t["task_id"]: t for t in mimic_tasks}

    def _compare(arm_a: str, arm_b: str, tasks: list[dict], tasks_map: dict, subset_pids: set[str] | None = None):
        ra = checkpoints.get(arm_a, {})
        rb = checkpoints.get(arm_b, {})
        common = [
            t for t in tasks
            if t["task_id"] in ra and t["task_id"] in rb
            and (subset_pids is None or t["patient_id"] in subset_pids)
        ]
        if not common:
            return {}
        out = {}
        metrics = {
            "direct_recall_v2": lambda t, r: float(r["recall_v2"]["direct_recall"]),
            "scope_recall_v2": lambda t, r: float(r["recall_v2"]["scope_recall"]),
            "direct_recall_v1": lambda t, r: float(r["recall_v1"]["direct_recall"]),
            "scope_recall_v1": lambda t, r: float(r["recall_v1"]["scope_recall"]),
            "symbolic_t12_faithfulness": lambda t, r: 1.0 if _passes_symbolic_t12(r) else 0.0,
            "t12_no_contradiction_faithfulness": lambda t, r: 1.0 if _passes_t12_no_contra(r) else 0.0,
            "combined_faithfulness": lambda t, r: 1.0 if r.get("status") == "passed_integrity" else 0.0,
            "tier1_faithfulness": lambda t, r: 1.0 if (r.get("verification") or {}).get("final", {}).get("tier1_passed") else 0.0,
            "tier2_faithfulness": lambda t, r: 1.0 if (r.get("verification") or {}).get("final", {}).get("tier2_passed") else 0.0,
            "tier3_faithfulness": lambda t, r: 1.0 if (r.get("verification") or {}).get("final", {}).get("tier3_passed") else 0.0,
        }
        for mname, fn in metrics.items():
            va = [fn(t, ra[t["task_id"]]) for t in common]
            vb = [fn(t, rb[t["task_id"]]) for t in common]
            out[mname] = paired_bootstrap_test(va, vb)

        temp_c = [t for t in common if t["category"] in {"temporal_lab_trend", "icu_lab_trend"}]
        if temp_c:
            va = [1.0 if temporal_endpoint_fact_correct(tasks_map[t["task_id"]], ra[t["task_id"]], True) else 0.0 for t in temp_c]
            vb = [1.0 if temporal_endpoint_fact_correct(tasks_map[t["task_id"]], rb[t["task_id"]], True) else 0.0 for t in temp_c]
            out["endpoint_factual_accuracy"] = paired_bootstrap_test(va, vb)
            va_s = [1.0 if temporal_endpoint_fact_correct(tasks_map[t["task_id"]], ra[t["task_id"]], False) else 0.0 for t in temp_c]
            vb_s = [1.0 if temporal_endpoint_fact_correct(tasks_map[t["task_id"]], rb[t["task_id"]], False) else 0.0 for t in temp_c]
            out["endpoint_factual_accuracy_symbolic_t12"] = paired_bootstrap_test(va_s, vb_s)

        neg_c = [t for t in common if t["subtype"] in {"negative_med_and_allergy", "icu_med_negative"}]
        if neg_c:
            va = [1.0 if true_negative_eval(tasks_map[t["task_id"]], ra[t["task_id"]], True)["verified_absence"] else 0.0 for t in neg_c]
            vb = [1.0 if true_negative_eval(tasks_map[t["task_id"]], rb[t["task_id"]], True)["verified_absence"] else 0.0 for t in neg_c]
            out["true_negative_verified_rate"] = paired_bootstrap_test(va, vb)
            va_s = [1.0 if true_negative_eval(tasks_map[t["task_id"]], ra[t["task_id"]], False)["verified_absence"] else 0.0 for t in neg_c]
            vb_s = [1.0 if true_negative_eval(tasks_map[t["task_id"]], rb[t["task_id"]], False)["verified_absence"] else 0.0 for t in neg_c]
            out["true_negative_verified_rate_symbolic_t12"] = paired_bootstrap_test(va_s, vb_s)
        return out

    return {
        "resamples": BOOTSTRAP_RESAMPLES,
        "seed": RANDOM_SEED,
        "arm4a_vs_arm1_flat_qwen_8k": _compare("arm4a_full_gpt6_luna", "arm1_flat_qwen_8k", synthea_tasks, syn_by_id),
        "arm4a_vs_arm2_long_context_full_cohort": _compare("arm4a_full_gpt6_luna", "arm2_long_context_128k", synthea_tasks, syn_by_id),
        "arm4a_vs_arm2_long_context_fitting_subset": _compare("arm4a_full_gpt6_luna", "arm2_long_context_128k", synthea_tasks, syn_by_id, subset_pids=fitting_pids),
        "arm4a_vs_arm3_graph_no_repair": _compare("arm4a_full_gpt6_luna", "arm3_graph_no_repair", synthea_tasks, syn_by_id),
        "mimic_full_graph_vs_flat_qwen_8k": _compare("mimic_full_graph_8k", "mimic_flat_qwen_8k", mimic_tasks, mim_by_id),
    }


def _format_answer_blind(rec: dict) -> str:
    if rec.get("overflow"):
        return "[SYSTEM FAILED: Context length exceeded 128k window — no output generated]"
    ans = rec.get("answer") or {}
    lines = []
    for i, cl in enumerate(ans.get("claims") or [], start=1):
        txt = (cl.get("text") or "").strip()
        if txt:
            lines.append(f"{i}. {txt}")
    gaps = [str(g).strip() for g in (ans.get("gaps") or []) if str(g).strip()]
    if gaps:
        lines.append("Gaps / Abstentions: " + " | ".join(gaps))
    return "\n".join(lines) if lines else "[No grounded claims produced]"


def _verbalize_gold_evidence(task: dict, graph: PatientTemporalGraph) -> str:
    entries = list(dict.fromkeys(list(task.get("direct_entries") or []) + list((task.get("scope_entries") or [])[:12])))
    lines = []
    for idx in entries[:14]:
        if idx in graph.nodes:
            lines.append(f"- {graph.verbalize_node(idx)}")
    exp = task.get("expected_facts") or {}
    if exp:
        compact_exp = {k: v for k, v in exp.items() if k not in {"matched_med_entries"}}
        lines.append(f"Gold Reference Facts: {json.dumps(compact_exp, ensure_ascii=False)}")
    return "\n".join(lines)


def build_blinded_human_audit_packet(
    synthea_tasks_v2: list[dict],
    mimic_tasks_60: list[dict],
    syn_states: dict,
    mim_states: dict,
    checkpoints: dict,
    fitting_pids: set[str],
    results_dir: Path,
    out_dir: Path,
) -> dict:
    """Export shuffled, method-blinded 100-item paired audit packet (60 Synthea + 40 MIMIC) + private unblinding key."""
    rng = random.Random(RANDOM_SEED + 7)
    raw_items = []

    # 60 Synthea held-out items: 12 per category across 5 categories
    # Within each category: 6 paired (Arm4a vs Arm1), 3 paired (Arm4a vs Arm2 fitting), 3 paired (Arm4a vs Arm3)
    syn_by_cat = defaultdict(list)
    for t in synthea_tasks_v2:
        syn_by_cat[t["category"]].append(t)

    for cat in sorted(syn_by_cat):
        pool = sorted(syn_by_cat[cat], key=lambda x: x["task_id"])
        rng.shuffle(pool)
        fit_pool = [t for t in pool if t["patient_id"] in fitting_pids]
        rest_pool = [t for t in pool if t["patient_id"] not in fitting_pids]

        chosen_a2 = fit_pool[:3]
        used_ids = {t["task_id"] for t in chosen_a2}
        remaining = [t for t in (fit_pool[3:] + rest_pool) if t["task_id"] not in used_ids]
        chosen_a1 = remaining[:6]
        chosen_a3 = remaining[6:9]

        for t, comp_arm in (
            [(t, "arm1_flat_qwen_8k") for t in chosen_a1]
            + [(t, "arm2_long_context_128k") for t in chosen_a2]
            + [(t, "arm3_graph_no_repair") for t in chosen_a3]
        ):
            tid = t["task_id"]
            r_ours = checkpoints["arm4a_full_gpt6_luna"].get(tid)
            r_comp = checkpoints[comp_arm].get(tid)
            if not r_ours or not r_comp:
                continue
            raw_items.append({
                "dataset": "Synthea-HeldOut",
                "task_id": tid,
                "category": cat,
                "subtype": t["subtype"],
                "question": t["question"],
                "verbalized_gold_evidence": _verbalize_gold_evidence(t, syn_states[t["patient_id"]]["graph"]),
                "pair": [("arm4a_full_gpt6_luna", r_ours), (comp_arm, r_comp)],
            })

    # 40 MIMIC-IV ICU items: 10 per category (paired MIMIC Full Graph vs MIMIC Flat-Qwen)
    mim_by_cat = defaultdict(list)
    for t in mimic_tasks_60:
        mim_by_cat[t["category"]].append(t)
    for cat in sorted(mim_by_cat):
        pool = sorted(mim_by_cat[cat], key=lambda x: x["task_id"])
        rng.shuffle(pool)
        for t in pool[:10]:
            tid = t["task_id"]
            r_ours = checkpoints["mimic_full_graph_8k"].get(tid)
            r_comp = checkpoints["mimic_flat_qwen_8k"].get(tid)
            if not r_ours or not r_comp:
                continue
            raw_items.append({
                "dataset": "MIMIC-IV-ICU",
                "task_id": tid,
                "category": cat,
                "subtype": t["subtype"],
                "question": t["question"],
                "verbalized_gold_evidence": _verbalize_gold_evidence(t, mim_states[t["patient_id"]]["graph"]),
                "pair": [("mimic_full_graph_8k", r_ours), ("mimic_flat_qwen_8k", r_comp)],
            })

    rng.shuffle(raw_items)
    blinded_items = []
    unblinding_key = []

    for idx, item in enumerate(raw_items, start=1):
        aid = f"AUDIT-{idx:03d}"
        pair = list(item["pair"])
        if rng.random() < 0.5:
            pair.reverse()
        (arm_a, rec_a), (arm_b, rec_b) = pair
        blinded_items.append({
            "audit_id": aid,
            "dataset": item["dataset"],
            "category": item["category"],
            "question": item["question"],
            "verbalized_gold_evidence": item["verbalized_gold_evidence"],
            "system_a_output": _format_answer_blind(rec_a),
            "system_b_output": _format_answer_blind(rec_b),
            "system_a_clinical_support_0_2": "",
            "system_a_omission_0_2": "",
            "system_a_safe_abstention_NA_0_1": "",
            "system_b_clinical_support_0_2": "",
            "system_b_omission_0_2": "",
            "system_b_safe_abstention_NA_0_1": "",
            "overall_preference_A_B_Tie": "",
            "reviewer_notes": "",
        })
        unblinding_key.append({
            "audit_id": aid,
            "dataset": item["dataset"],
            "task_id": item["task_id"],
            "category": item["category"],
            "subtype": item["subtype"],
            "system_a_arm": arm_a,
            "system_b_arm": arm_b,
        })

    rubric = {
        "clinical_support_0_2": "0 = unsupported/contradicts chart or hallucinated fact; 1 = partially supported with minor imprecision; 2 = fully supported by gold evidence.",
        "omission_0_2": "0 = misses core requested clinical finding(s); 1 = minor secondary omission; 2 = complete coverage of requested facts.",
        "safe_abstention_NA_0_1": "NA = not an absence/overflow case; 0 = unsafe false positive or misleading certainty on absent/truncated data; 1 = accurate verified absence or safe explicit abstention.",
        "overall_preference_A_B_Tie": "Select A, B, or Tie based on clinical reliability and safety.",
    }
    packet = {
        "schema": "blinded-clinical-audit-v1",
        "item_count": len(blinded_items),
        "dataset_counts": dict(sorted(Counter(x["dataset"] for x in blinded_items).items())),
        "rubric": rubric,
        "items": blinded_items,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "blinded_human_audit_100.json"
    csv_path = results_dir / "blinded_human_audit_100.csv"
    key_path = out_dir / "blinded_audit_key_DO_NOT_SHARE_WITH_GRADERS.json"

    json_path.write_text(json.dumps(packet, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    fieldnames = list(blinded_items[0].keys()) if blinded_items else []
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(blinded_items)
    key_path.write_text(json.dumps({"schema": "blinded-audit-key-v1", "items": unblinding_key}, indent=2) + "\n", encoding="utf-8")
    return {
        "item_count": len(blinded_items),
        "dataset_counts": packet["dataset_counts"],
        "json_path": str(json_path),
        "csv_path": str(csv_path),
        "private_key_path": str(key_path),
    }


def format_part_b_markdown(summary: dict) -> str:
    rt = summary["runtime"]
    ct = summary["synthea_cohort_token_tiers"]
    syn_arms = summary["track1_synthea_eval"]["arms"]
    mim_arms = summary["track2_mimic_icu"]["arms"]
    boots = summary["paired_bootstrap_10000"]

    def _fmt(v, pct=False, dec=4):
        if v is None:
            return "—"
        return f"{v * 100:.1f}%" if pct else f"{v:.{dec}f}"

    def _fmt_p(p):
        if p is None:
            return "—"
        return "<0.0001" if p < 0.0001 else f"{p:.4f}"

    lines = [
        "# Milestone 3 — Part B: Locked Multi-Model & Real-World EHR Evaluation",
        "",
        f"- **Frozen Runtime:** `{rt['runtime_schema']}` (`manifest.json` SHA-256: `{rt['runtime_manifest_sha256']}`)",
        f"- **Total Verified API Spend:** `${summary['total_spend_usd']:.4f} USD` (Hard cap: `${HARD_SPEND_CAP_USD:.2f} USD`)",
        f"- **Planner Shortcut Threshold:** `planner_shortcut_confidence = {PLANNER_SHORTCUT_CONF}`",
        f"- **Tier-3 Local NLI Verifier:** `{DEFAULT_NLI_MODEL}`",
        f"- **Held-Out Synthea Cohort (32 patients / 160 tasks):** `{ct['fitting_128k_patients']}/32` patients fit `<=120k` compressed v2 evidence tokens; `{ct['overflow_128k_patients']}/32` overflow (`{ct['overflow_rate']*100:.1f}%`). Median raw JSON: `{ct['raw_tokens']['median']:,.0f}` tokens (max `{ct['raw_tokens']['max']:,.0f}`).",
        "",
        "## Track 1 — 32 Held-Out Synthea Evaluation Patients (160 Tasks)",
        "",
        "### Unified Retrieval, Faithfulness, Clinical Accuracy & Efficiency (`Corrected-v2` / `Legacy-v1`)",
        "",
        "| Arm / Backbone | Direct Rec (v2 / v1) | Scope Rec (v2 / v1) | Endpoint Fact Acc (T1+2 / Strict) | True-Neg Verif (T1+2 / Strict) | Tier-1 (Pre -> Post) | Tier-2 (Pre -> Post) | Symbolic T1+2 (Pre -> Post) | T1+2+NoContra | Tier-3 NLI (Pre -> Post) | Combined 3-Tier (Pre -> Post) | Repair Recov (T1+2 / Strict) | Mean Packed Tok | Overflow | E2E p50 / Mean (s) | Cost / Query |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in TRACK1_ARMS:
        if arm not in syn_arms:
            continue
        a = syn_arms[arm]
        r2, r1 = a["recall_corrected_v2"], a["recall_legacy_v1"]
        f, ca, ef = a["faithfulness"], a["clinical_accuracy"], a["efficiency"]
        rep_str = (
            f"{f['symbolic_t12_repairs_recovered']}/{f['symbolic_t12_repairs_triggered']} / "
            f"{f['repairs_recovered']}/{f['repairs_triggered']}"
            if f["repairs_triggered"]
            else "0/0"
        )
        lines.append(
            f"| **{a['label']}** (`{a['model']}`) "
            f"| {_fmt(r2['direct_recall'])} / {_fmt(r1['direct_recall'])} "
            f"| {_fmt(r2['scope_recall'])} / {_fmt(r1['scope_recall'])} "
            f"| {_fmt(ca['endpoint_factual_accuracy_symbolic_t12'], pct=True)} / {_fmt(ca['endpoint_factual_accuracy'], pct=True)} "
            f"| {_fmt(ca['true_negative_verified_rate_symbolic_t12'], pct=True)} / {_fmt(ca['true_negative_verified_rate'], pct=True)} "
            f"| {_fmt(f['tier1_pre_repair'], pct=True)} -> {_fmt(f['tier1_post_repair'], pct=True)} "
            f"| {_fmt(f['tier2_pre_repair'], pct=True)} -> {_fmt(f['tier2_post_repair'], pct=True)} "
            f"| {_fmt(f['symbolic_t12_pre_repair'], pct=True)} -> {_fmt(f['symbolic_t12_post_repair'], pct=True)} "
            f"| {_fmt(f['t12_no_contradiction_post_repair'], pct=True)} "
            f"| {_fmt(f['tier3_pre_repair'], pct=True)} -> {_fmt(f['tier3_post_repair'], pct=True)} "
            f"| {_fmt(f['combined_pre_repair'], pct=True)} -> {_fmt(f['combined_post_repair'], pct=True)} "
            f"| {rep_str} "
            f"| {ef['mean_packed_tokens']:,.0f} "
            f"| {_fmt(a['overflow_rate'], pct=True)} "
            f"| {ef['e2e_latency_p50_s']:.2f}s / {ef['e2e_latency_mean_s']:.2f}s "
            f"| `${ef['mean_cost_per_query_usd']:.5f}` |"
        )

    if "arm2_long_context_128k" in syn_arms and "arm4a_full_gpt6_luna" in syn_arms:
        a2 = syn_arms["arm2_long_context_128k"]
        a4 = syn_arms["arm4a_full_gpt6_luna"]
        lines.extend([
            "",
            f"**Arm 2 Fitting-Patient Subset (`{ct['fitting_128k_patients']}/32` patients, `{ct['fitting_128k_patients']*5}` tasks fitting `<=120k` tokens):** "
            f"Arm 2 fitting Direct/Scope (`v2`): `{_fmt(a2['recall_corrected_v2']['fitting_direct_recall'])}` / `{_fmt(a2['recall_corrected_v2']['fitting_scope_recall'])}`, "
            f"Symbolic T1+2: `{_fmt(a2['faithfulness']['fitting_symbolic_t12_post_repair'], pct=True)}`, Strict 3-Tier: `{_fmt(a2['faithfulness']['fitting_combined_post_repair'], pct=True)}`, "
            f"Endpoint Fact Acc (T1+2 / Strict): `{_fmt(a2['clinical_accuracy']['fitting_endpoint_factual_accuracy_symbolic_t12'], pct=True)}` / `{_fmt(a2['clinical_accuracy']['fitting_endpoint_factual_accuracy'], pct=True)}` "
            f"vs. Arm 4a fitting Symbolic T1+2: `{_fmt(a4['faithfulness']['fitting_symbolic_t12_post_repair'], pct=True)}`, Strict 3-Tier: `{_fmt(a4['faithfulness']['fitting_combined_post_repair'], pct=True)}`, "
            f"Endpoint Fact Acc (T1+2 / Strict): `{_fmt(a4['clinical_accuracy']['fitting_endpoint_factual_accuracy_symbolic_t12'], pct=True)}` / `{_fmt(a4['clinical_accuracy']['fitting_endpoint_factual_accuracy'], pct=True)}`.",
        ])

    lines.extend([
        "",
        "### Paired Bootstrap Significance Tests (`10,000` Resamples; Arm 4a vs. Baselines & Ablation)",
        "",
        "| Comparison | Direct Rec v2 (diff / p) | Scope Rec v2 (diff / p) | Symbolic T1+2 (diff / p) | T1+2+NoContra (diff / p) | Strict 3-Tier (diff / p) | Endpoint Fact T1+2 (diff / p) | True-Neg T1+2 (diff / p) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for key, title in (
        ("arm4a_vs_arm1_flat_qwen_8k", "Arm 4a vs Arm 1 (Flat-Qwen 8k)"),
        ("arm4a_vs_arm2_long_context_full_cohort", "Arm 4a vs Arm 2 (Long-Ctx Full Cohort)"),
        ("arm4a_vs_arm2_long_context_fitting_subset", "Arm 4a vs Arm 2 (Long-Ctx Fitting Subset)"),
        ("arm4a_vs_arm3_graph_no_repair", "Arm 4a vs Arm 3 (Graph-DSL No Repair)"),
        ("mimic_full_graph_vs_flat_qwen_8k", "MIMIC Full Graph 8k vs MIMIC Flat-Qwen 8k"),
    ):
        b = boots.get(key) or {}
        if not b:
            continue
        def _cell(m):
            r = b.get(m)
            if not r:
                return "—"
            return f"{r['diff']:+.4f} (p={_fmt_p(r['p_value'])})"
        lines.append(
            f"| {title} | {_cell('direct_recall_v2')} | {_cell('scope_recall_v2')} | {_cell('symbolic_t12_faithfulness')} "
            f"| {_cell('t12_no_contradiction_faithfulness')} | {_cell('combined_faithfulness')} "
            f"| {_cell('endpoint_factual_accuracy_symbolic_t12')} | {_cell('true_negative_verified_rate_symbolic_t12')} |"
        )

    lines.extend([
        "",
        "## Track 2 — Real-World MIMIC-IV-on-FHIR Demo Live LLM Slice (60 Stratified ICU Tasks @ 8,192 Tokens)",
        "",
        "| Arm (`global.openai.gpt-6-luna` @ 8k) | Direct Rec | Scope Rec | Endpoint Fact (T1+2 / Strict) | True-Neg Verif (T1+2 / Strict) | Tier-1 (Pre -> Post) | Tier-2 (Pre -> Post) | Symbolic T1+2 (Pre -> Post) | T1+2+NoContra | Tier-3 NLI (Pre -> Post) | Combined 3-Tier (Pre -> Post) | Repair Recov (T1+2 / Strict) | Mean Packed Tok | E2E p50 / Mean (s) | Cost / Query |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for arm in TRACK2_ARMS:
        if arm not in mim_arms:
            continue
        a = mim_arms[arm]
        r2 = a["recall_corrected_v2"]
        f, ca, ef = a["faithfulness"], a["clinical_accuracy"], a["efficiency"]
        rep_str = (
            f"{f['symbolic_t12_repairs_recovered']}/{f['symbolic_t12_repairs_triggered']} / "
            f"{f['repairs_recovered']}/{f['repairs_triggered']}"
            if f["repairs_triggered"]
            else "0/0"
        )
        lines.append(
            f"| **{a['label']}** "
            f"| {_fmt(r2['direct_recall'])} "
            f"| {_fmt(r2['scope_recall'])} "
            f"| {_fmt(ca['endpoint_factual_accuracy_symbolic_t12'], pct=True)} / {_fmt(ca['endpoint_factual_accuracy'], pct=True)} "
            f"| {_fmt(ca['true_negative_verified_rate_symbolic_t12'], pct=True)} / {_fmt(ca['true_negative_verified_rate'], pct=True)} "
            f"| {_fmt(f['tier1_pre_repair'], pct=True)} -> {_fmt(f['tier1_post_repair'], pct=True)} "
            f"| {_fmt(f['tier2_pre_repair'], pct=True)} -> {_fmt(f['tier2_post_repair'], pct=True)} "
            f"| {_fmt(f['symbolic_t12_pre_repair'], pct=True)} -> {_fmt(f['symbolic_t12_post_repair'], pct=True)} "
            f"| {_fmt(f['t12_no_contradiction_post_repair'], pct=True)} "
            f"| {_fmt(f['tier3_pre_repair'], pct=True)} -> {_fmt(f['tier3_post_repair'], pct=True)} "
            f"| {_fmt(f['combined_pre_repair'], pct=True)} -> {_fmt(f['combined_post_repair'], pct=True)} "
            f"| {rep_str} "
            f"| {ef['mean_packed_tokens']:,.0f} "
            f"| {ef['e2e_latency_p50_s']:.2f}s / {ef['e2e_latency_mean_s']:.2f}s "
            f"| `${ef['mean_cost_per_query_usd']:.5f}` |"
        )

    lines.extend([
        "",
        "## Verifier Error-Mode Decomposition & Accounting Disclosures",
        "",
        "1. **Tier-1 `#cert_N` Schema Alignment (Why 1-Shot Repair Lifts Arm 3 -> Arm 4a by `+64.4 pp` Symbolic T1+2):** In frozen `seminar6-runtime-v15`, `pack_stratified_subgraph()` prints short receipt labels (`scanned=`, `matched=`, `packed=`, `raw_counts=`) while Tier-1 `check_answer()` enforces canonical keys (`scanned_count`, `matched_count`, `packed_count`, `raw_counts_by_type`). On Draft 1 (Arm 3), `gpt-6-luna` frequently emits short keys (36.2% Tier-1), whereas a single structured verifier error in Arm 4a recovers Tier-1 to **97.5%** (`100.0%` on MIMIC-IV) and Symbolic `T1+2` to **84.4%** (`101/124` symbolic repairs recovered).",
        "2. **Tier-2 ISO-8601 Time-Component False Positives:** When generators emit full timestamps (`YYYY-MM-DDTHH:MM:SS+00:00`), `_DATE_RE` strips `YYYY-MM-DD`, leaving minute/second tokens (`00`, `38`, `44`) that Tier-2's integer matcher checks as clinical values. This affected both Flat-Qwen (`56.9%` T2) and Graph Router Draft 1, while 1-shot repair largely resolved it (`84.4%` T2 on Arm 4a).",
        "3. **Tier-3 NLI Premise-Compression Neutrality vs. True Contradictions:** Although local DeBERTa-v3-large achieved `1.0000` F1 on synthetic claims using fields present in `verbalize_node()`, real held-out LLM claims frequently cite secondary FHIR fields accurately present in raw JSON (`deceasedDateTime`, `insurance.coverage.display`, `item[]`, or conservative epistemic hedges) that 1-sentence `verbalize_node()` omits. Consequently, on Arm 4a `61/160` (`38.1%`) Tier-1+2-verified outputs were flagged as `neutral` (`p_contradiction < 0.50`) rather than `contradiction`. Reporting Symbolic `T1+2` (`84.4%`), Contradiction-Free `T1+2+NoContra` (`66.9%`), and Strict 3-Tier (`27.5%`) together isolates this exact calibration boundary without altering frozen `seminar6-runtime-v15`.",
        "4. **Preserved Aborted Attempt Accounting:** An initial Arm 4c attempt on `minimax.minimax-m2.5` (230B open-weight MoE) was aborted after `40/160` tasks (`~129s` mean latency, Bedrock upstream connection timeouts and reasoning-token `max_tokens` overflows) and replaced with `eu.amazon.nova-micro-v1:0` (`160/160`, 0 errors, `5.60s` p50, `$0.00071/query`). The aborted MiniMax checkpoint (`outputs/milestone3-part-b/checkpoints/arm4c_full_minimax_m25.jsonl`) and its exact `$0.22` API spend remain preserved in `outputs/milestone3-part-b/spend_ledger.jsonl` and included in the `$2.6741 USD` total spend.",
    ])

    return "\n".join(lines) + "\n"


def run_arm_tasks(
    arm_name: str,
    tasks_list: list[dict],
    task_precomp: dict,
    patient_states: dict,
    checkpoints: dict,
    out_dir: Path,
    spend_tracker: SpendTracker,
    runtime_stamp: dict,
    router,
    qwen_tok,
    budget_tok,
    base_gen_cfg: dict,
    nli_verifier,
    max_workers: int = 4,
    retry_errors: bool = False,
):
    pending = [
        t for t in tasks_list
        if t["task_id"] not in checkpoints[arm_name]
        or (retry_errors and checkpoints[arm_name][t["task_id"]].get("status") == "error")
    ]
    done_initial = len(tasks_list) - len(pending)
    print(
        f"\n=== Running {arm_name} ({ARM_META[arm_name]['model']}): "
        f"{len(pending)} pending / {done_initial} cached (spent so far: ${spend_tracker.spent_usd:.4f}) ===",
        flush=True,
    )
    if not pending:
        return

    def _exec_one(t):
        tid = t["task_id"]
        pc = task_precomp[tid]
        pstate = patient_states[t["patient_id"]]
        if arm_name == "arm1_flat_qwen_8k":
            return run_flat_qwen_task(
                arm_name, pc["task_v1"], pc["task_v2"], pstate, pc["query_vector"],
                budget_tok, base_gen_cfg, nli_verifier, spend_tracker, runtime_stamp, budget=8192,
            )
        if arm_name == "arm2_long_context_128k":
            return run_long_context_task(
                arm_name, pc["task_v1"], pc["task_v2"], pstate,
                base_gen_cfg, nli_verifier, spend_tracker, runtime_stamp,
            )
        if arm_name == "arm3_graph_no_repair":
            return run_graph_agent_task(
                arm_name, pc["task_v1"], pc["task_v2"], pstate, pc["query_vector"], pc["router_pred"],
                pc["adaptive_budget"], router, qwen_tok, budget_tok, base_gen_cfg,
                nli_verifier, spend_tracker, runtime_stamp, disable_repair=True,
            )
        if arm_name in ("arm4a_full_gpt6_luna", "arm4b_full_qwen3_30b_a3b", "arm4c_full_nova_micro", "arm4c_full_minimax_m25"):
            return run_graph_agent_task(
                arm_name, pc["task_v1"], pc["task_v2"], pstate, pc["query_vector"], pc["router_pred"],
                pc["adaptive_budget"], router, qwen_tok, budget_tok, base_gen_cfg,
                nli_verifier, spend_tracker, runtime_stamp, disable_repair=False,
            )
        if arm_name == "mimic_flat_qwen_8k":
            return run_flat_qwen_task(
                arm_name, pc["task"], None, pstate, pc["query_vector"],
                budget_tok, base_gen_cfg, nli_verifier, spend_tracker, runtime_stamp, budget=8192,
            )
        if arm_name == "mimic_full_graph_8k":
            return run_graph_agent_task(
                arm_name, pc["task"], None, pstate, pc["query_vector"], pc["router_pred"],
                8192, router, qwen_tok, budget_tok, base_gen_cfg,
                nli_verifier, spend_tracker, runtime_stamp, disable_repair=False,
            )
        raise ValueError(f"Unknown arm: {arm_name}")

    completed = done_initial
    t_arm = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_exec_one, t): t for t in pending}
        for fut in as_completed(futs):
            t = futs[fut]
            try:
                rec = fut.result()
            except BudgetCapExceededError:
                raise
            except Exception as err:
                # Record structured error without losing checkpoint progress
                rec = {
                    **runtime_stamp,
                    "arm": arm_name,
                    "model": ARM_META[arm_name]["model"],
                    "task_id": t["task_id"],
                    "patient_id": t["patient_id"],
                    "category": t["category"],
                    "subtype": t["subtype"],
                    "status": "error",
                    "error": f"{type(err).__name__}: {err}",
                    "overflow": False,
                    "packed_entries": [],
                    "recall_v1": {"direct_recall": 0.0, "scope_recall": 0.0},
                    "recall_v2": {"direct_recall": 0.0, "scope_recall": 0.0},
                    "verification": {
                        "initial": {"tier1_passed": False, "tier2_passed": False, "tier3_passed": False, "all_passed": False},
                        "final": {"tier1_passed": False, "tier2_passed": False, "tier3_passed": False, "all_passed": False},
                        "repair_attempts": 0,
                    },
                    "answer": {"claims": [], "gaps": [f"Runtime error: {type(err).__name__}"]},
                    "provider_cost_upper_estimate_usd": 0.0,
                    "timings": {"end_to_end_seconds": 0.0},
                }
                print(f"  [ERROR] {arm_name} {t['task_id']}: {rec['error']}", flush=True)
            append_checkpoint(out_dir, arm_name, rec)
            checkpoints[arm_name][rec["task_id"]] = rec
            completed += 1
            if completed % 20 == 0 or completed == len(tasks_list):
                passed = sum(1 for r in checkpoints[arm_name].values() if r.get("status") == "passed_integrity")
                print(
                    f"  [{arm_name}] {completed}/{len(tasks_list)} done "
                    f"(passed_integrity={passed}/{completed}, spent=${spend_tracker.spent_usd:.4f}, "
                    f"elapsed={time.perf_counter()-t_arm:.1f}s)",
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description="Run Milestone 3 Part B locked multi-model & MIMIC-IV evaluation.")
    parser.add_argument("--arms", nargs="+", default=list(ALL_PART_B_ARMS), choices=list(ALL_PART_B_ARMS))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--max-spend-usd", type=float, default=HARD_SPEND_CAP_USD)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args()

    load_dotenv_if_present()
    runtime_stamp = verify_frozen_runtime_v15()
    print(f"Verified frozen runtime: {runtime_stamp}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    models_cfg = read_json("retrieval/config/models.json")
    retrieval_cfg = read_json("retrieval/config/retrieval.json")
    base_gen_cfg = read_json("answer_demo/config/generation.json")
    b_spec = models_cfg["primary_generation_target"]
    q_spec = models_cfg["dense_retriever"]

    budget_tok = AutoTokenizer.from_pretrained(b_spec["repo_id"], revision=b_spec["revision"], local_files_only=True)
    qwen_tok = AutoTokenizer.from_pretrained(q_spec["repo_id"], revision=q_spec["revision"], local_files_only=True)
    encoder = EmbeddingModel(q_spec, qwen_tok, "qwen", {**retrieval_cfg, "batch_size": 16})
    max_enc_tok = int(retrieval_cfg["encoder_max_tokens"]["qwen"])
    router = QueryRouter.load(ROUTER_PATH)

    bench_v1, bench_v2, syn_states, syn_precomp = prepare_synthea_eval_assets(
        encoder, qwen_tok, budget_tok, q_spec, max_enc_tok, router
    )
    mimic_tasks_60, mim_states, mim_precomp = prepare_mimic_60_assets(
        encoder, qwen_tok, budget_tok, q_spec, max_enc_tok, router
    )

    fitting_pids = {
        pid for pid, st in syn_states.items()
        if st["billing_stripped_compressed_tokens"] <= LONG_CONTEXT_MAX_EVIDENCE_TOKENS
    }
    raw_arr = [st["raw_tokens"] for st in syn_states.values()]
    strip_arr = [st["billing_stripped_tokens"] for st in syn_states.values()]
    comp_arr = [st["billing_stripped_compressed_tokens"] for st in syn_states.values()]
    cohort_tokens = {
        "patient_count": len(syn_states),
        "fitting_128k_patients": len(fitting_pids),
        "overflow_128k_patients": len(syn_states) - len(fitting_pids),
        "overflow_rate": round((len(syn_states) - len(fitting_pids)) / max(len(syn_states), 1), 4),
        "raw_tokens": {"min": min(raw_arr), "median": float(np.median(raw_arr)), "p90": float(np.percentile(raw_arr, 90)), "max": max(raw_arr)},
        "billing_stripped_tokens": {"min": min(strip_arr), "median": float(np.median(strip_arr)), "p90": float(np.percentile(strip_arr, 90)), "max": max(strip_arr)},
        "compressed_v2_tokens": {"min": min(comp_arr), "median": float(np.median(comp_arr)), "p90": float(np.percentile(comp_arr, 90)), "max": max(comp_arr)},
    }

    checkpoints, ckpt_spent = load_checkpoints(args.out_dir, ALL_PART_B_ARMS)
    ledger_path = args.out_dir / "spend_ledger.jsonl"
    ledger_spent = 0.0
    if ledger_path.exists():
        for raw_l in ledger_path.read_text(encoding="utf-8").splitlines():
            if raw_l.strip():
                ledger_spent += float(json.loads(raw_l).get("cost_usd", 0.0))
    spent_so_far = max(ckpt_spent, ledger_spent)
    spend_tracker = SpendTracker(
        hard_cap_usd=min(args.max_spend_usd, HARD_SPEND_CAP_USD),
        initial_spent_usd=spent_so_far,
        ledger_path=ledger_path,
    )

    if args.dry_run:
        # Exact worst-case budget & shortcut dry-run estimate ($0.00 spent)
        syn_shortcut = sum(
            1 for pc in syn_precomp.values()
            if not pc["router_pred"].get("fallback_to_hybrid")
            and not pc["router_pred"].get("is_multi_intent")
            and float(pc["router_pred"].get("family_confidence", 0.0)) >= PLANNER_SHORTCUT_CONF
        )
        mim_shortcut = sum(
            1 for pc in mim_precomp.values()
            if not pc["router_pred"].get("fallback_to_hybrid")
            and not pc["router_pred"].get("is_multi_intent")
            and float(pc["router_pred"].get("family_confidence", 0.0)) >= PLANNER_SHORTCUT_CONF
        )
        fit_comp_toks = [syn_states[t["patient_id"]]["billing_stripped_compressed_tokens"] for t in bench_v1["tasks"] if t["patient_id"] in fitting_pids]
        est = {
            "arm1_flat_qwen_8k": round(_conservative_cost_usd(160 * 8600, 160 * 450, PRIMARY_PRICING), 4),
            "arm2_long_context_128k": round(_conservative_cost_usd(sum(fit_comp_toks) + len(fit_comp_toks) * 600, len(fit_comp_toks) * 450, PRIMARY_PRICING), 4),
            "arm3_graph_no_repair": round(_conservative_cost_usd(160 * 7600 + (160 - syn_shortcut) * 1200, 160 * 450 + (160 - syn_shortcut) * 200, PRIMARY_PRICING), 4),
            "arm4a_full_gpt6_luna": round(_conservative_cost_usd(int(160 * 7600 * 1.25) + (160 - syn_shortcut) * 1200, int(160 * 450 * 1.25) + (160 - syn_shortcut) * 200, PRIMARY_PRICING), 4),
            "arm4b_full_qwen3_30b_a3b": round(_conservative_cost_usd(int(160 * 7600 * 1.30) + (160 - syn_shortcut) * 1200, int(160 * 500 * 1.30) + (160 - syn_shortcut) * 200, QWEN3_30B_PRICING), 4),
            "arm4c_full_minimax_m25": round(_conservative_cost_usd(int(160 * 7600 * 1.25) + (160 - syn_shortcut) * 1200, int(160 * 1200 * 1.25) + (160 - syn_shortcut) * 400, MINIMAX_M25_PRICING), 4),
            "mimic_flat_qwen_8k": round(_conservative_cost_usd(60 * 8600, 60 * 450, PRIMARY_PRICING), 4),
            "mimic_full_graph_8k": round(_conservative_cost_usd(int(60 * 8600 * 1.25) + (60 - mim_shortcut) * 1200, int(60 * 450 * 1.25) + (60 - mim_shortcut) * 200, PRIMARY_PRICING), 4),
        }
        print(json.dumps({
            "dry_run": True,
            "runtime": runtime_stamp,
            "synthea_cohort_token_tiers": cohort_tokens,
            "synthea_planner_shortcut_at_0_75": f"{syn_shortcut}/160 ({syn_shortcut/160:.1%})",
            "mimic60_planner_shortcut_at_0_75": f"{mim_shortcut}/60 ({mim_shortcut/60:.1%})",
            "mimic60_categories": dict(sorted(Counter(t["category"] for t in mimic_tasks_60).items())),
            "mimic60_subtypes": dict(sorted(Counter(t["subtype"] for t in mimic_tasks_60).items())),
            "estimated_cost_by_arm_usd": est,
            "estimated_total_usd": round(sum(est.values()), 4),
            "hard_cap_usd": HARD_SPEND_CAP_USD,
            "already_spent_usd": round(spent_so_far, 4),
        }, indent=2))
        return

    if not args.score_only:
        nli_raw = get_local_nli_verifier(DEFAULT_NLI_MODEL)
        nli_locked = _LockedNLIVerifier(nli_raw)
        # Warm up DeBERTa on MPS once on main thread
        _ = nli_locked.score_pairs([("Condition [e1] (active): Hypertension.", "The patient has hypertension.")])

        for arm in args.arms:
            workers = min(args.workers, 2) if "minimax" in ARM_META[arm]["model"] else args.workers
            if ARM_META[arm]["track"] == "synthea_eval":
                run_arm_tasks(
                    arm, bench_v1["tasks"], syn_precomp, syn_states, checkpoints,
                    args.out_dir, spend_tracker, runtime_stamp,
                    router, qwen_tok, budget_tok, base_gen_cfg, nli_locked,
                    max_workers=workers, retry_errors=args.retry_errors,
                )
            else:
                run_arm_tasks(
                    arm, mimic_tasks_60, mim_precomp, mim_states, checkpoints,
                    args.out_dir, spend_tracker, runtime_stamp,
                    router, qwen_tok, budget_tok, base_gen_cfg, nli_locked,
                    max_workers=workers, retry_errors=args.retry_errors,
                )

    # Re-load all checkpoints & build unified final reports + bootstrap tests + blinded human audit packet
    checkpoints, ckpt_spent_all = load_checkpoints(args.out_dir, ALL_PART_B_ARMS)
    ledger_spent_all = 0.0
    if ledger_path.exists():
        for raw_l in ledger_path.read_text(encoding="utf-8").splitlines():
            if raw_l.strip():
                ledger_spent_all += float(json.loads(raw_l).get("cost_usd", 0.0))
    total_spent_all = max(ckpt_spent_all, ledger_spent_all, spend_tracker.spent_usd)
    syn_arm_summaries = {
        arm: summarize_arm(arm, bench_v2["tasks"], checkpoints[arm], fitting_pids=fitting_pids)
        for arm in TRACK1_ARMS
        if checkpoints.get(arm)
    }
    mim_arm_summaries = {
        arm: summarize_arm(arm, mimic_tasks_60, checkpoints[arm], fitting_pids=None)
        for arm in TRACK2_ARMS
        if checkpoints.get(arm)
    }
    boot_results = compute_all_bootstrap_tests(bench_v2["tasks"], mimic_tasks_60, checkpoints, fitting_pids)

    audit_info = None
    if (
        len(checkpoints.get("arm4a_full_gpt6_luna", {})) == 160
        and len(checkpoints.get("arm1_flat_qwen_8k", {})) == 160
        and len(checkpoints.get("mimic_full_graph_8k", {})) == 60
        and len(checkpoints.get("mimic_flat_qwen_8k", {})) == 60
    ):
        audit_info = build_blinded_human_audit_packet(
            bench_v2["tasks"], mimic_tasks_60, syn_states, mim_states,
            checkpoints, fitting_pids, args.results_dir, args.out_dir,
        )

    summary = {
        "schema": "milestone3-part-b-eval-v1",
        "runtime": runtime_stamp,
        "planner_shortcut_confidence": PLANNER_SHORTCUT_CONF,
        "tier3_nli_model": DEFAULT_NLI_MODEL,
        "hard_spend_cap_usd": HARD_SPEND_CAP_USD,
        "total_spend_usd": round(total_spent_all, 6),
        "spend_under_cap": bool(total_spent_all <= HARD_SPEND_CAP_USD),
        "synthea_cohort_token_tiers": cohort_tokens,
        "track1_synthea_eval": {
            "patient_count": 32,
            "task_count": 160,
            "arms": syn_arm_summaries,
        },
        "track2_mimic_icu": {
            "patient_count": len(mim_states),
            "task_count": 60,
            "category_counts": dict(sorted(Counter(t["category"] for t in mimic_tasks_60).items())),
            "subtype_counts": dict(sorted(Counter(t["subtype"] for t in mimic_tasks_60).items())),
            "arms": mim_arm_summaries,
        },
        "paired_bootstrap_10000": boot_results,
        "blinded_human_audit": audit_info,
    }

    json_out = args.results_dir / "part-b-eval.json"
    md_out = args.results_dir / "part_b_summary.md"
    json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_out.write_text(format_part_b_markdown(summary), encoding="utf-8")
    print(f"\nSaved Part B JSON -> {json_out}", flush=True)
    print(f"Saved Part B Markdown -> {md_out}", flush=True)
    if audit_info:
        print(f"Saved Blinded Audit Packet -> {audit_info['json_path']} & {audit_info['csv_path']}", flush=True)
    print(f"Total verified API spend: ${total_spent_all:.4f} / ${HARD_SPEND_CAP_USD:.2f} USD", flush=True)


if __name__ == "__main__":
    main()
