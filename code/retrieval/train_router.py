import json
import statistics
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import MultiLabelBinarizer
from transformers import AutoTokenizer

from data_eda.serialization import fingerprint
from data_eda.splits import assert_dev_only
from retrieval.dev_query_dataset import (
    QUERY_FAMILIES,
    RESOURCE_TYPES,
    build_dev_query_dataset,
    build_paraphrase_and_ambiguity_probes,
)
from retrieval.embeddings import EmbeddingModel
from retrieval.router import QueryRouter


ARTIFACT_PATH = Path("data/router/system1_router.joblib")
CACHE_DIR = Path("data/router/query-embeddings")
RESULTS_PATH = Path("retrieval/results/router-cv.json")


def _encode_queries(questions, encoder, spec, source_tag):
    formatted = [
        spec["query_format"].format(instruction=spec["query_instruction"], question=q)
        for q in questions
    ]
    source_hash = fingerprint({"tag": source_tag, "n": len(questions), "texts": formatted})
    vectors, meta = encoder.encode(formatted, source_hash=source_hash, cache=CACHE_DIR)
    return vectors, meta


def _evaluate_multilabel_families(y_true_lists, pred_lists):
    mlb = MultiLabelBinarizer(classes=list(QUERY_FAMILIES))
    Y_true = mlb.fit_transform(y_true_lists)
    Y_pred = mlb.transform(pred_lists)
    return {
        "count": len(y_true_lists),
        "micro_f1": float(f1_score(Y_true, Y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(Y_true, Y_pred, average="macro", zero_division=0)),
        "exact_subset_accuracy": float(accuracy_score(Y_true, Y_pred)),
    }


def _evaluate_predictions(
    y_fam_true,
    fam_preds,
    y_res_true,
    res_preds,
    fallbacks,
    fam_probs_list=None,
    is_multi_flags=None,
    y_fam_multi_true=None,
    fam_multi_preds=None,
    is_ambig_flags=None,
):
    mlb = MultiLabelBinarizer(classes=list(RESOURCE_TYPES))
    Y_true = mlb.fit_transform(y_res_true)
    Y_pred = mlb.transform(res_preds)

    is_ambig = is_ambig_flags or [False] * len(y_fam_true)
    if is_multi_flags is not None:
        single_idx = [i for i, flag in enumerate(is_multi_flags) if not flag and not is_ambig[i]]
        multi_idx = [i for i, flag in enumerate(is_multi_flags) if flag and not is_ambig[i]]
    else:
        single_idx = [i for i in range(len(y_fam_true)) if not is_ambig[i]]
        multi_idx = []
    ambig_idx = [i for i, flag in enumerate(is_ambig) if flag]

    y_single_true = [y_fam_true[i] for i in single_idx]
    y_single_pred = [fam_preds[i] for i in single_idx]
    fb_single = [fallbacks[i] for i in single_idx]

    fam_macro_f1 = float(f1_score(y_single_true, y_single_pred, labels=list(QUERY_FAMILIES), average="macro", zero_division=0))
    fam_weighted_f1 = float(f1_score(y_single_true, y_single_pred, labels=list(QUERY_FAMILIES), average="weighted", zero_division=0))
    fam_acc = float(accuracy_score(y_single_true, y_single_pred))
    cm = confusion_matrix(y_single_true, y_single_pred, labels=list(QUERY_FAMILIES)).tolist()
    fam_report = classification_report(
        y_single_true,
        y_single_pred,
        labels=list(QUERY_FAMILIES),
        output_dict=True,
        zero_division=0,
    )

    res_micro_f1 = float(f1_score(Y_true, Y_pred, average="micro", zero_division=0))
    res_macro_f1 = float(f1_score(Y_true, Y_pred, average="macro", zero_division=0))
    res_macro_recall = float(recall_score(Y_true, Y_pred, average="macro", zero_division=0))
    res_exact_acc = float(accuracy_score(Y_true, Y_pred))
    per_type_report = classification_report(
        Y_true,
        Y_pred,
        target_names=list(RESOURCE_TYPES),
        output_dict=True,
        zero_division=0,
    )

    fb_arr = np.asarray(fb_single, dtype=bool)
    fallback_rate = float(np.mean(fb_arr)) if len(fb_arr) else 0.0
    non_fb_idx = np.where(~fb_arr)[0]
    confident_acc = (
        float(accuracy_score([y_single_true[i] for i in non_fb_idx], [y_single_pred[i] for i in non_fb_idx]))
        if len(non_fb_idx)
        else None
    )

    out = {
        "family_macro_f1": fam_macro_f1,
        "family_weighted_f1": fam_weighted_f1,
        "family_accuracy": fam_acc,
        "confusion_matrix_labels": list(QUERY_FAMILIES),
        "confusion_matrix": cm,
        "family_per_class": {f: fam_report[f] for f in QUERY_FAMILIES},
        "resource_micro_f1": res_micro_f1,
        "resource_macro_f1": res_macro_f1,
        "resource_macro_recall": res_macro_recall,
        "resource_exact_subset_accuracy": res_exact_acc,
        "resource_per_type": {rt: per_type_report[rt] for rt in RESOURCE_TYPES},
        "fallback_rate": fallback_rate,
        "confident_count": int(len(non_fb_idx)),
        "total_count": len(y_single_true),
        "confident_family_accuracy": confident_acc,
    }
    if y_fam_multi_true is not None and fam_multi_preds is not None and multi_idx:
        out["multi_intent"] = _evaluate_multilabel_families(
            [y_fam_multi_true[i] for i in multi_idx],
            [fam_multi_preds[i] for i in multi_idx],
        )
    if ambig_idx:
        out["ambiguous_negative_fallback_rate"] = float(
            np.mean([bool(fallbacks[i]) for i in ambig_idx])
        )
    if fam_probs_list is not None and single_idx:
        max_probs = np.max(np.asarray([fam_probs_list[i] for i in single_idx], dtype=np.float64), axis=1)
        correct = np.asarray([t == p for t, p in zip(y_single_true, y_single_pred)], dtype=bool)
        sweeps = {}
        for thr in (0.45, 0.55, 0.65, 0.75):
            keep = max_probs >= thr
            sweeps[str(thr)] = {
                "fallback_rate": float(1.0 - np.mean(keep)),
                "confident_count": int(np.sum(keep)),
                "confident_accuracy": float(np.mean(correct[keep])) if np.any(keep) else None,
            }
        out["threshold_sweep"] = sweeps
    return out


def run_cv_and_train(n_splits=5, family_threshold=0.55, multi_family_threshold=0.35, resource_threshold=0.40):
    examples = build_dev_query_dataset(seed=42, include_reviewed=True)
    patient_ids = [ex["patient_id"] for ex in examples]
    assert_dev_only(patient_ids)

    questions = [ex["question"] for ex in examples]
    families = [ex["query_family"] for ex in examples]
    family_multilabels = [ex.get("query_families") if "query_families" in ex else [ex["query_family"]] for ex in examples]
    is_multi_flags = [bool(ex.get("is_multi_intent")) for ex in examples]
    is_ambig_flags = [bool(ex.get("is_ambiguous_negative")) for ex in examples]
    template_groups = [ex.get("template_group_id") or ex["id"] for ex in examples]
    res_lists = [ex["target_resource_types"] for ex in examples]

    models_cfg = json.loads(Path("retrieval/config/models.json").read_text())
    retrieval_cfg = json.loads(Path("retrieval/config/retrieval.json").read_text())
    spec = models_cfg["dense_retriever"]
    encode_cfg = {**retrieval_cfg, "batch_size": 32}

    tokenizer = AutoTokenizer.from_pretrained(
        spec["repo_id"],
        revision=spec["revision"],
        local_files_only=True,
        trust_remote_code=False,
    )
    encoder = EmbeddingModel(spec, tokenizer, "qwen", encode_cfg)
    try:
        dev_vectors, dev_embed_meta = _encode_queries(questions, encoder, spec, "dev_queries_v3")
        probes = build_paraphrase_and_ambiguity_probes()
        para_qs = [p["question"] for p in probes["paraphrases"]]
        para_vectors, para_embed_meta = _encode_queries(para_qs, encoder, spec, "dev_paraphrase_probes_v2")
        multi_qs = [p["question"] for p in probes["multi_intent"]]
        multi_vectors, multi_embed_meta = _encode_queries(multi_qs, encoder, spec, "dev_multi_intent_probes_v2")
        amb_qs = probes["ambiguous"]
        amb_vectors, amb_embed_meta = _encode_queries(amb_qs, encoder, spec, "dev_ambiguity_probes_v2")
    finally:
        encoder.close()

    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    folds = list(sgkf.split(questions, families, groups=patient_ids))
    fold_stats = []
    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        tr_pats = {patient_ids[i] for i in tr_idx}
        va_pats = {patient_ids[i] for i in va_idx}
        if tr_pats & va_pats:
            raise ValueError(f"Patient leakage in CV fold {fold_idx}")
        assert_dev_only(tr_pats | va_pats)
        fold_stats.append({
            "fold": fold_idx,
            "train_examples": len(tr_idx),
            "val_examples": len(va_idx),
            "train_patients": len(tr_pats),
            "val_patients": len(va_pats),
        })

    ablations = {}
    for mode in ("tfidf_only", "qwen_only", "hybrid"):
        oof_fam_preds = [None] * len(examples)
        oof_multi_preds = [None] * len(examples)
        oof_res_preds = [None] * len(examples)
        oof_fallbacks = [False] * len(examples)
        oof_probs = [None] * len(examples)
        for tr_idx, va_idx in folds:
            router = QueryRouter(
                family_threshold=family_threshold,
                multi_family_threshold=multi_family_threshold,
                resource_threshold=resource_threshold,
                feature_mode=mode,
            )
            router.fit(
                [questions[i] for i in tr_idx],
                dev_vectors[tr_idx] if mode != "tfidf_only" else None,
                [family_multilabels[i] for i in tr_idx],
                [res_lists[i] for i in tr_idx],
                groups=[template_groups[i] for i in tr_idx],
            )
            preds = router.predict_batch(
                [questions[i] for i in va_idx],
                dev_vectors[va_idx] if mode != "tfidf_only" else None,
            )
            for idx, pred in zip(va_idx, preds):
                oof_fam_preds[idx] = pred["query_family"]
                oof_multi_preds[idx] = pred["predicted_families"]
                oof_res_preds[idx] = pred["predicted_resource_types"]
                oof_fallbacks[idx] = pred["fallback_to_hybrid"]
                oof_probs[idx] = [pred["family_probabilities"][f] for f in QUERY_FAMILIES]
        ablations[mode] = _evaluate_predictions(
            families,
            oof_fam_preds,
            res_lists,
            oof_res_preds,
            oof_fallbacks,
            fam_probs_list=oof_probs,
            is_multi_flags=is_multi_flags,
            y_fam_multi_true=family_multilabels,
            fam_multi_preds=oof_multi_preds,
            is_ambig_flags=is_ambig_flags,
        )

    final_router = QueryRouter(
        family_threshold=family_threshold,
        multi_family_threshold=multi_family_threshold,
        resource_threshold=resource_threshold,
        feature_mode="hybrid",
    )
    final_router.fit(questions, dev_vectors, family_multilabels, res_lists, groups=template_groups)

    # Probe evaluation
    para_preds = final_router.predict_batch(para_qs, para_vectors)
    paraphrase_eval = _evaluate_predictions(
        [p["query_family"] for p in probes["paraphrases"]],
        [p["query_family"] for p in para_preds],
        [p["target_resource_types"] for p in probes["paraphrases"]],
        [p["predicted_resource_types"] for p in para_preds],
        [p["fallback_to_hybrid"] for p in para_preds],
    )

    multi_preds = final_router.predict_batch(multi_qs, multi_vectors)
    multi_intent_eval = _evaluate_multilabel_families(
        [p["query_families"] for p in probes["multi_intent"]],
        [p["predicted_families"] for p in multi_preds],
    )
    multi_intent_eval["cases"] = [
        {
            "question": probe["question"],
            "expected_families": probe["query_families"],
            "predicted_families": pred["predicted_families"],
            "family_probabilities": pred["family_probabilities"],
            "is_multi_intent": pred["is_multi_intent"],
        }
        for probe, pred in zip(probes["multi_intent"], multi_preds)
    ]

    amb_preds = final_router.predict_batch(amb_qs, amb_vectors)
    ambiguity_eval = {
        "count": len(amb_preds),
        "fallback_count": sum(1 for p in amb_preds if p["fallback_to_hybrid"]),
        "fallback_rate": sum(1 for p in amb_preds if p["fallback_to_hybrid"]) / len(amb_preds),
        "mean_family_confidence": float(statistics.mean(p["family_confidence"] for p in amb_preds)),
        "max_family_confidence": float(max(p["family_confidence"] for p in amb_preds)),
        "cases": [
            {
                "question": q,
                "predicted_family": p["query_family"],
                "predicted_families": p["predicted_families"],
                "family_confidence": p["family_confidence"],
                "fallback_to_hybrid": p["fallback_to_hybrid"],
                "fallback_reason": p["fallback_reason"],
            }
            for q, p in zip(amb_qs, amb_preds)
        ],
    }

    # Latency benchmark (500 single-query calls on cached embeddings)
    # Warm up 10 calls first
    for i in range(10):
        final_router.predict(questions[i % len(questions)], dev_vectors[i % len(questions)])
    latencies = []
    for i in range(500):
        idx = i % len(questions)
        pred = final_router.predict(questions[idx], dev_vectors[idx])
        latencies.append(pred["inference_ms"])
    latencies_sorted = sorted(latencies)
    latency_summary = {
        "runs": len(latencies),
        "mean_ms": float(statistics.mean(latencies)),
        "median_ms": float(statistics.median(latencies)),
        "p95_ms": float(latencies_sorted[int(0.95 * len(latencies_sorted)) - 1]),
        "max_ms": float(latencies_sorted[-1]),
    }

    dataset_summary = {
        "total_examples": len(examples),
        "single_intent_examples": sum(1 for f, a in zip(is_multi_flags, is_ambig_flags) if not f and not a),
        "multi_intent_examples": sum(1 for f in is_multi_flags if f),
        "ambiguous_negative_examples": sum(1 for a in is_ambig_flags if a),
        "unique_dev_patients": len(set(patient_ids)),
        "sources": {
            src: sum(1 for ex in examples if ex["source"] == src)
            for src in sorted({ex["source"] for ex in examples})
        },
        "family_counts": {f: sum(1 for fams in family_multilabels if f in fams) for f in QUERY_FAMILIES},
        "resource_positive_counts": {
            rt: sum(1 for ex in examples if rt in ex["target_resource_types"]) for rt in RESOURCE_TYPES
        },
    }

    receipt = final_router.save(
        ARTIFACT_PATH,
        metadata={
            "dataset_summary": dataset_summary,
            "cv_hybrid_family_macro_f1": ablations["hybrid"]["family_macro_f1"],
            "cv_hybrid_resource_micro_f1": ablations["hybrid"]["resource_micro_f1"],
            "cv_hybrid_multi_intent_micro_f1": (ablations["hybrid"].get("multi_intent") or {}).get("micro_f1"),
        },
    )

    report = {
        "schema": "system1-router-cv-v2",
        "split_scope": "80 development patients only; 32 evaluation patients untouched",
        "embedding_model": spec["repo_id"],
        "embedding_revision": spec["revision"],
        "embedding_receipts": {
            "dev_queries": {"inputs": dev_embed_meta["inputs"], "cache_hit": dev_embed_meta["cache_hit"], "encoding_seconds": dev_embed_meta["encoding_seconds"]},
            "paraphrases": {"inputs": para_embed_meta["inputs"], "cache_hit": para_embed_meta["cache_hit"]},
            "multi_intent": {"inputs": multi_embed_meta["inputs"], "cache_hit": multi_embed_meta["cache_hit"]},
            "ambiguity": {"inputs": amb_embed_meta["inputs"], "cache_hit": amb_embed_meta["cache_hit"]},
        },
        "dataset": dataset_summary,
        "cv_folds": fold_stats,
        "ablations": ablations,
        "out_of_template_paraphrases": paraphrase_eval,
        "multi_intent_probes": multi_intent_eval,
        "ambiguity_probes": ambiguity_eval,
        "latency_ms": latency_summary,
        "artifact": receipt,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report


def main():
    report = run_cv_and_train()
    hyb = report["ablations"]["hybrid"]
    print(f"Dataset: {report['dataset']['total_examples']} examples across {report['dataset']['unique_dev_patients']} dev patients")
    for mode in ("tfidf_only", "qwen_only", "hybrid"):
        ab = report["ablations"][mode]
        mi = ab.get("multi_intent") or {}
        print(
            f"5-fold CV [{mode}]: fam_macro_f1={ab['family_macro_f1']:.4f}, "
            f"fam_acc={ab['family_accuracy']:.4f}, res_micro_f1={ab['resource_micro_f1']:.4f}, "
            f"res_macro_f1={ab['resource_macro_f1']:.4f}, multi_micro_f1={mi.get('micro_f1', 0.0):.4f}, fallback={ab['fallback_rate']:.4f}"
        )
    print("Confusion matrix (rows=true, cols=pred):", hyb["confusion_matrix_labels"])
    for label, row in zip(hyb["confusion_matrix_labels"], hyb["confusion_matrix"]):
        print(f"  {label}: {row}")
    para = report["out_of_template_paraphrases"]
    mi_p = report["multi_intent_probes"]
    amb = report["ambiguity_probes"]
    lat = report["latency_ms"]
    print(f"Unseen paraphrases (n={para['total_count']}): fam_macro_f1={para['family_macro_f1']:.4f}, res_micro_f1={para['resource_micro_f1']:.4f}, fallback={para['fallback_rate']:.4f}")
    print(f"Multi-intent probes (n={mi_p['count']}): micro_f1={mi_p['micro_f1']:.4f}, exact={mi_p['exact_subset_accuracy']:.4f}")
    print(f"Ambiguity probes (n={amb['count']}): fallback_rate={amb['fallback_rate']:.4f}, mean_conf={amb['mean_family_confidence']:.4f}")
    print(f"Inference latency (n={lat['runs']}): median={lat['median_ms']:.4f} ms, p95={lat['p95_ms']:.4f} ms, max={lat['max_ms']:.4f} ms")


if __name__ == "__main__":
    main()
