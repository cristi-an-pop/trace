import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import LabelBinarizer, MultiLabelBinarizer

from .dev_query_dataset import QUERY_FAMILIES, RESOURCE_TYPES


def _expit(logits):
    clipped = np.clip(logits, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _l2_normalize(vectors):
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return arr / norms


def _coerce_family_multilabels(families):
    out = []
    for item in families:
        if isinstance(item, str):
            out.append([item])
        else:
            out.append([str(x) for x in item])
    return out


def _effective_calibration_cv(Y, requested_cv):
    cv = max(int(requested_cv), 2)
    min_count = cv
    n_samples = Y.shape[0]
    for j in range(Y.shape[1]):
        pos = int(np.sum(Y[:, j] == 1))
        neg = n_samples - pos
        if 0 < pos < n_samples:
            min_count = min(min_count, pos, neg)
    return min_count


class QueryRouter:
    """Fast calibrated System One multi-label router predicting query intents and FHIR resource mask."""

    def __init__(
        self,
        family_threshold=0.55,
        multi_family_threshold=0.35,
        resource_threshold=0.40,
        dense_weight=1.2,
        tfidf_weight=0.75,
        C=2.0,
        min_df=None,
        calibration_cv=3,
        feature_mode="hybrid",
        random_state=42,
    ):
        if feature_mode not in {"hybrid", "qwen_only", "tfidf_only"}:
            raise ValueError(f"Unsupported feature_mode: {feature_mode}")
        self.query_families = tuple(QUERY_FAMILIES)
        self.resource_types = tuple(RESOURCE_TYPES)
        self.family_threshold = float(family_threshold)
        self.multi_family_threshold = float(multi_family_threshold)
        self.resource_threshold = float(resource_threshold)
        self.dense_weight = float(dense_weight)
        self.tfidf_weight = float(tfidf_weight)
        self.C = float(C)
        self.min_df = min_df
        self.calibration_cv = int(calibration_cv)
        self.feature_mode = feature_mode
        self.random_state = int(random_state)

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2 if min_df is None else int(min_df),
            max_features=4000,
            strip_accents="unicode",
        )
        self.family_mlb = MultiLabelBinarizer(classes=list(self.query_families))
        self.family_clf = self._make_ovr_classifier(self.calibration_cv)
        self.resource_mlb = MultiLabelBinarizer(classes=list(self.resource_types))
        self.resource_clf = self._make_ovr_classifier(self.calibration_cv)
        self.embedding_dim_ = None
        self._weights_ready = False

    def _make_base_lr(self):
        return LogisticRegression(
            C=self.C,
            max_iter=1000,
            class_weight="balanced",
            random_state=self.random_state,
        )

    def _make_ovr_classifier(self, cv):
        if cv >= 2:
            base = CalibratedClassifierCV(
                estimator=self._make_base_lr(),
                method="sigmoid",
                cv=cv,
            )
        else:
            base = self._make_base_lr()
        return OneVsRestClassifier(base)

    def _extract_ovr_weights(self, ovr, total_dim, d_emb):
        coefs = []
        intercepts = []
        cal_a = []
        cal_b = []
        fold_starts = []
        fold_counts = []

        for est in ovr.estimators_:
            start_idx = len(coefs)
            if hasattr(est, "calibrated_classifiers_") and est.calibrated_classifiers_:
                for cc in est.calibrated_classifiers_:
                    lr = cc.estimator
                    sign = 1.0 if lr.classes_[1] == 1 else -1.0
                    coefs.append(np.asarray(lr.coef_, dtype=np.float64).ravel() * sign)
                    intercepts.append(float(lr.intercept_[0]) * sign)
                    cal = cc.calibrators[0]
                    cal_a.append(float(cal.a_))
                    cal_b.append(float(cal.b_))
            elif hasattr(est, "coef_"):
                sign = 1.0 if est.classes_[1] == 1 else -1.0
                coefs.append(np.asarray(est.coef_, dtype=np.float64).ravel() * sign)
                intercepts.append(float(est.intercept_[0]) * sign)
                cal_a.append(-1.0)
                cal_b.append(0.0)
            else:
                coefs.append(np.zeros(total_dim, dtype=np.float64))
                pos = float(getattr(est, "y_", [0])[0]) == 1.0
                intercepts.append(40.0 if pos else -40.0)
                cal_a.append(-1.0)
                cal_b.append(0.0)
            fold_starts.append(start_idx)
            fold_counts.append(len(coefs) - start_idx)

        coef_mat = np.vstack(coefs)
        return {
            "coef_dense": np.ascontiguousarray(coef_mat[:, :d_emb]) if d_emb else None,
            "coef_sparse": np.ascontiguousarray(coef_mat[:, d_emb:].T),
            "intercept": np.ascontiguousarray(np.asarray(intercepts, dtype=np.float64)),
            "cal_a": np.ascontiguousarray(np.asarray(cal_a, dtype=np.float64)),
            "cal_b": np.ascontiguousarray(np.asarray(cal_b, dtype=np.float64)),
            "fold_starts": np.asarray(fold_starts, dtype=np.int64),
            "fold_counts": np.asarray(fold_counts, dtype=np.float64),
        }

    def _cache_fast_weights(self, total_dim=None):
        d_emb = self.embedding_dim_ or 0
        if total_dim is None:
            vocab_dim = len(getattr(self.vectorizer, "vocabulary_", {}) or {})
            total_dim = d_emb + (vocab_dim if self.feature_mode in {"hybrid", "tfidf_only"} else 0)
        self._fam_cache = self._extract_ovr_weights(self.family_clf, total_dim, d_emb)
        self._res_cache = self._extract_ovr_weights(self.resource_clf, total_dim, d_emb)
        self._weights_ready = True

    def _build_features(self, queries, query_embeddings=None, fit=False):
        tfidf_weight = float(getattr(self, "tfidf_weight", 1.0))
        if self.feature_mode in {"hybrid", "tfidf_only"}:
            if fit and getattr(self, "min_df", None) is None:
                eff_min_df = 5 if len(queries) >= 200 else 2
                self.vectorizer.set_params(min_df=eff_min_df)
            tfidf = self.vectorizer.fit_transform(queries) if fit else self.vectorizer.transform(queries)
            if tfidf_weight != 1.0:
                tfidf = tfidf * tfidf_weight
        else:
            tfidf = None
        if self.feature_mode in {"hybrid", "qwen_only"}:
            if query_embeddings is None:
                raise ValueError("query_embeddings required for dense/hybrid router mode")
            dense = _l2_normalize(query_embeddings) * self.dense_weight
            if dense.shape[0] != len(queries):
                raise ValueError("Mismatch between queries and query_embeddings count")
            if self.embedding_dim_ is None:
                self.embedding_dim_ = dense.shape[1]
            elif dense.shape[1] != self.embedding_dim_:
                raise ValueError(f"Expected {self.embedding_dim_}-dim embeddings, got {dense.shape[1]}")
        else:
            dense = None

        if self.feature_mode == "hybrid":
            return hstack([csr_matrix(dense), tfidf], format="csr")
        if self.feature_mode == "qwen_only":
            return dense
        return tfidf

    def _fit_ovr_with_groups(self, X, Y, groups=None):
        n_samples, n_classes = Y.shape
        eff_cv = _effective_calibration_cv(Y, self.calibration_cv)
        estimators = []
        unique_groups = len(set(groups)) if groups is not None else 0

        for j in range(n_classes):
            y_col = Y[:, j]
            pos = int(np.sum(y_col == 1))
            if pos == 0 or pos == n_samples:
                dummy = DummyClassifier(strategy="constant", constant=1 if pos == n_samples else 0)
                dummy.fit(X, y_col)
                dummy.y_ = np.array([1 if pos == n_samples else 0])
                estimators.append(dummy)
                continue

            col_cv = eff_cv
            if groups is not None and eff_cv >= 2 and unique_groups >= 2:
                n_splits = min(eff_cv, unique_groups)
                if n_splits >= 2:
                    sgkf = StratifiedGroupKFold(n_splits=n_splits)
                    cand_splits = [
                        (tr, va)
                        for tr, va in sgkf.split(X, y_col, groups=groups)
                        if len(np.unique(y_col[tr])) == 2 and len(np.unique(y_col[va])) == 2
                    ]
                    if len(cand_splits) >= 2:
                        col_cv = cand_splits

            if isinstance(col_cv, list) or col_cv >= 2:
                est = CalibratedClassifierCV(
                    estimator=self._make_base_lr(),
                    method="sigmoid",
                    cv=col_cv,
                )
            else:
                est = self._make_base_lr()
            est.fit(X, y_col)
            estimators.append(est)

        ovr = OneVsRestClassifier(self._make_base_lr())
        ovr.label_binarizer_ = LabelBinarizer(sparse_output=True).fit(Y)
        ovr.classes_ = np.arange(n_classes)
        ovr.estimators_ = estimators
        return ovr

    def fit(self, queries, query_embeddings, families, resource_type_lists, groups=None):
        if not queries:
            raise ValueError("Cannot fit QueryRouter on empty dataset")
        self.embedding_dim_ = None
        X = self._build_features(queries, query_embeddings, fit=True)
        y_fam = self.family_mlb.fit_transform(_coerce_family_multilabels(families))
        y_res = self.resource_mlb.fit_transform(resource_type_lists)

        self.family_clf = self._fit_ovr_with_groups(X, y_fam, groups=groups)
        self.resource_clf = self._fit_ovr_with_groups(X, y_res, groups=groups)
        self._cache_fast_weights(total_dim=X.shape[1])
        return self

    def _single_ovr_probs(self, cache, emb, tfidf_row):
        logits = cache["intercept"].copy()
        if emb is not None and cache["coef_dense"] is not None:
            logits += cache["coef_dense"] @ emb
        if tfidf_row is not None and tfidf_row.nnz:
            tfidf_weight = float(getattr(self, "tfidf_weight", 1.0))
            data = tfidf_row.data * tfidf_weight if tfidf_weight != 1.0 else tfidf_row.data
            logits += data @ cache["coef_sparse"][tfidf_row.indices]
        fold_probs = _expit(-(cache["cal_a"] * logits + cache["cal_b"]))
        sums = np.add.reduceat(fold_probs, cache["fold_starts"])
        return sums / cache["fold_counts"]

    def _single_probs(self, query, query_embedding):
        if not self._weights_ready or not hasattr(self, "_fam_cache"):
            self._cache_fast_weights()
        emb = None
        if self.feature_mode in {"hybrid", "qwen_only"}:
            if query_embedding is None:
                raise ValueError("query_embedding required for dense/hybrid router mode")
            emb = _l2_normalize(query_embedding)[0] * self.dense_weight
        tfidf_row = self.vectorizer.transform([query]) if self.feature_mode in {"hybrid", "tfidf_only"} else None
        fam_probs = self._single_ovr_probs(self._fam_cache, emb, tfidf_row)
        res_probs = self._single_ovr_probs(self._res_cache, emb, tfidf_row)
        return fam_probs, res_probs

    def predict(self, query, query_embedding=None):
        start = time.perf_counter()
        fam_probs, res_probs = self._single_probs(query, query_embedding)

        best_idx = int(np.argmax(fam_probs))
        best_family = self.query_families[best_idx]
        family_confidence = float(fam_probs[best_idx])

        ranked_fams = sorted(
            zip(self.query_families, fam_probs),
            key=lambda kv: (-float(kv[1]), kv[0]),
        )
        predicted_families = [
            fam for fam, prob in ranked_fams if float(prob) >= self.multi_family_threshold
        ]
        is_multi_intent = len(predicted_families) > 1

        predicted_types = [
            rt for rt, prob in zip(self.resource_types, res_probs) if float(prob) >= self.resource_threshold
        ]
        billing_only_confident = (
            best_family == "unindexed_option_a"
            and family_confidence >= self.family_threshold
            and not is_multi_intent
        )
        fallback_reason = None
        if family_confidence < self.family_threshold:
            fallback_reason = "low_family_confidence"
        elif not predicted_types and not billing_only_confident:
            fallback_reason = "empty_resource_mask"
        fallback_to_hybrid = fallback_reason is not None
        effective_types = list(self.resource_types) if fallback_to_hybrid else predicted_types
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return {
            "query_family": best_family,
            "predicted_families": predicted_families,
            "is_multi_intent": is_multi_intent,
            "family_confidence": family_confidence,
            "family_probabilities": {f: float(p) for f, p in zip(self.query_families, fam_probs)},
            "predicted_resource_types": predicted_types,
            "resource_probabilities": {rt: float(p) for rt, p in zip(self.resource_types, res_probs)},
            "effective_resource_types": effective_types,
            "fallback_to_hybrid": fallback_to_hybrid,
            "fallback_reason": fallback_reason,
            "inference_ms": elapsed_ms,
        }

    def predict_batch(self, queries, query_embeddings=None):
        if query_embeddings is None:
            return [self.predict(q, None) for q in queries]
        return [self.predict(q, emb) for q, emb in zip(queries, query_embeddings)]

    def save(self, path, metadata=None):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        receipt = {
            "schema": "system1-router-v2",
            "artifact_path": str(target),
            "artifact_sha256": digest,
            "feature_mode": self.feature_mode,
            "query_families": list(self.query_families),
            "resource_types": list(self.resource_types),
            "family_threshold": self.family_threshold,
            "multi_family_threshold": self.multi_family_threshold,
            "resource_threshold": self.resource_threshold,
            "calibration_cv": self.calibration_cv,
            "dense_weight": self.dense_weight,
            "tfidf_weight": getattr(self, "tfidf_weight", 1.0),
            "C": self.C,
            "versions": {
                p: importlib.metadata.version(p)
                for p in ("scikit-learn", "numpy", "joblib")
            },
            "metadata": metadata or {},
        }
        receipt_path = target.with_suffix(".json")
        receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
        return receipt

    @classmethod
    def load(cls, path):
        target = Path(path)
        receipt_path = target.with_suffix(".json")
        if not receipt_path.exists():
            raise ValueError(f"Missing router integrity receipt: {receipt_path}")
        receipt = json.loads(receipt_path.read_text())
        actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual_sha != receipt.get("artifact_sha256"):
            raise ValueError("Router artifact SHA-256 mismatch")
        router = joblib.load(target)
        if not isinstance(router, cls):
            raise ValueError("Loaded object is not a QueryRouter")
        return router
