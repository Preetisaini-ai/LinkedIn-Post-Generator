"""Automatic evaluation of generated posts.

Metrics
* **Style similarity**      — distance to the creator's stylometric profile (see stylometry.StyleSpace).
* **Authorship attribution** — a classifier trained on real posts predicts who wrote the
  generated text. P(target creator) and top-1 accuracy are standard style-transfer metrics.
* **Predicted engagement**  — a regressor of creator-normalised engagement from style + topic
  features; reported as a percentile. A *proxy*, not ground truth.
* **Topic relevance**       — cosine(embedding(post), embedding(topic query)).
* **Originality**           — 1 - max 5-gram containment vs the exemplars (guards against copying).
* **Length compliance**     — word count within the requested range.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, make_pipeline

from .config import get_logger
from .prompts import LENGTH_SPEC
from .stylometry import FEATURE_NAMES, extract_features

log = get_logger(__name__)


def _strip(t: str) -> str:
    return re.sub(r"https?://\S+|lnkd\.in/\S+", " ", t)


class AttributionModel:
    """Char + word n-gram authorship classifier."""

    def __init__(self, seed: int = 42):
        self.pipe = make_pipeline(
            FeatureUnion([
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3,
                                         max_features=150000, sublinear_tf=True)),
                ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000,
                                         sublinear_tf=True)),
            ]),
            SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=30, tol=None, random_state=seed),
        )

    def fit_eval(self, texts: pd.Series, labels: pd.Series, test_size: float, seed: int) -> dict:
        Xtr, Xte, ytr, yte = train_test_split(_strip_series(texts), labels, test_size=test_size,
                                              stratify=labels, random_state=seed)
        self.pipe.fit(Xtr, ytr)
        proba = self.pipe.predict_proba(Xte)
        pred = self.pipe.classes_[proba.argmax(1)]
        report = {
            "n_classes": int(len(self.pipe.classes_)),
            "accuracy": float(accuracy_score(yte, pred)),
            "macro_f1": float(f1_score(yte, pred, average="macro")),
            "top3_accuracy": float(top_k_accuracy_score(yte, proba, k=3, labels=self.pipe.classes_)),
            "chance_accuracy": float(1 / len(self.pipe.classes_)),
        }
        log.info("Attribution model: %s", report)
        return report

    def proba_for(self, text: str, creator: str) -> tuple[float, str]:
        p = self.pipe.predict_proba([_strip(text)])[0]
        classes = list(self.pipe.classes_)
        return float(p[classes.index(creator)]), str(classes[int(p.argmax())])


def _strip_series(s: pd.Series) -> pd.Series:
    return s.map(_strip)


class EngagementModel:
    """Predicts creator-normalised engagement (z-score) from style + topic features."""

    def __init__(self, seed: int = 42):
        self.model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                   max_leaf_nodes=31, random_state=seed)
        self.columns: list[str] = []
        self.ref_preds: np.ndarray | None = None

    def _X(self, style: pd.DataFrame, topic_dist: np.ndarray) -> pd.DataFrame:
        X = style.reset_index(drop=True).copy()
        for i in range(topic_dist.shape[1]):
            X[f"topic_{i}"] = topic_dist[:, i]
        return X

    def fit_eval(self, style: pd.DataFrame, topic_dist: np.ndarray, y: pd.Series,
                 test_size: float, seed: int) -> dict:
        X = self._X(style, topic_dist)
        self.columns = list(X.columns)
        Xtr, Xte, ytr, yte = train_test_split(X, y.values, test_size=test_size, random_state=seed)
        self.model.fit(Xtr, ytr)
        pred = self.model.predict(Xte)
        self.ref_preds = np.sort(self.model.predict(X))
        rho = spearmanr(pred, yte).statistic
        report = {"spearman_rho": float(rho), "r2": float(self.model.score(Xte, yte))}
        log.info("Engagement model: %s", report)
        return report

    def percentile(self, feats: dict, topic_vec: np.ndarray) -> float:
        X = self._X(pd.DataFrame([feats])[FEATURE_NAMES], topic_vec[None, :])[self.columns]
        p = self.model.predict(X)[0]
        return float(np.searchsorted(self.ref_preds, p) / len(self.ref_preds))


def ngram_containment(text: str, refs: list[str], n: int = 5) -> float:
    """Max fraction of the text's word n-grams that appear in any single reference."""
    def grams(t):
        w = re.findall(r"\w+", t.lower())
        return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
    g = grams(text)
    if not g or not refs:
        return 0.0
    return max(len(g & grams(r)) / len(g) for r in refs)


def distinct_n(texts: list[str], n: int = 2) -> float:
    grams, total = set(), 0
    for t in texts:
        w = re.findall(r"\w+", t.lower())
        g = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
        grams.update(g)
        total += len(g)
    return len(grams) / max(total, 1)


class Evaluator:
    def __init__(self, style_space, attribution: AttributionModel, engagement: EngagementModel,
                 embedder, topic_vec, topic_nmf):
        self.style = style_space
        self.attr = attribution
        self.eng = engagement
        self.embedder = embedder
        self.topic_vec = topic_vec
        self.topic_nmf = topic_nmf

    def _topic_dist(self, text: str) -> np.ndarray:
        w = self.topic_nmf.transform(self.topic_vec.transform([_strip(text)]))[0]
        return w / (w.sum() + 1e-9)

    def evaluate(self, text: str, creator: str, topic_query: str, length: str,
                 exemplar_texts: list[str]) -> dict:
        feats = extract_features(text)
        p_target, predicted = self.attr.proba_for(text, creator)
        e = self.embedder.encode([text, topic_query])
        lo, hi = LENGTH_SPEC[length]
        n_words = len(text.split())
        return {
            "style_similarity": self.style.similarity(feats, creator),
            "attribution_prob": p_target,
            "attributed_to": predicted,
            "attribution_correct": float(predicted == creator),
            "engagement_percentile": self.eng.percentile(feats, self._topic_dist(text)),
            "topic_relevance": float(e[0] @ e[1]),
            "copy_overlap": ngram_containment(text, exemplar_texts),
            "n_words": n_words,
            "length_ok": float(lo * 0.8 <= n_words <= hi * 1.2),
            "_features": feats,
        }

    @staticmethod
    def objective(m: dict, max_overlap: float) -> float:
        """Single score used to pick the best draft during refinement."""
        penalty = max(0.0, m["copy_overlap"] - max_overlap) * 2 + (1 - m["length_ok"]) * 0.2
        return m["style_similarity"] + 0.5 * m["attribution_prob"] + 0.2 * m["topic_relevance"] - penalty
