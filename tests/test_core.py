"""Fast unit tests (no data or API needed):  python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stylerag.data import clean_text, looks_truncated  # noqa: E402
from stylerag.evaluator import distinct_n, ngram_containment  # noqa: E402
from stylerag.retriever import mmr  # noqa: E402
from stylerag.stylometry import FEATURE_NAMES, StyleSpace, extract_features, feature_matrix  # noqa: E402


def test_clean_text_removes_scraper_artifacts():
    raw = "Big news today.   We launched!  Acme  is live. \n \n \n …see more"
    out = clean_text(raw)
    assert "see more" not in out
    assert out.split("\n") == ["Big news today.", "We launched! Acme is live."]


def test_truncation_detector():
    assert looks_truncated("This post was cut in the midd")
    assert not looks_truncated("A complete sentence.")
    assert not looks_truncated("Ends with tags #ai")


def test_features_basic():
    f = extract_features("Do you agree? I think so! 🚀\n#AI #ML")
    assert set(f) == set(FEATURE_NAMES)
    assert f["n_hashtags"] == 2
    assert f["emoji_per_100w"] > 0
    assert 0 < f["question_ratio"] < 1


def test_style_similarity_prefers_own_creator():
    a = ["Short punchy line.\nAnother one!\n#growth #mindset #win"] * 20
    b = ["This is a considerably longer and more discursive sentence without any hashtags or "
         "emojis that continues for quite some time before it finally reaches its end."] * 20
    feats = feature_matrix(a + b)
    space = StyleSpace(feats, pd.Series(["A"] * 20 + ["B"] * 20))
    probe = extract_features("Quick thought.\nShip it!\n#growth #startups #win")
    assert space.similarity(probe, "A") > space.similarity(probe, "B")
    assert space.feedback(probe, "B")  # should produce edit instructions


def test_mmr_promotes_diversity():
    emb = np.array([[1, 0], [0.99, 0.01], [0, 1]], dtype=float)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    rel = np.array([1.0, 0.99, 0.8])
    assert mmr(rel, emb, rel, k=2, lam=0.5) == [0, 2]  # skips the near-duplicate


def test_overlap_and_diversity_metrics():
    ref = "the quick brown fox jumps over the lazy dog"
    assert ngram_containment(ref, [ref]) == 1.0
    assert ngram_containment("completely different words appear in this sentence here", [ref]) == 0.0
    assert distinct_n(["a b c d"], 2) == 1.0
