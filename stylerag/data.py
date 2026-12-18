"""Data pipeline: raw Kaggle CSV -> clean, enriched post corpus.

Steps
1. Text cleaning (scraping artefacts like '…see more', spacing used as line breaks).
2. Filtering (length, language, creators with enough posts for a stable style profile).
3. Creator-normalised engagement: raw reactions are dominated by follower count,
   so we z-score log-engagement *within each creator*. A post with z=+1 did well
   *for that creator*, which is the signal we want when picking exemplars.
4. Unsupervised topic discovery with NMF over TF-IDF (no per-post LLM calls,
   so the whole 30k-post corpus is processed in seconds and reproducibly).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import get_logger
from .stylometry import feature_matrix

log = get_logger(__name__)

SEE_MORE_RE = re.compile(r"\s*…?\s*see more\s*$", re.I)
EXTRA_STOP = {
    "https", "http", "lnkd", "com", "www", "amp", "new", "like", "just", "today", "great",
    "time", "year", "years", "day", "week", "read", "post", "article", "thanks", "thank", "join",
    "live", "linkedin", "check", "via", "make", "people", "need", "know", "think", "good", "best",
    "don", "want", "doesn", "isn", "didn", "ve", "ll", "forbes", "episode", "podcast", "roundtable",
    "gzero", "radicalcpa", "inc", "cnbc", "watch", "video", "listen", "latest", "story", "share",
}


def clean_text(t: str) -> str:
    t = str(t).replace("\r", "")
    t = SEE_MORE_RE.sub("", t)
    t = re.sub(r"[ \t]*\n[ \t\n]*", "\n", t)   # collapse blank-line runs
    t = re.sub(r" {3,}", "\n", t)              # scraper turned paragraph breaks into 3+ spaces
    t = re.sub(r" {2}", " ", t)                # double spaces around @mentions
    return t.strip()


def looks_truncated(t: str) -> bool:
    """The scraper cut long posts; truncated posts make worse exemplars."""
    last = t.rstrip()[-1:] if t.strip() else ""
    return last.isalnum() and not t.rstrip().split()[-1].startswith("#")


def load_and_clean(cfg: dict) -> pd.DataFrame:
    d = cfg["data"]
    df = pd.read_csv(cfg["paths"]["raw_csv"], low_memory=False)
    n0 = len(df)
    df = df.dropna(subset=["name", "content"]).copy()
    df["name"] = df["name"].str.replace(r"^[^\w]+", "", regex=True).str.strip()
    df["text"] = df["content"].map(clean_text)
    df = df.drop_duplicates(subset=["text"])

    df["n_words_raw"] = df["text"].str.split().str.len()
    ascii_ratio = df["text"].map(lambda s: sum(c.isascii() for c in s) / max(len(s), 1))
    df = df[(df.n_words_raw >= d["min_words"]) & (df.n_words_raw <= d["max_words"])]
    df = df[ascii_ratio.loc[df.index] >= d["english_ascii_ratio"]]

    counts = df["name"].value_counts()
    keep = counts[counts >= d["min_posts_per_creator"]].index
    df = df[df["name"].isin(keep)].copy()
    log.info("Posts: %d raw -> %d clean | creators kept: %d", n0, len(df), len(keep))

    # creator-normalised engagement
    raw_eng = np.log1p(df["reactions"].fillna(0) + 2 * df["comments"].fillna(0))
    g = raw_eng.groupby(df["name"])
    df["engagement_z"] = (raw_eng - g.transform("mean")) / g.transform("std").replace(0, 1)
    df["engagement_pct"] = raw_eng.groupby(df["name"]).rank(pct=True)
    df["is_truncated"] = df["text"].map(looks_truncated)

    df = df.rename(columns={"name": "creator"})
    cols = ["creator", "headline", "followers", "text", "reactions", "comments",
            "media_type", "engagement_z", "engagement_pct", "is_truncated"]
    return df[cols].reset_index(drop=True)


def fit_topics(df: pd.DataFrame, cfg: dict):
    """NMF topic model. Returns (df with topic columns, vectorizer, nmf, topic_labels)."""
    t = cfg["topics"]
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    # creator names leak into topics (e.g. "Shelly Palmer"), so drop their tokens
    name_tokens = {w.lower() for n in df["creator"].unique() for w in re.findall(r"[A-Za-z]{3,}", n)}
    stop = list(ENGLISH_STOP_WORDS | EXTRA_STOP | name_tokens)
    vec = TfidfVectorizer(max_features=t["max_features"], stop_words=stop, min_df=5, max_df=0.5,
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]{2,}\b")
    X = vec.fit_transform(df["text"].str.replace(r"https?://\S+", " ", regex=True))
    nmf = NMF(n_components=t["n_topics"], random_state=cfg["seed"], init="nndsvda", max_iter=400)
    W = nmf.fit_transform(X)

    vocab = np.array(vec.get_feature_names_out())
    labels = []
    for comp in nmf.components_:
        top = []
        for w in vocab[comp.argsort()[::-1]]:
            if not any(w[:4] == u[:4] for u in top):   # skip near-duplicates (bank/banks/banking)
                top.append(w)
            if len(top) == t["top_words_per_topic"]:
                break
        labels.append(" / ".join(w.capitalize() for w in top))

    df = df.copy()
    df["topic_id"] = W.argmax(1)
    df["topic"] = [labels[i] for i in df["topic_id"]]
    df["topic_strength"] = W.max(1) / (W.sum(1) + 1e-9)
    log.info("Discovered %d topics: %s", len(labels), labels)
    return df, vec, nmf, labels


def add_style_features(df: pd.DataFrame) -> pd.DataFrame:
    feats = feature_matrix(df["text"])
    return pd.concat([df.reset_index(drop=True), feats.add_prefix("f_")], axis=1)
