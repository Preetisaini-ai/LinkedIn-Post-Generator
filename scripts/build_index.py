"""Build all offline artefacts: clean corpus, topics, style space, embeddings, evaluators.

    python scripts/build_index.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stylerag.config import get_logger, load_config, set_seed  # noqa: E402
from stylerag.data import add_style_features, fit_topics, load_and_clean  # noqa: E402
from stylerag.embeddings import Embedder  # noqa: E402
from stylerag.evaluator import AttributionModel, EngagementModel  # noqa: E402
from stylerag.stylometry import FEATURE_NAMES, StyleSpace  # noqa: E402

log = get_logger("build_index")


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    out = Path(cfg["paths"]["processed_dir"])
    t0 = time.time()

    log.info("1/5 Cleaning corpus")
    df = load_and_clean(cfg)

    log.info("2/5 Topic modelling (NMF)")
    df, topic_vec, topic_nmf, labels = fit_topics(df, cfg)
    topic_dist = topic_nmf.transform(topic_vec.transform(df["text"]))
    topic_dist = topic_dist / (topic_dist.sum(1, keepdims=True) + 1e-9)

    log.info("3/5 Stylometric features + style space")
    df = add_style_features(df)
    style_feats = df[[f"f_{c}" for c in FEATURE_NAMES]].set_axis(FEATURE_NAMES, axis=1)
    style_space = StyleSpace(style_feats, df["creator"])

    log.info("4/5 Embeddings")
    embedder = Embedder(cfg["embeddings"]["backend"], cfg["embeddings"]["sbert_model"], cfg["seed"]).fit(df["text"])
    emb = embedder.encode(df["text"])
    log.info("   backend=%s dim=%d", embedder.backend, emb.shape[1])

    log.info("5/5 Training evaluators")
    ev = cfg["evaluation"]
    attribution = AttributionModel(cfg["seed"])
    attr_report = attribution.fit_eval(df["text"], df["creator"], ev["test_size"], cfg["seed"])
    engagement = EngagementModel(cfg["seed"])
    eng_report = engagement.fit_eval(style_feats, topic_dist, df["engagement_z"], ev["test_size"], cfg["seed"])

    reports = {
        "corpus": {"posts": int(len(df)), "creators": int(df["creator"].nunique()),
                   "topics": labels, "embedding_backend": embedder.backend},
        "attribution": attr_report,
        "engagement": eng_report,
    }
    joblib.dump({
        "df": df, "embeddings": emb, "embedder": embedder, "topic_labels": labels,
        "topic_vectorizer": topic_vec, "topic_nmf": topic_nmf, "style_space": style_space,
        "attribution": attribution, "engagement": engagement, "reports": reports,
    }, out / "artifacts.joblib", compress=3)
    with open(Path(cfg["paths"]["results_dir"]) / "evaluator_report.json", "w", encoding="utf-8") as f:
        json.dump(reports, f, indent=2)
    log.info("Done in %.1fs -> %s", time.time() - t0, out / "artifacts.joblib")


if __name__ == "__main__":
    main()
