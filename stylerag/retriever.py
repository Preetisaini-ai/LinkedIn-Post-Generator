"""Engagement-aware, diversity-controlled dual-exemplar retrieval.

Classic few-shot prompting filters posts by exact metadata (creator == X and
tag == Y). With real data this almost always returns nothing, because a given
creator rarely wrote about the requested topic. We instead *decouple* the two
things an exemplar can provide:

* **Style exemplars**  — posts by the target creator, ranked by topic similarity,
  creator-normalised engagement and completeness.
* **Content exemplars** — posts by *other* creators that are most relevant to the topic.

Both lists are re-ranked with Maximal Marginal Relevance (MMR) so the prompt
does not contain near-duplicate examples.

    Stage 1: top-N candidates by cos(q, e_p)
    Stage 2: score(p) = w_topic * minmax(cos) + w_eng * engagement_pct(p) + w_complete * [p not truncated]
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Exemplar:
    text: str
    creator: str
    topic: str
    topic_sim: float
    engagement_pct: float
    score: float
    role: str  # "style" | "content" | "random"


def mmr(query_sims: np.ndarray, cand_emb: np.ndarray, rel: np.ndarray, k: int, lam: float) -> list[int]:
    """Greedy Maximal Marginal Relevance over candidate indices."""
    selected: list[int] = []
    remaining = list(range(len(rel)))
    while remaining and len(selected) < k:
        if not selected:
            best = max(remaining, key=lambda i: rel[i])
        else:
            sim_to_sel = cand_emb[remaining] @ cand_emb[selected].T
            mmr_scores = lam * rel[remaining] - (1 - lam) * sim_to_sel.max(1)
            best = remaining[int(np.argmax(mmr_scores))]
        selected.append(best)
        remaining.remove(best)
    return selected


class DualRetriever:
    def __init__(self, df: pd.DataFrame, emb: np.ndarray, embedder, cfg: dict):
        self.df = df.reset_index(drop=True)
        self.emb = emb
        self.embedder = embedder
        self.r = cfg["retrieval"]
        self.rng = np.random.default_rng(cfg["seed"])

    def _rank(self, mask: np.ndarray, q: np.ndarray, k: int, role: str,
              use_engagement: bool = True, use_mmr: bool = True) -> list[Exemplar]:
        idx = np.where(mask)[0]
        if len(idx) == 0 or k == 0:
            return []
        sims = self.emb[idx] @ q
        sub = self.df.iloc[idx]
        # Stage 1: candidate pool by semantic relevance only
        pool = np.argsort(-sims)[: self.r["candidate_pool"]]
        # Stage 2: hybrid re-ranking inside the pool (sim min-max scaled so weights are comparable)
        ps = sims[pool]
        sim_scaled = (ps - ps.min()) / (ps.max() - ps.min() + 1e-9)
        rel_pool = self.r["w_topic"] * sim_scaled
        if use_engagement:
            rel_pool = rel_pool + self.r["w_engagement"] * sub["engagement_pct"].values[pool] \
                + self.r["w_complete"] * (~sub["is_truncated"].values[pool]).astype(float)
        rel = np.zeros(len(idx))
        rel[pool] = rel_pool
        pool = pool[np.argsort(-rel_pool)]
        if use_mmr:
            chosen = mmr(sims[pool], self.emb[idx[pool]], rel[pool], k, self.r["mmr_lambda"])
            order = pool[chosen]
        else:
            order = pool[:k]
        return [Exemplar(text=self.df.at[idx[j], "text"], creator=self.df.at[idx[j], "creator"],
                         topic=self.df.at[idx[j], "topic"], topic_sim=float(sims[j]),
                         engagement_pct=float(self.df.at[idx[j], "engagement_pct"]),
                         score=float(rel[j]), role=role) for j in order]

    def query_vector(self, topic_query: str) -> np.ndarray:
        return self.embedder.encode([topic_query])[0]

    def retrieve(self, creator: str, topic_query: str, strategy: str = "stylerag") -> list[Exemplar]:
        """strategy: zero_shot | random | topic_only | stylerag"""
        if strategy == "zero_shot":
            return []
        is_creator = (self.df["creator"] == creator).values
        if strategy == "random":
            idx = self.rng.choice(np.where(is_creator)[0], size=self.r["k_style"], replace=False)
            return [Exemplar(self.df.at[i, "text"], creator, self.df.at[i, "topic"], 0.0,
                             float(self.df.at[i, "engagement_pct"]), 0.0, "random") for i in idx]
        q = self.query_vector(topic_query)
        if strategy == "topic_only":  # vanilla RAG baseline: nearest creator posts, nothing else
            return self._rank(is_creator, q, self.r["k_style"], "style", use_engagement=False, use_mmr=False)
        style = self._rank(is_creator, q, self.r["k_style"], "style")
        content = self._rank(~is_creator, q, self.r["k_content"], "content")
        return style + content
