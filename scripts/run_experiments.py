"""Ablation study: compare generation strategies on in-domain and cross-topic requests.

Design
* Sample N creators. For each creator, create two requests:
    - in-domain   : the topic the creator writes about most
    - cross-topic : a topic the creator almost never writes about
  Cross-topic requests are where exact-match few-shot prompting fails and where
  decoupled style/content retrieval should help.
* Every request is generated with every strategy in pipeline.STRATEGIES.
* Results are appended to a JSONL file, so an interrupted run (API rate limits)
  resumes where it stopped.

    python scripts/run_experiments.py --n-creators 6                 # real LLM (Groq)
    python scripts/run_experiments.py --n-creators 6 --model openai/gpt-oss-20b
    python scripts/run_experiments.py --mock                         # offline smoke test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stylerag.config import get_logger, load_config, set_seed  # noqa: E402
from stylerag.evaluator import distinct_n  # noqa: E402
from stylerag.llm import GroqLLM, MockLLM  # noqa: E402
from stylerag.pipeline import STRATEGIES, StyleRAG  # noqa: E402

log = get_logger("experiments")
METRICS = ["style_similarity", "attribution_correct", "attribution_prob", "engagement_percentile",
           "topic_relevance", "copy_overlap", "length_ok"]


def make_requests(gen: StyleRAG, n_creators: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    creators = rng.choice(gen.creators, size=min(n_creators, len(gen.creators)), replace=False)
    reqs = []
    for c in creators:
        dist = gen.df.loc[gen.df.creator == c, "topic"].value_counts(normalize=True)
        in_topic = dist.index[0]
        rare = [t for t in gen.topics if dist.get(t, 0.0) < 0.02 and t != in_topic]
        out_topic = rng.choice(rare) if rare else dist.index[-1]
        for split, t in (("in_domain", in_topic), ("cross_topic", out_topic)):
            reqs.append({"creator": str(c), "topic": t.replace(" / ", ", "), "split": split,
                         "length": str(rng.choice(["Short", "Medium", "Long"]))})
    return reqs


def summarise(rows: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    agg = rows.groupby("strategy")[METRICS].mean()
    agg["distinct_2"] = rows.groupby("strategy")["post"].apply(lambda s: distinct_n(list(s), 2))
    agg["avg_drafts"] = rows.groupby("strategy")["n_drafts"].mean()
    agg = agg.reindex([s for s in STRATEGIES if s in agg.index])
    by_split = rows.pivot_table(index="strategy", columns="split",
                                values=["style_similarity", "attribution_correct", "topic_relevance"])
    by_split = by_split.reindex(agg.index)

    agg.round(3).to_csv(out_dir / "ablation_summary.csv")
    by_split.round(3).to_csv(out_dir / "ablation_by_split.csv")
    with open(out_dir / "ablation_summary.md", "w", encoding="utf-8") as f:
        f.write(f"# Ablation results (n = {rows.groupby('strategy').size().iloc[0]} requests per strategy)\n\n")
        f.write(agg.round(3).to_markdown() + "\n\n## In-domain vs cross-topic\n\n")
        f.write(by_split.round(3).to_markdown() + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cols = ["style_similarity", "attribution_correct", "topic_relevance", "engagement_percentile"]
        ax = agg[cols].plot.bar(figsize=(10, 4.5), width=0.8, colormap="viridis")
        ax.set_ylabel("score (higher is better)")
        ax.set_title("StyleRAG ablation")
        ax.set_ylim(0, 1)
        plt.xticks(rotation=15)
        plt.tight_layout()
        plt.savefig(out_dir / "ablation.png", dpi=150)
    except Exception as e:  # plotting is optional
        log.warning("plot skipped: %s", e)
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-creators", type=int, default=6)
    ap.add_argument("--strategies", nargs="+", default=list(STRATEGIES))
    ap.add_argument("--model", default=None, help="override config generation.model")
    ap.add_argument("--mock", action="store_true", help="offline MockLLM (pipeline smoke test)")
    ap.add_argument("--sleep", type=float, default=2.0, help="seconds between requests (rate limits)")
    ap.add_argument("--tag", default=None, help="name of this run (default: model name)")
    args = ap.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    model = args.model or cfg["generation"]["model"]
    llm = MockLLM(cfg["seed"]) if args.mock else GroqLLM(model, cfg["generation"]["temperature"])
    gen = StyleRAG(llm, cfg)

    out_dir = Path(cfg["paths"]["results_dir"]) / (args.tag or ("mock" if args.mock else model))
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "generations.jsonl"
    done = set()
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["creator"], r["topic"], r["strategy"]))

    reqs = make_requests(gen, args.n_creators, cfg["seed"])
    total = len(reqs) * len(args.strategies)
    log.info("%d requests x %d strategies = %d generations (%d already done)",
             len(reqs), len(args.strategies), total, len(done))

    with open(raw_path, "a", encoding="utf-8") as f:
        for req in reqs:
            for strat in args.strategies:
                if (req["creator"], req["topic"], strat) in done:
                    continue
                res = gen.generate(req["creator"], req["topic"], req["length"], "English", strat)
                m = {k: v for k, v in res.metrics.items() if not k.startswith("_")}
                row = {**req, "strategy": strat, "post": res.post, "n_drafts": len(res.trace), **m}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                log.info("%-16s | %-22s | %-11s | style=%.2f attr=%s", strat, req["creator"][:22],
                         req["split"], m["style_similarity"], m["attributed_to"] == req["creator"])
                if not args.mock:
                    time.sleep(args.sleep)

    rows = pd.read_json(raw_path, lines=True)
    agg = summarise(rows, out_dir)
    print("\n" + agg.round(3).to_string())
    log.info("Saved results to %s", out_dir)


if __name__ == "__main__":
    main()
