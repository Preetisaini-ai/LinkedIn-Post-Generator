"""End-to-end generator: retrieve -> prompt -> generate -> evaluate -> refine."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib

from .config import get_logger, load_config
from .evaluator import Evaluator
from .prompts import build_generation_prompt, build_refine_prompt
from .retriever import DualRetriever

log = get_logger(__name__)

# Ablation ladder used in experiments and selectable in the app
STRATEGIES = {
    "zero_shot":       dict(retrieval="zero_shot",  style_card=False, refine=False),
    "random_fewshot":  dict(retrieval="random",     style_card=False, refine=False),
    "topic_rag":       dict(retrieval="topic_only", style_card=False, refine=False),
    "stylerag":        dict(retrieval="stylerag",   style_card=True,  refine=False),
    "stylerag_refine": dict(retrieval="stylerag",   style_card=True,  refine=True),
}


@dataclass
class GenerationResult:
    post: str
    metrics: dict
    exemplars: list
    trace: list = field(default_factory=list)  # one entry per draft: {"iter", "post", "metrics", "feedback"}
    prompt: str = ""


class StyleRAG:
    def __init__(self, llm, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        art = joblib.load(Path(self.cfg["paths"]["processed_dir"]) / "artifacts.joblib")
        self.df = art["df"]
        self.topics = art["topic_labels"]
        self.style = art["style_space"]
        self.retriever = DualRetriever(self.df, art["embeddings"], art["embedder"], self.cfg)
        self.evaluator = Evaluator(self.style, art["attribution"], art["engagement"], art["embedder"],
                                   art["topic_vectorizer"], art["topic_nmf"])
        self.reports = art.get("reports", {})
        self.llm = llm

    @property
    def creators(self) -> list[str]:
        return sorted(self.df["creator"].unique())

    def generate(self, creator: str, topic: str, length: str = "Medium", language: str = "English",
                 strategy: str = "stylerag_refine") -> GenerationResult:
        s = STRATEGIES[strategy]
        g = self.cfg["generation"]
        exemplars = self.retriever.retrieve(creator, topic, s["retrieval"])
        card = self.style.style_card(creator) if s["style_card"] else None
        base_prompt = build_generation_prompt(creator, topic, length, language, exemplars, card)
        ex_texts = [e.text for e in exemplars]

        draft = self.llm(base_prompt)
        m = self.evaluator.evaluate(draft, creator, topic, length, ex_texts)
        trace = [{"iter": 0, "post": draft, "metrics": m, "feedback": []}]

        if s["refine"]:
            for it in range(1, g["max_refine_iters"] + 1):
                style_ok = m["style_similarity"] >= g["style_threshold"]
                copy_ok = m["copy_overlap"] <= g["max_copy_overlap"]
                if style_ok and copy_ok and m["length_ok"]:
                    break  # converged
                feedback = [] if style_ok else self.style.feedback(m["_features"], creator)
                if not copy_ok:
                    feedback.append("Too much text is copied from the examples; rephrase in original words.")
                if not m["length_ok"]:
                    feedback.append(f"Adjust the length to the requested {length} range (now {m['n_words']} words).")
                if not feedback:
                    break
                draft = self.llm(build_refine_prompt(base_prompt, draft, feedback))
                m = self.evaluator.evaluate(draft, creator, topic, length, ex_texts)
                trace[-1]["feedback"] = feedback
                trace.append({"iter": it, "post": draft, "metrics": m, "feedback": []})

        best = max(trace, key=lambda t: Evaluator.objective(t["metrics"], g["max_copy_overlap"]))
        return GenerationResult(post=best["post"], metrics=best["metrics"], exemplars=exemplars,
                                trace=trace, prompt=base_prompt)
