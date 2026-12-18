"""Dense text embeddings with a graceful fallback.

`sbert`  : sentence-transformers (semantic, needs a one-time model download)
`tfidf`  : TF-IDF + truncated SVD (LSA) — fully offline, fast on CPU
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

from .config import get_logger

log = get_logger(__name__)


class Embedder:
    def __init__(self, backend: str = "auto", sbert_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                 seed: int = 42):
        self.backend = backend
        self.sbert_model = sbert_model
        self.seed = seed
        self._model = None
        if backend in ("auto", "sbert"):
            try:
                from sentence_transformers import SentenceTransformer  # noqa: F401
                self.backend = "sbert"
            except ImportError:
                if backend == "sbert":
                    raise
                log.info("sentence-transformers not installed -> using TF-IDF/LSA embeddings")
                self.backend = "tfidf"

    def fit(self, texts) -> "Embedder":
        if self.backend == "sbert":
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.sbert_model)
        else:
            self._model = make_pipeline(
                TfidfVectorizer(max_features=50000, stop_words="english", ngram_range=(1, 2),
                                min_df=3, sublinear_tf=True),
                TruncatedSVD(n_components=256, random_state=self.seed),
                Normalizer(copy=False),
            )
            self._model.fit(list(texts))
        return self

    def encode(self, texts) -> np.ndarray:
        texts = list(texts)
        if self.backend == "sbert":
            return self._model.encode(texts, batch_size=64, show_progress_bar=len(texts) > 500,
                                      normalize_embeddings=True).astype(np.float32)
        return self._model.transform(texts).astype(np.float32)

    # sentence-transformers models are reloaded by name instead of being pickled
    def __getstate__(self):
        state = self.__dict__.copy()
        if self.backend == "sbert":
            state["_model"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self.backend == "sbert" and self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.sbert_model)
