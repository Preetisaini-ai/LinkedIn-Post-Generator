"""LLM backends. `GroqLLM` for real runs, `MockLLM` for offline tests/CI."""
from __future__ import annotations

import os
import random
import re
import time

from .prompts import SYSTEM


class GroqLLM:
    def __init__(self, model: str = "openai/gpt-oss-120b", temperature: float = 0.7, retries: int = 5):
        from dotenv import load_dotenv
        from langchain_groq import ChatGroq

        load_dotenv()
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY not set. Copy .env.example to .env and add your key.")
        self.llm = ChatGroq(groq_api_key=key, model_name=model, temperature=temperature)
        self.retries = retries
        self.name = model

    def __call__(self, prompt: str) -> str:
        for attempt in range(self.retries):
            try:
                out = self.llm.invoke([("system", SYSTEM), ("human", prompt)]).content
                # reasoning models may leak a <think> block into the content
                return re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()
            except Exception as e:  # rate limits on the free tier are common -> retry
                permanent = any(k in str(e) for k in ("model_not_found", "invalid_api_key", "401", "404"))
                if permanent or attempt == self.retries - 1:
                    raise
                time.sleep(min(60, 2 ** attempt * 5))
        return ""


class MockLLM:
    """Deterministic stand-in: stitches sentences from the exemplars in the prompt.
    Lets the full pipeline (retrieval -> generation -> evaluation -> refinement) run without an API key."""

    name = "mock"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def __call__(self, prompt: str) -> str:
        import re
        blocks = re.split(r"\[(?:Style|Content) example \d+\]\n", prompt)[1:]
        sents = [s for b in blocks for s in re.split(r"(?<=[.!?])\s+", b.split("\n\n")[0]) if len(s.split()) > 4]
        if not sents:
            return "Consistency beats intensity. Show up every day, learn something, and share it. What is one habit that changed your career?"
        self.rng.shuffle(sents)
        return " ".join(sents[:5])
