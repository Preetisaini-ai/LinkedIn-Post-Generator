"""Interpretable stylometric features.

Each post is mapped to a fixed-length vector of human-readable style
features. These vectors are used for (1) building a creator's *style card*,
(2) measuring style fidelity of generated text and (3) producing concrete,
feature-level feedback for the self-refinement loop.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF\u2B50\u2B55\u203C\u2049\u2122\u2139\u2194-\u21AA]"
)
HASHTAG_RE = re.compile(r"#\w+")
URL_RE = re.compile(r"https?://\S+|lnkd\.in/\S+|www\.\S+")
WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’\-]*")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
BULLET_RE = re.compile(r"^\s*([-•▪►✅👉➡️✔️*]|\d+[.)])\s*")
FIRST_PERSON = {"i", "me", "my", "mine", "i'm", "i’ve", "i've", "i’m", "we", "our", "us"}
SECOND_PERSON = {"you", "your", "yours", "you're", "you’re", "you've", "you’ve"}
CTA_RE = re.compile(
    r"(what do you think|thoughts\?|let me know|comment below|share your|agree\?|follow me|"
    r"repost|link in (the )?comments|dm me|join us|sign up|register|apply here|read more)",
    re.I,
)

# name -> (description used in feedback, unit/format)
FEATURES: dict[str, str] = {
    "n_words": "total words",
    "n_paragraphs": "number of paragraphs/line blocks",
    "avg_sentence_len": "average words per sentence",
    "words_per_paragraph": "average words per paragraph",
    "avg_word_len": "average word length (characters)",
    "type_token_ratio": "vocabulary richness (unique/total words)",
    "emoji_per_100w": "emojis per 100 words",
    "n_hashtags": "number of hashtags",
    "question_ratio": "fraction of sentences that are questions",
    "exclaim_ratio": "fraction of sentences ending with '!'",
    "first_person_per_100w": "first-person pronouns (I/my/we) per 100 words",
    "second_person_per_100w": "second-person pronouns (you/your) per 100 words",
    "digits_per_100w": "numbers/statistics per 100 words",
    "caps_per_100w": "ALL-CAPS words per 100 words",
    "bullet_ratio": "fraction of lines that are bullet/list items",
    "has_link": "includes a link (0/1)",
    "has_cta": "ends with a call-to-action or question (0/1)",
}
FEATURE_NAMES = list(FEATURES)
SPARSE = ["emoji_per_100w", "question_ratio", "exclaim_ratio", "digits_per_100w", "caps_per_100w",
          "bullet_ratio", "has_link", "has_cta"]
# Length is controlled explicitly by the user and links can't be generated honestly,
# so these are excluded when scoring *style* fidelity.
STYLE_EVAL_FEATURES = [f for f in FEATURE_NAMES if f not in {"n_words", "n_paragraphs", "has_link"}]


def extract_features(text: str) -> dict[str, float]:
    text = text or ""
    no_url = URL_RE.sub(" ", text)
    words = WORD_RE.findall(HASHTAG_RE.sub(" ", no_url))
    n_words = max(len(words), 1)
    lower = [w.lower() for w in words]

    paragraphs = [p for p in re.split(r"\n+", text.strip()) if p.strip()]
    sentences = [s for s in SENT_SPLIT_RE.split(no_url.strip()) if len(WORD_RE.findall(s)) > 0]
    n_sent = max(len(sentences), 1)
    lines = [l for l in text.split("\n") if l.strip()]

    window = lower[:100]
    tail = text.strip()[-200:]

    return {
        "n_words": float(len(words)),
        "n_paragraphs": float(max(len(paragraphs), 1)),
        "avg_sentence_len": len(words) / n_sent,
        "words_per_paragraph": len(words) / max(len(paragraphs), 1),
        "avg_word_len": float(np.mean([len(w) for w in words])) if words else 0.0,
        "type_token_ratio": len(set(window)) / max(len(window), 1),
        "emoji_per_100w": 100 * len(EMOJI_RE.findall(text)) / n_words,
        "n_hashtags": float(len(HASHTAG_RE.findall(text))),
        "question_ratio": sum(s.strip().endswith("?") for s in sentences) / n_sent,
        "exclaim_ratio": sum(s.strip().endswith("!") for s in sentences) / n_sent,
        "first_person_per_100w": 100 * sum(w in FIRST_PERSON for w in lower) / n_words,
        "second_person_per_100w": 100 * sum(w in SECOND_PERSON for w in lower) / n_words,
        "digits_per_100w": 100 * len(re.findall(r"\b\d[\d,.%]*\b", no_url)) / n_words,
        "caps_per_100w": 100 * sum(w.isupper() and len(w) > 1 for w in words) / n_words,
        "bullet_ratio": sum(bool(BULLET_RE.match(l)) for l in lines) / max(len(lines), 1),
        "has_link": float(bool(URL_RE.search(text))),
        "has_cta": float(bool(CTA_RE.search(tail)) or tail.rstrip().endswith("?")),
    }


def feature_matrix(texts) -> pd.DataFrame:
    return pd.DataFrame([extract_features(t) for t in texts], columns=FEATURE_NAMES)


class StyleSpace:
    """Global z-normalisation + per-creator style profiles."""

    def __init__(self, feats: pd.DataFrame, creators: pd.Series):
        self.mu = feats.mean()
        self.sigma = feats.std().replace(0, 1.0)
        z = (feats - self.mu) / self.sigma
        # median is robust to the few extreme posts every creator has
        # (sparse features such as emojis/questions are mostly 0, so the mean is more informative there)
        self.profiles_raw = feats.groupby(creators.values).median()
        self.profiles_z = z.groupby(creators.values).median()
        self.profiles_raw[SPARSE] = feats[SPARSE].groupby(creators.values).mean()
        self.profiles_z[SPARSE] = z[SPARSE].groupby(creators.values).mean()

    def z(self, feats: dict | pd.Series) -> pd.Series:
        s = pd.Series(feats)[FEATURE_NAMES]
        return (s - self.mu) / self.sigma

    def similarity(self, feats: dict, creator: str) -> float:
        """Style similarity in [0,1]: 1 / (1 + mean |z_gen - z_creator|), clipped per feature."""
        diff = (self.z(feats) - self.profiles_z.loc[creator])[STYLE_EVAL_FEATURES].abs().clip(upper=3.0)
        return float(1.0 / (1.0 + diff.mean()))

    def per_feature_z(self, feats: dict, creator: str) -> pd.DataFrame:
        """Generated vs creator profile in z-space (used for the radar chart in the app)."""
        return pd.DataFrame({"generated": self.z(feats)[STYLE_EVAL_FEATURES],
                             "creator": self.profiles_z.loc[creator][STYLE_EVAL_FEATURES]})

    def feedback(self, feats: dict, creator: str, top_k: int = 3) -> list[str]:
        """Natural-language edit instructions for the largest style deviations."""
        diff = (self.z(feats) - self.profiles_z.loc[creator])[STYLE_EVAL_FEATURES]
        target = self.profiles_raw.loc[creator]
        msgs = []
        for name in diff.abs().sort_values(ascending=False).index[:top_k]:
            if abs(diff[name]) < 0.5:
                break
            cur, tgt = feats[name], target[name]
            direction = "Decrease" if diff[name] > 0 else "Increase"
            msgs.append(f"{direction} {FEATURES[name]}: currently {cur:.2f}, target ≈ {tgt:.2f}.")
        return msgs

    def style_card(self, creator: str) -> str:
        """Compact, human-readable description of a creator's measurable style."""
        p = self.profiles_raw.loc[creator]
        lines = [
            f"- Typical length: ~{p.n_words:.0f} words in ~{p.n_paragraphs:.0f} paragraph(s)",
            f"- Sentences average ~{p.avg_sentence_len:.0f} words",
            f"- Hashtags per post: ~{p.n_hashtags:.0f}; emojis per 100 words: {p.emoji_per_100w:.1f}",
            f"- First-person (I/we) per 100 words: {p.first_person_per_100w:.1f}; "
            f"addresses reader (you) per 100 words: {p.second_person_per_100w:.1f}",
            f"- Questions in {100 * p.question_ratio:.0f}% of sentences; uses numbers/stats: "
            f"{p.digits_per_100w:.1f} per 100 words",
            f"- Bullet/list lines: {100 * p.bullet_ratio:.0f}%; ends with a call-to-action/question in "
            f"{100 * p.has_cta:.0f}% of posts",
        ]
        return "\n".join(lines)
