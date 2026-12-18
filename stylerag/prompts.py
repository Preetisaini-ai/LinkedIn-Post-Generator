"""Prompt templates. Kept in one place so ablations only change *what* is included."""
from __future__ import annotations

LENGTH_SPEC = {
    "Short": (25, 60),
    "Medium": (60, 130),
    "Long": (130, 250),
}

SYSTEM = (
    "You are a ghost-writer who writes LinkedIn posts that are indistinguishable from the "
    "target author's own writing. Never copy sentences from the examples; reuse only their style."
)


def _language_rule(language: str) -> str:
    if language == "Hinglish":
        return ("Write in Hinglish: a natural mix of Hindi and English, written only in the "
                "Latin alphabet (no Devanagari).")
    return "Write in English."


def build_generation_prompt(creator: str, topic: str, length: str, language: str,
                            exemplars: list, style_card: str | None) -> str:
    lo, hi = LENGTH_SPEC[length]
    parts = [
        f"Write one LinkedIn post as {creator}.",
        f"Topic: {topic}",
        f"Length: {lo}-{hi} words (this overrides the author's usual length).",
        _language_rule(language),
        "Do not invent URLs. Output only the post text — no preamble, no quotes.",
    ]
    if style_card:
        parts.append(f"\nMeasured writing-style profile of {creator} (follow it closely):\n{style_card}")

    style_ex = [e for e in exemplars if e.role in ("style", "random")]
    content_ex = [e for e in exemplars if e.role == "content"]
    if style_ex:
        parts.append(f"\nSTYLE EXAMPLES — real posts by {creator}. Imitate tone, structure, "
                     "punctuation, hashtag and emoji habits:")
        parts += [f"\n[Style example {i + 1}]\n{e.text}" for i, e in enumerate(style_ex)]
    if content_ex:
        parts.append("\nCONTENT EXAMPLES — posts by other authors on this topic. Use them only "
                     "for ideas/facts, NOT for style:")
        parts += [f"\n[Content example {i + 1}]\n{e.text}" for i, e in enumerate(content_ex)]
    return "\n".join(parts)


def build_refine_prompt(base_prompt: str, draft: str, feedback: list[str]) -> str:
    fb = "\n".join(f"- {m}" for m in feedback)
    return (
        f"{base_prompt}\n\n---\nHere is your previous draft:\n{draft}\n\n"
        f"An automatic stylometric analysis found these deviations from the author's real style:\n{fb}\n\n"
        "Rewrite the post fixing these issues while keeping the topic and the requested length. "
        "Output only the revised post."
    )
