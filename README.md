# StyleRAG: Engagement-Aware Retrieval and Stylometry-Guided Self-Refinement for Persona-Consistent LinkedIn Post Generation

> MTech (Artificial Intelligence) project — NIT Jalandhar · Preeti Saini

## Abstract

Large language models can write fluent social-media posts, but getting them to write
**in a specific person's style**, on a topic that person has rarely covered, is still hard.
The usual approach, few-shot prompting with posts filtered on exact metadata
(*author = X and topic = Y*), breaks down on real data. Most author–topic pairs have no
matching post, so the prompt silently falls back to zero-shot.

**StyleRAG** fixes this with three components:

1. **Decoupled dual-exemplar retrieval.** *Style exemplars* come from the target author and
   *content exemplars* from any author. Both are ranked by a two-stage hybrid score
   (semantic relevance → engagement-aware re-ranking) and diversified with Maximal Marginal Relevance.
2. **Explicit stylometric conditioning.** 17 interpretable features (sentence length, pronoun
   use, hashtag/emoji habits, question rate, list structure, …) are summarised into a
   *style card* that is injected into the prompt.
3. **Stylometry-guided self-refinement.** Each draft is measured in the same feature space. The
   largest deviations from the author's profile become concrete natural-language edit
   instructions ("Decrease average words per sentence: currently 26, target ≈ 8"), and the LLM
   revises until the draft converges or the iteration budget runs out.

Outputs are scored automatically with an **authorship-attribution classifier**, a **style-similarity
metric**, an **engagement predictor**, topic relevance and an originality (anti-copying) check.
An ablation study compares five strategies on in-domain and cross-topic requests.

## Dataset

[LinkedIn Influencers' Data (Kaggle)](https://www.kaggle.com/), 34,012 scraped posts.

| Step | Detail |
|---|---|
| Cleaning | Removes scraper artefacts (`…see more`, spaces used as line breaks), deduplicates, filters by length and language |
| Creator filter | Keeps creators with ≥ 150 posts so each style profile is stable |
| **Final corpus** | **23,491 posts · 43 creators** (153–1,794 posts each) |
| Engagement label | `log(1 + reactions + 2·comments)`, **z-scored within each creator**. Raw reactions mostly reflect follower count (171 to 18 M followers); the normalised score asks whether a post did well *for its author* |
| Topics | 15 topics found with NMF over TF-IDF (no per-post LLM calls, so it is reproducible and runs in seconds) |

## Method

```mermaid
flowchart LR
    Q[Creator + topic + length] --> R1[Style retrieval<br/>creator's own posts]
    Q --> R2[Content retrieval<br/>all other creators]
    R1 --> M[Two-stage hybrid rank<br/>+ MMR diversity]
    R2 --> M
    SC[Style card<br/>17 stylometric features] --> P[Prompt]
    M --> P --> LLM[gpt-oss-120b<br/>via Groq] --> D[Draft]
    D --> E[Evaluator<br/>style · authorship · engagement<br/>relevance · originality]
    E -- deviations → feedback --> LLM
    E --> OUT[Best draft]
```

**Retrieval score.** Stage 1 takes the top-60 candidates by cosine similarity to the topic query.
Stage 2 re-ranks them:

$$s(p) = 0.6\,\widetilde{\cos}(q, e_p) + 0.3\,\text{eng\_pct}(p) + 0.1\,\mathbb{1}[p \text{ not truncated}]$$

followed by MMR (λ = 0.7). Weights are in `configs/config.yaml`.

**Style similarity.** Features are z-normalised over the corpus. Each creator profile is the median
of their posts (the mean for sparse features). Similarity is
$1 / (1 + \overline{|z_{gen} - z_{creator}|})$, with each difference clipped at 3σ. Length and links are
excluded because the user sets the length and links can't be generated honestly.

**Refinement objective.** Among all drafts, the system returns the one that maximises
`style_sim + 0.5·P(author) + 0.2·relevance − copy/length penalties`.

## Evaluators (held-out 20 % test split)

| Evaluator | Model | Result |
|---|---|---|
| Authorship attribution (43 classes) | char 2–4-gram + word 1–2-gram TF-IDF → logistic SGD | **Accuracy 86.8 %**, macro-F1 0.849, top-3 93.6 % (chance 2.3 %) |
| Engagement predictor | HistGradientBoosting on 17 style + 15 topic features | Spearman ρ = 0.262, R² = 0.067 |

A strong attribution classifier makes "did the model actually write like this author?" a measurable
question. The engagement model is deliberately reported as a weak *proxy*: style and topic alone
explain only a small part of engagement.

## Ablation study

| Strategy | Retrieval | Style card | Refinement |
|---|---|---|---|
| `zero_shot` | – | – | – |
| `random_fewshot` | 3 random creator posts | – | – |
| `topic_rag` | 3 nearest creator posts (vanilla RAG) | – | – |
| `stylerag` | dual style + content, hybrid + MMR | ✓ | – |
| `stylerag_refine` | dual style + content, hybrid + MMR | ✓ | ✓ |

Every request is tested twice: **in-domain** (the creator's most frequent topic) and **cross-topic**
(a topic that is < 2 % of the creator's posts). Run it with:

```bash
python scripts/run_experiments.py --n-creators 6
```

Results go to `results/<model>/` (`ablation_summary.md`, `ablation_by_split.csv`, `ablation.png`,
and every generated post in `generations.jsonl`). *Fill in the table below after the run:*

| Strategy | Style sim ↑ | Attribution acc ↑ | Topic rel. ↑ | Copy overlap ↓ | Distinct-2 ↑ |
|---|---|---|---|---|---|
| zero_shot | | | | | |
| random_fewshot | | | | | |
| topic_rag | | | | | |
| stylerag | | | | | |
| stylerag_refine | | | | | |

> The free/developer Groq tier no longer serves the Llama models, so the default is the open-weight
> `openai/gpt-oss-120b`. Daily token limits apply; the script is resumable, so you can re-run it the
> next day, or use `--model openai/gpt-oss-20b` for a cheaper full run.

## Project structure

```
├── app.py                    # Streamlit research demo (generation, radar chart, refinement trace, evaluation)
├── main.py                   # alias: `streamlit run main.py` also launches the app
├── configs/config.yaml       # all hyper-parameters
├── stylerag/
│   ├── data.py               # cleaning, creator-normalised engagement, NMF topics
│   ├── stylometry.py         # 17 features, StyleSpace (profiles, similarity, feedback, style card)
│   ├── embeddings.py         # sentence-transformers with TF-IDF/LSA fallback
│   ├── retriever.py          # dual-exemplar two-stage retrieval + MMR
│   ├── prompts.py            # generation and refinement prompts
│   ├── llm.py                # Groq backend + offline MockLLM
│   ├── evaluator.py          # attribution, engagement, relevance, originality, diversity
│   └── pipeline.py           # retrieve → generate → evaluate → refine; ablation strategies
├── scripts/
│   ├── build_index.py        # builds every offline artefact (~1–2 min with TF-IDF; longer with SBERT on CPU)
│   └── run_experiments.py    # ablation study
├── tests/test_core.py        # unit tests (pytest)
└── data/extracted_raw/influencers_data.csv
```

## How to run

```bash
pip install -r requirements.txt
cp .env.example .env              # add GROQ_API_KEY
python scripts/build_index.py     # once
streamlit run app.py
python -m pytest -q               # unit tests
```

The app has an **Offline mode** toggle (mock LLM) that shows the full pipeline without an API key.

## Limitations and future work

- The scraper truncated long posts (~19 % of the corpus). These posts are down-weighted during
  retrieval but still shape the style profiles.
- The attribution classifier partly picks up *topic* words, not only style. Future work: train it
  on topic-masked text, or use a dedicated authorship-verification model.
- The engagement predictor is a weak proxy (ρ ≈ 0.26), and the engagement labels don't account
  for post age.
- Automatic metrics need to be backed by a small human study (blind A/B: "which post did the
  creator write?").
- Extensions: preference optimisation (DPO) on high- vs low-engagement pairs from the same
  creator, and multilingual (Hinglish) style transfer with code-mixing metrics.
