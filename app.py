"""StyleRAG research demo.

    streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from stylerag.config import load_config
from stylerag.llm import GroqLLM, MockLLM
from stylerag.pipeline import STRATEGIES, StyleRAG
from stylerag.stylometry import FEATURES

st.set_page_config(page_title="StyleRAG · LinkedIn Post Generator", layout="wide")
CFG = load_config()

STRATEGY_HELP = {
    "zero_shot": "No examples (baseline)",
    "random_fewshot": "3 random posts by the creator",
    "topic_rag": "Nearest creator posts by topic (vanilla RAG)",
    "stylerag": "Dual style/content retrieval + style card",
    "stylerag_refine": "StyleRAG + stylometry-guided self-refinement (full method)",
}


@st.cache_resource(show_spinner="Loading index and evaluators…")
def load_generator(use_mock: bool) -> StyleRAG:
    llm = MockLLM() if use_mock else GroqLLM(CFG["generation"]["model"], CFG["generation"]["temperature"])
    return StyleRAG(llm, CFG)


def radar(zdf: pd.DataFrame, creator: str) -> go.Figure:
    labels = [FEATURES[f].split(" (")[0] for f in zdf.index]
    clip = zdf.clip(-3, 3)
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=list(clip["creator"]) + [clip["creator"].iloc[0]],
                                  theta=labels + [labels[0]], fill="toself", name=creator))
    fig.add_trace(go.Scatterpolar(r=list(clip["generated"]) + [clip["generated"].iloc[0]],
                                  theta=labels + [labels[0]], fill="toself", name="Generated"))
    fig.update_layout(polar=dict(radialaxis=dict(range=[-3, 3])), height=460,
                      margin=dict(l=40, r=40, t=30, b=30), legend=dict(orientation="h"))
    return fig


# ---------------------------------------------------------------- sidebar
st.sidebar.title("StyleRAG")
st.sidebar.caption("Engagement-aware retrieval + stylometry-guided self-refinement")
use_mock = st.sidebar.toggle("Offline mode (no API key)", value=False,
                             help="Uses a mock LLM so the pipeline can be demonstrated without Groq.")
try:
    gen = load_generator(use_mock)
except FileNotFoundError:
    st.error("Index not found. Run `python scripts/build_index.py` first.")
    st.stop()
except (RuntimeError, ImportError) as e:
    st.error(str(e))
    st.stop()

creator = st.sidebar.selectbox("Creator (style to imitate)", gen.creators)
topic_mode = st.sidebar.radio("Topic", ["Discovered topic", "Custom topic"], horizontal=True)
if topic_mode == "Discovered topic":
    topic = st.sidebar.selectbox("Topic cluster (NMF)", sorted(gen.topics)).replace(" / ", ", ")
else:
    topic = st.sidebar.text_input("Describe the topic", "Lessons from failing my first startup")
length = st.sidebar.select_slider("Length", ["Short", "Medium", "Long"], value="Medium")
language = st.sidebar.radio("Language", ["English", "Hinglish"], horizontal=True)
strategy = st.sidebar.selectbox("Strategy", list(STRATEGIES), index=len(STRATEGIES) - 1,
                                format_func=lambda s: f"{s} — {STRATEGY_HELP[s]}")
go_btn = st.sidebar.button("Generate post", type="primary", width="stretch")

tab_gen, tab_style, tab_eval = st.tabs(["✍️ Generate", "🔍 Creator style explorer", "📊 Evaluation"])

# ---------------------------------------------------------------- generate
with tab_gen:
    if go_btn:
        with st.spinner("Retrieving exemplars → generating → evaluating → refining…"):
            st.session_state["res"] = (gen.generate(creator, topic, length, language, strategy), creator)
    if "res" not in st.session_state:
        st.info("Choose a creator and topic in the sidebar, then click **Generate post**.")
    else:
        res, who = st.session_state["res"]
        m = res.metrics
        left, right = st.columns([3, 2])
        with left:
            st.subheader("Generated post")
            st.text_area("post", res.post, height=320, label_visibility="collapsed")
            st.caption(f"{m['n_words']} words · {len(res.trace)} draft(s) · strategy `{strategy}`")
        with right:
            st.subheader("Automatic evaluation")
            c1, c2 = st.columns(2)
            c1.metric("Style similarity", f"{m['style_similarity']:.2f}")
            c2.metric("Authorship confidence", f"{m['attribution_prob']:.0%}",
                      help=f"Classifier attributes this post to: {m['attributed_to']}")
            c1.metric("Predicted engagement", f"{m['engagement_percentile']:.0%} pct",
                      help="Proxy model of creator-normalised engagement")
            c2.metric("Originality", f"{1 - m['copy_overlap']:.0%}",
                      help="1 − max 5-gram overlap with retrieved exemplars")
            c1.metric("Topic relevance", f"{m['topic_relevance']:.2f}")
            c2.metric("Attributed to", "✅ target" if m["attributed_to"] == who else f"❌ {m['attributed_to'][:18]}")

        st.subheader("Stylometric fingerprint (z-scores)")
        st.plotly_chart(radar(gen.style.per_feature_z(m["_features"], who), who), width="stretch")

        if len(res.trace) > 1:
            st.subheader("Self-refinement trace")
            trace_df = pd.DataFrame([{"draft": t["iter"], "style_sim": t["metrics"]["style_similarity"],
                                      "authorship": t["metrics"]["attribution_prob"],
                                      "copy_overlap": t["metrics"]["copy_overlap"],
                                      "feedback given": " | ".join(t["feedback"])} for t in res.trace])
            st.dataframe(trace_df.round(3), width="stretch", hide_index=True)
            for t in res.trace:
                with st.expander(f"Draft {t['iter']}"):
                    st.write(t["post"])

        if res.exemplars:
            st.subheader("Retrieved exemplars")
            st.dataframe(pd.DataFrame([{"role": e.role, "creator": e.creator, "topic sim": e.topic_sim,
                                        "engagement pct": e.engagement_pct, "text": e.text[:160] + "…"}
                                       for e in res.exemplars]).round(3),
                         width="stretch", hide_index=True)
        with st.expander("Full prompt sent to the LLM"):
            st.code(res.prompt, language="markdown")

# ---------------------------------------------------------------- style explorer
with tab_style:
    sub = gen.df[gen.df.creator == creator]
    a, b = st.columns([2, 3])
    with a:
        st.subheader(creator)
        st.caption(str(sub["headline"].iloc[0]) if pd.notna(sub["headline"].iloc[0]) else "")
        st.metric("Posts in corpus", len(sub))
        st.markdown("**Style card (injected into the prompt)**")
        st.text(gen.style.style_card(creator))
    with b:
        st.markdown("**Topic distribution**")
        st.bar_chart(sub["topic"].value_counts(normalize=True).head(8))
    st.markdown("**Top posts by creator-normalised engagement**")
    st.dataframe(sub.nlargest(5, "engagement_z")[["text", "reactions", "comments", "engagement_z"]].round(2),
                 width="stretch", hide_index=True)

# ---------------------------------------------------------------- evaluation
with tab_eval:
    rep = gen.reports
    if rep:
        c = rep["corpus"]
        st.markdown(f"**Corpus:** {c['posts']:,} posts · {c['creators']} creators · "
                    f"{len(c['topics'])} NMF topics · embeddings: `{c['embedding_backend']}`")
        a, b = st.columns(2)
        with a:
            st.markdown("**Authorship-attribution evaluator** (held-out 20%)")
            ar = rep["attribution"]
            st.write(pd.DataFrame({"value": [ar["accuracy"], ar["macro_f1"], ar["top3_accuracy"],
                                             ar["chance_accuracy"]]},
                                  index=["accuracy", "macro-F1", "top-3 accuracy", "chance"]).round(3))
        with b:
            st.markdown("**Engagement predictor** (held-out 20%)")
            st.write(pd.DataFrame({"value": [rep["engagement"]["spearman_rho"], rep["engagement"]["r2"]]},
                                  index=["Spearman ρ", "R²"]).round(3))
    runs = sorted(Path(CFG["paths"]["results_dir"]).glob("*/ablation_summary.csv"))
    if runs:
        st.markdown("### Ablation study")
        run = st.selectbox("Run", runs, format_func=lambda p: p.parent.name)
        st.dataframe(pd.read_csv(run, index_col=0), width="stretch")
        img = run.parent / "ablation.png"
        if img.exists():
            st.image(str(img))
    else:
        st.info("No ablation results yet. Run `python scripts/run_experiments.py`.")
