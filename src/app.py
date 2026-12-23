"""Streamlit chat UI for the Finance RAG Assistant.

    streamlit run src/app.py
"""

import config  # first import: applies the Windows import-order guard

import time

import streamlit as st

from pipeline import LLMUnavailableError, RAGOptions, RAGPipeline
from retriever import IndexUnavailableError

SAMPLE_QUESTIONS = [
    "What is the countercyclical capital buffer?",
    "How is the leverage ratio defined under Basel III?",
    "What was SBI's net profit in FY2024-25?",
    "How did Axis Bank's gross NPA ratio change in FY2024-25?",
    "Which schemes support credit access for MSMEs?",
]
CONFIDENCE_BADGES = {
    "high": ("green", "High retrieval confidence"),
    "medium": ("orange", "Medium retrieval confidence"),
    "low": ("red", "Low retrieval confidence"),
    "unknown": ("gray", "Confidence n/a (reranker off)"),
}
VERDICT_BADGES = {
    "SUPPORTED": ("green", "Grounded in sources"),
    "PARTIAL": ("orange", "Partly grounded"),
    "UNSUPPORTED": ("red", "Not grounded in sources"),
    "UNKNOWN": ("gray", "Grounding check inconclusive"),
}
TIMING_LABELS = {
    "condense": "Rewrite follow-up", "multi_query": "Multi-query", "hyde": "HyDE draft",
    "dense": "Vector search", "bm25": "BM25 search", "rerank": "Rerank",
    "generate": "Generate answer", "verify": "Grounding check",
}

st.set_page_config(page_title="Finance RAG Assistant", page_icon="🏦", layout="wide")


def md_escape(text: str) -> str:
    """Stop Streamlit from rendering "$...$" in financial text as LaTeX."""
    return text.replace("$", r"\$")


@st.cache_resource(show_spinner="Loading embedding model, reranker and search index...")
def load_pipeline() -> RAGPipeline:
    return RAGPipeline()


def render_details(d: dict) -> None:
    """Badges, interpreted query, sources and retrieval trace under an answer."""
    color, label = CONFIDENCE_BADGES[d["confidence"]]
    badges = [f":{color}-badge[{label}]"]
    if d["refused"]:
        badges.append(":gray-badge[Declined: no relevant passages]" if d["refusal_reason"] == "gate"
                      else ":gray-badge[Declined: answer not in the passages]")
    if d["grounding"]:
        color, label = VERDICT_BADGES.get(d["grounding"][0], VERDICT_BADGES["UNKNOWN"])
        badges.append(f":{color}-badge[{label}]")
    st.markdown(" ".join(badges))
    if d["standalone_question"].strip().lower() != d["question"].strip().lower():
        st.caption(f"🔎 Searched for: *{md_escape(d['standalone_question'])}*")
    if d["grounding"] and d["grounding"][1]:
        st.caption(f"🛡️ {md_escape(d['grounding'][1])}")
    if not d["refused"] and not d["cited"]:
        st.caption("⚠️ The answer cites no passage. Check it against the sources.")

    if d["sources"]:
        cited = sum(s["cited"] for s in d["sources"])
        with st.expander(f"📚 Sources ({cited} cited of {len(d['sources'])} retrieved)"):
            for s in d["sources"]:
                mark = "✅ cited" if s["cited"] else "not cited"
                st.markdown(
                    f"**[{s['n']}] {s['doc_title']}**, page {s['page']} · "
                    f"{d['score_kind']} {s['score']:.2f} · found by {' + '.join(s['channels'])} · {mark}"
                )
                st.markdown("> " + md_escape(s["evidence"]).replace("\n", " "))

    with st.expander("🔍 Retrieval trace"):
        timings = d["timings"]
        if timings:
            st.markdown(" · ".join(
                f"{TIMING_LABELS.get(k, k)} **{v * 1000:,.0f} ms**" for k, v in timings.items()
            ))
        if d["query_variants"]:
            st.markdown("**Multi-query variants**\n" + "\n".join(f"- {md_escape(q)}" for q in d["query_variants"]))
        if d["hyde_passage"]:
            st.markdown(f"**HyDE draft** (used only for search)\n> {md_escape(d['hyde_passage'])}")
        if d["candidates"]:
            st.markdown("**Top candidates after fusion" + (" and reranking**" if d["score_kind"] == "relevance" else "**"))
            st.dataframe(
                d["candidates"], hide_index=True, width="stretch",
                column_config={
                    "rank": st.column_config.NumberColumn("#", width="small"),
                    "document": st.column_config.TextColumn("Document"),
                    "page": st.column_config.NumberColumn("Page", width="small"),
                    "found_by": st.column_config.TextColumn("Found by"),
                    "rrf": st.column_config.NumberColumn("RRF", format="%.4f"),
                    "rerank": st.column_config.ProgressColumn("Rerank", min_value=0.0, max_value=1.0, format="%.3f"),
                    "used": st.column_config.CheckboxColumn("In context"),
                    "text": st.column_config.TextColumn("Chunk", width="large"),
                },
            )


# ─────────────────────────────────────────────
# Load
# ─────────────────────────────────────────────
st.title("🏦 Finance Document Assistant")
st.caption("Local advanced RAG: hybrid search, cross-encoder reranking and cited answers from a local 7B model")

try:
    pipeline = load_pipeline()
except IndexUnavailableError as exc:
    st.error(str(exc))
    st.stop()

documents = {d["source"]: d for d in pipeline.retriever.documents}

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("📚 Document corpus")
    selected = st.multiselect(
        "Search in", options=list(documents), default=list(documents),
        format_func=lambda source: documents[source]["title"],
        help="Restrict retrieval to specific documents (metadata filtering).",
    )
    counts = pipeline.retriever.manifest["counts"]
    st.caption(f"{counts['pages']:,} pages · {counts['parents']:,} passages · {counts['children']:,} search chunks")

    st.divider()
    st.header("⚙️ Retrieval pipeline")
    hybrid = st.toggle("Hybrid search (BM25 + vectors)", value=True,
                       help="Adds keyword search, which catches exact terms such as 'CET1' or 'Schedule 5'.")
    rerank = st.toggle("Cross-encoder reranking", value=True,
                       help="Rescores the top candidates jointly with the question. Also powers the relevance gate.")
    multi_query = st.toggle("Multi-query expansion", value=False,
                            help="The LLM rewrites the question 3 ways and all variants are searched. Adds one LLM call.")
    hyde = st.toggle("HyDE search", value=False,
                     help="The LLM drafts a hypothetical answer that is embedded and searched. Adds one LLM call.")
    verify = st.toggle("Grounding check", value=False,
                       help="The LLM checks the answer against the passages. Adds one LLM call.")
    top_k = st.slider("Passages given to the LLM", min_value=3, max_value=8, value=config.TOP_K)

    st.divider()
    st.header("🧠 Models")
    st.markdown(
        f"**LLM:** `{config.LLM_MODEL}` via Ollama  \n"
        f"**Embeddings:** `{config.EMBED_MODEL}`  \n"
        f"**Reranker:** `{config.RERANK_MODEL}`  \n"
        f"**Device:** `{pipeline.retriever.device}`"
    )

    st.divider()
    st.header("💡 Sample questions")
    clicked = None
    for sample in SAMPLE_QUESTIONS:
        if st.button(sample, width="stretch"):
            clicked = sample
    if st.button("🗑️ Clear conversation", width="stretch", type="tertiary"):
        st.session_state.messages = []
        st.rerun()

# ─────────────────────────────────────────────
# Chat
# ─────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.info(
        "Ask about Basel III capital rules or the 2024-25 annual reports of SBI, Axis Bank and the "
        "Ministry of MSME. Follow-up questions work, and every answer cites its sources."
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(md_escape(message["content"]))
        if message["role"] == "assistant":
            render_details(message["details"])

question = st.chat_input("Ask a question about your financial documents...") or clicked

if question:
    if not selected:
        st.warning("Select at least one document in the sidebar.")
        st.stop()
    history = [(m["role"], m["content"]) for m in st.session_state.messages]
    options = RAGOptions(
        hybrid=hybrid, rerank=rerank, multi_query=multi_query, hyde=hyde, verify=verify, top_k=top_k,
        sources=selected if len(selected) < len(documents) else None,
    )
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(md_escape(question))

    with st.chat_message("assistant"):
        try:
            with st.status("Understanding the question...", expanded=False) as status:
                prepared = pipeline.prepare(question, history, options,
                                            progress=lambda message: status.update(label=message))
                if prepared.refuse:
                    status.update(label="No sufficiently relevant passages found", state="complete")
                else:
                    status.update(label=f"Retrieved {len(prepared.passages)} passages "
                                        f"({prepared.confidence} confidence)", state="complete")

            raw_tokens: list[str] = []

            def token_stream():
                for token in pipeline.stream_answer(prepared):
                    raw_tokens.append(token)
                    yield md_escape(token)

            started = time.perf_counter()
            st.write_stream(token_stream())
            prepared.timings["generate"] = time.perf_counter() - started
            if verify and not prepared.refuse:
                with st.spinner("Checking the answer against the sources..."):
                    response = pipeline.finalize(prepared, "".join(raw_tokens))
            else:
                response = pipeline.finalize(prepared, "".join(raw_tokens))
        except LLMUnavailableError as exc:
            st.session_state.messages.pop()  # drop the unanswered question so a retry starts clean
            st.error(str(exc))
            st.stop()

        details = response.to_dict()
        render_details(details)

    st.session_state.messages.append({"role": "assistant", "content": response.answer, "details": details})
