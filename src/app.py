import os
import streamlit as st
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ─────────────────────────────────────────────
# 1. PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Finance RAG Assistant",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Finance Document Assistant")
st.caption("Powered by Mistral 7B + RAG | Answers grounded in your documents")

# ─────────────────────────────────────────────
# 2. LOAD MODELS (cached so they don't reload on every interaction)
# ─────────────────────────────────────────────
@st.cache_resource
def load_chain():
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cuda"},
        encode_kwargs={"normalize_embeddings": True}
    )

    vectorstore = Chroma(
        persist_directory="../vectorstore",
        embedding_function=embeddings
    )

    llm = ChatOllama(
        model="mistral",
        temperature=0.1,
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 6}
    )

    prompt = PromptTemplate.from_template("""
You are a financial analyst assistant with expertise in banking regulations
and financial documents. Answer the question using ONLY the context provided
below. If the answer is not in the context, say "I don't have enough
information in the provided documents to answer this." Do not make up information.

Context:
{context}

Question:
{question}

Answer:""")

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain, retriever

# ─────────────────────────────────────────────
# 3. SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("📚 Document Corpus")
    st.info("Documents loaded into vector store:")

    docs_path = "../docs"
    for f in os.listdir(docs_path):
        if f.endswith(".pdf"):
            st.markdown(f"• {f}")

    st.divider()
    st.header("⚙️ Model Info")
    st.markdown("**LLM:** Mistral 7B (local)")
    st.markdown("**Embeddings:** all-MiniLM-L6-v2")
    st.markdown("**Vector Store:** ChromaDB")
    st.markdown("**Chunks:** 8,568")

    st.divider()
    st.header("💡 Sample Questions")
    sample_questions = [
        "What is the countercyclical capital buffer?",
        "How does leverage ratio work?",
        "What are Tier 1 capital requirements?",
        "Explain liquidity coverage ratio.",
    ]
    for q in sample_questions:
        if st.button(q, use_container_width=True):
            st.session_state.selected_question = q

# ─────────────────────────────────────────────
# 4. CHAT INTERFACE
# ─────────────────────────────────────────────
# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message:
            with st.expander("📚 Sources"):
                for source in message["sources"]:
                    st.markdown(f"- {source}")

# Handle sample question buttons from sidebar
if "selected_question" in st.session_state:
    prompt_input = st.session_state.selected_question
    del st.session_state.selected_question
else:
    prompt_input = None

# Chat input
user_input = st.chat_input("Ask a question about your financial documents...") or prompt_input

if user_input:
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Retrieving from documents and generating answer..."):
            chain, retriever = load_chain()

            answer = chain.invoke(user_input)
            source_docs = retriever.invoke(user_input)

            # Deduplicated sources
            sources = list(set([
                f"{os.path.basename(doc.metadata.get('source', 'unknown'))} "
                f"| Page {doc.metadata.get('page', '?')}"
                for doc in source_docs
            ]))

        st.markdown(answer)
        with st.expander("📚 Sources"):
            for source in sources:
                st.markdown(f"- {source}")

    # Add assistant message to history
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })