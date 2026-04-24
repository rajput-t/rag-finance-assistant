import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ─────────────────────────────────────────────
# 1. LOAD VECTOR STORE
# ─────────────────────────────────────────────
VECTORSTORE_PATH = "../vectorstore"

print("Loading embedding model...")
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cuda"},
    encode_kwargs={"normalize_embeddings": True}
)

vectorstore = Chroma(
    persist_directory=VECTORSTORE_PATH,
    embedding_function=embeddings
)
print(f"✅ Vector store loaded — {vectorstore._collection.count()} chunks")

# ─────────────────────────────────────────────
# 2. LOAD MISTRAL VIA OLLAMA
# ─────────────────────────────────────────────
print("\nLoading Mistral 7B via Ollama...")
llm = ChatOllama(
    model="mistral",
    temperature=0.1,
)
print("✅ Mistral 7B loaded")

# ─────────────────────────────────────────────
# 3. RETRIEVER
# ─────────────────────────────────────────────
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 6}
)

# ─────────────────────────────────────────────
# 4. PROMPT
# ─────────────────────────────────────────────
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

# ─────────────────────────────────────────────
# 5. LCEL CHAIN
# ─────────────────────────────────────────────
def format_docs(docs):
    """Concatenate retrieved chunks into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)

def get_sources(docs):
    """Extract source metadata from retrieved chunks."""
    return [
        f"{os.path.basename(doc.metadata.get('source', 'unknown'))} | "
        f"Page {doc.metadata.get('page', '?')}"
        for doc in docs
    ]

# Build the chain using LCEL pipe syntax
chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

print("✅ RAG chain ready\n")

# ─────────────────────────────────────────────
# 6. TEST WITH SAMPLE QUESTIONS
# ─────────────────────────────────────────────
questions = [
    "What are the minimum capital requirements for banks under Basel III?",
    "How does leverage ratio work in banking regulations?",
    "What is the countercyclical capital buffer?",
]

for question in questions:
    print(f"\n{'='*60}")
    print(f"Q: {question}")
    print(f"{'='*60}")

    # Get answer
    answer = chain.invoke(question)

    # Get sources separately
    source_docs = retriever.invoke(question)
    sources = get_sources(source_docs)

    print(f"\nA: {answer}")
    print(f"\n📚 Sources:")
    for source in set(sources):  # set() removes duplicates
        print(f"   - {source}")

print("\n✅ RAG chain test complete")