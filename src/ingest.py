import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# ─────────────────────────────────────────────
# 1. LOAD ALL PDFs FROM docs/ FOLDER
# ─────────────────────────────────────────────
DOCS_PATH       = "../docs"
VECTORSTORE_PATH = "../vectorstore"

print("📄 Loading documents...")

docs = []
for filename in os.listdir(DOCS_PATH):
    if filename.endswith(".pdf"):
        filepath = os.path.join(DOCS_PATH, filename)
        loader = PyPDFLoader(filepath)
        pages = loader.load()
        docs.extend(pages)
        print(f"   ✅ Loaded: {filename} ({len(pages)} pages)")

print(f"\n📊 Total pages loaded: {len(docs)}")

# ─────────────────────────────────────────────
# 2. CHUNK THE DOCUMENTS
# ─────────────────────────────────────────────
print("\n✂️  Chunking documents...")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,        # ~500 characters per chunk
    chunk_overlap=50,      # 50 char overlap between chunks
    separators=["\n\n", "\n", ".", " "]  # split priority order
)

chunks = splitter.split_documents(docs)
print(f"   Total chunks created: {len(chunks)}")
print(f"   Avg chunk size: {sum(len(c.page_content) for c in chunks) // len(chunks)} chars")

# Preview one chunk so you can see what they look like
print(f"\n🔍 Sample chunk:\n{'-'*40}")
print(chunks[10].page_content)
print(f"{'-'*40}")
print(f"Source: {chunks[10].metadata}")

# ─────────────────────────────────────────────
# 3. CREATE EMBEDDINGS
# ─────────────────────────────────────────────
print("\n🧠 Loading embedding model...")
print("   (First run downloads ~90MB model — subsequent runs are instant)")

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",  # fast, lightweight, great for retrieval
    model_kwargs={"device": "cuda"}, # uses your GPU 🎮
    encode_kwargs={"normalize_embeddings": True}
)

print("   ✅ Embedding model loaded")

# ─────────────────────────────────────────────
# 4. STORE IN CHROMADB
# ─────────────────────────────────────────────
print("\n💾 Creating vector store...")

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=VECTORSTORE_PATH
)

print(f"   ✅ Vector store created at: {VECTORSTORE_PATH}")
print(f"   Total vectors stored: {vectorstore._collection.count()}")

# ─────────────────────────────────────────────
# 5. TEST RETRIEVAL
# ─────────────────────────────────────────────
print("\n🔎 Testing retrieval...")

test_query = "What are the capital requirements for banks?"
results = vectorstore.similarity_search(test_query, k=3)

print(f"\nQuery: '{test_query}'")
print(f"Top 3 retrieved chunks:\n")
for i, doc in enumerate(results):
    print(f"  [{i+1}] Source: {doc.metadata.get('source', 'unknown')} "
          f"| Page: {doc.metadata.get('page', '?')}")
    print(f"       {doc.page_content[:150]}...")
    print()

print("✅ Ingestion complete — ready for Stage 2")