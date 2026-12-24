# 🏦 Finance RAG Assistant — Local Advanced RAG over Financial Documents

[![tests](https://github.com/rajput-t/rag-finance-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/rajput-t/rag-finance-assistant/actions/workflows/tests.yml)

> A fully local Retrieval-Augmented Generation (RAG) system that answers questions
> about banking regulation and bank annual reports with **cited, grounded answers**.
> Hybrid search, cross-encoder reranking and Qwen 2.5 7B: no API costs, no internet
> required at inference time.

---

![Chat with a cited answer, a follow-up question and a refusal](screenshots/chat_ui.png)

---

## 📌 Project Highlights

- **Careful ingestion** of 4 financial PDFs (1,256 pages): text cleaning, ₹-symbol repair, running header/footer removal, and page-aligned **parent/child chunking** (2,486 passages, 11,610 search chunks)
- **Hybrid retrieval**: BGE dense vectors in ChromaDB plus BM25 keyword search, fused with **Reciprocal Rank Fusion**
- **Cross-encoder reranking** and **small-to-big** expansion: search precise ~400-char chunks, give the LLM their ~2,000-char parent passages
- **Conversational**: follow-ups such as *"What about Axis Bank?"* are rewritten into standalone search queries
- **Optional query expansion**: multi-query rewriting and HyDE (hypothetical document embeddings)
- **Grounded answers**: numbered `[n]` citations with page numbers, a **relevance gate** that declines out-of-scope questions without calling the LLM, and an optional LLM **grounding check**
- **Measured**: an evaluation harness compares retrieval strategies. The right page is in the top 5 for **98%** of test questions, against **53%** for the original pipeline
- **Streamlit UI** with pipeline toggles, a document filter and a retrieval trace, plus a terminal CLI with the same features

---

## 🏗️ Architecture

```mermaid
flowchart TB
    subgraph OFF["Offline: python src/ingest.py (rebuilt from scratch on every run)"]
        direction LR
        PDF["docs/*.pdf<br/>4 PDFs, 1,256 pages"] --> CLEAN["Load and clean<br/>ligatures, ₹ repair,<br/>header/footer removal"]
        CLEAN --> PAR["Parent chunks<br/>~2,000 chars, page-aligned"]
        PAR --> CHI["Child chunks<br/>~400 chars + contextual header"]
        CHI --> EMB["Embed children<br/>bge-base-en-v1.5, fp16"]
    end

    subgraph IDX["Index: vectorstore/"]
        direction LR
        VEC[("Chroma<br/>11,610 child vectors")]
        BMC[("children.jsonl<br/>BM25 corpus")]
        PST[("parents.jsonl<br/>2,486 passages")]
    end

    EMB --> VEC
    CHI --> BMC
    PAR --> PST

    subgraph ON["Online: every question (src/pipeline.py, src/retriever.py)"]
        direction TB
        Q["Question + chat history"] --> CON["Condense follow-up<br/>(LLM, only with history)"]
        CON --> EXP["Multi-query, HyDE<br/>(optional, LLM)"]
        EXP --> DEN["Dense search<br/>top 25 per query"]
        EXP --> SPA["BM25 search<br/>top 25 per query"]
        DEN --> RRF["Reciprocal Rank Fusion<br/>30 candidates"]
        SPA --> RRF
        RRF --> RER["Cross-encoder rerank<br/>ms-marco-MiniLM-L-6-v2"]
        RER --> GATE{"Best relevance<br/>≥ 0.02?"}
        GATE -- no --> DEC["Decline without an LLM call"]
        GATE -- yes --> S2B["Small-to-big<br/>top 5 parent passages"]
        S2B --> GEN["Qwen 2.5 7B via Ollama<br/>answer with [n] citations, streamed"]
        GEN --> CHK["Citation check,<br/>optional grounding verdict"]
        CHK --> OUT["Streamlit / CLI<br/>answer, sources, trace"]
    end

    VEC -. nearest neighbours .-> DEN
    BMC -. keyword scores .-> SPA
    PST -. parent lookup .-> S2B
```

| Stage | What it does | Where |
|---|---|---|
| Cleaning | NFKC (ligatures), compound hyphens kept, ₹ restored where the PDF font turned it into `` ` ``, `H` or `J`, repeated headers/footers and page numbers stripped | `ingest.py` |
| Parent / child chunks | Pages split into ~2,000-char parents (LLM context), each split into ~400-char children (search units) | `ingest.py` |
| Contextual header | Each child is indexed as *document title + page heading + text*, so "SBI" or "Schedule 5" matches the right chunks | `ingest.py` |
| Dense search | `bge-base-en-v1.5` embeddings (with BGE's query instruction) in Chroma, cosine | `retriever.py` |
| Sparse search | BM25 with a finance-aware tokenizer that keeps `cet1`, `12.5`, `fy25` | `retriever.py` |
| Fusion | Reciprocal Rank Fusion of every ranked list (dense, BM25, HyDE, each query variant) | `retriever.py` |
| Reranking | Cross-encoder scores the top 30 (question, chunk) pairs jointly, as 0–1 relevance | `retriever.py` |
| Relevance gate | Best relevance below 0.02 declines immediately, with no LLM call | `pipeline.py` |
| Small-to-big | The best children are mapped to their distinct parent passages (top 5) | `retriever.py` |
| Query understanding | Follow-ups rewritten to standalone questions; optional multi-query and HyDE | `pipeline.py` |
| Generation | Numbered passages, strict grounding rules, `[n]` citations, streamed | `pipeline.py`, `prompts.py` |
| Verification | Citations parsed and checked; optional LLM verdict SUPPORTED / PARTIAL / UNSUPPORTED | `pipeline.py` |

---

## 📊 Evaluation

`src/evaluate.py` builds a synthetic test set (an LLM writes one question per sampled
passage: 60 questions, 15 per document, one per page) and checks whether each strategy
returns a passage from that page. Full report: [eval/results.md](eval/results.md).

| Strategy | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
|---|---:|---:|---:|---:|
| Original pipeline (MiniLM, 500-char chunks, k=6) | 42% | 42% | 53% | 0.440 |
| Original pipeline, duplicates removed | 42% | 55% | 63% | 0.500 |
| Dense only (BGE, parent/child) | 68% | 83% | 88% | 0.760 |
| BM25 only | 70% | 88% | 90% | 0.787 |
| Hybrid (RRF) | 73% | 92% | 95% | 0.821 |
| Dense + rerank | 63% | 90% | 97% | 0.781 |
| **Hybrid + rerank (default)** | 65% | **95%** | **98%** | 0.797 |

- **The original index stored every chunk 4 times** (34,272 vectors for 8,568 chunks), because each run of the old `ingest.py` appended to the collection. Its top 6 held only 2 distinct chunks on average. `ingest.py` now rebuilds the index from scratch.
- **The two "original pipeline" rows** come from rebuilding the first version's index, so `evaluate.py` does not reproduce them. A second rebuild with exact vector search gave 55% Hit@5 instead of 53%, a difference of one question.
- **Reranking trades some Hit@1 for recall.** Annual reports repeat figures on several pages (highlights, management discussion, notes), and only the source page counts as correct. In 6 of the 10 cases where reranking changed the top passage, the new top page also answers the question.
- **Relevance gate:** it declined 0 of the 60 answerable questions and 8 of 8 unrelated ones. Near-domain questions about things the documents don't cover (for example another bank's profit) pass the gate. The prompt's refusal rule handles them, and Qwen 2.5 declined that case in testing.
- **Caveats:** generated questions reuse wording from their passage, which favours keyword search. Treat the numbers as a comparison between strategies, not absolute accuracy.

---

## 🗂️ Project Structure

```
rag-finance-assistant/
│
├── docs/                   ← Your PDF documents (not in the repo)
├── vectorstore/            ← Generated index: chroma/, children.jsonl, parents.jsonl, manifest.json
├── eval/
│   ├── testset.json        ← Synthetic evaluation questions
│   └── results.md          ← Latest evaluation report (+ results.json)
├── src/
│   ├── config.py           ← All settings (overridable with RAG_* environment variables)
│   ├── ingest.py           ← PDF cleaning, parent/child chunking, embedding, index build
│   ├── retriever.py        ← Hybrid search, RRF, reranking, small-to-big
│   ├── pipeline.py         ← Query rewriting, relevance gate, cited generation, grounding check
│   ├── prompts.py          ← Prompt templates
│   ├── app.py              ← Streamlit chat UI
│   ├── rag_chain.py        ← Terminal chat / CLI
│   └── evaluate.py         ← Retrieval evaluation harness
├── tests/test_core.py      ← Unit tests for the pure logic
├── screenshots/            ← UI screenshots
├── requirements.txt
└── README.md
```

---

## 🛠️ Setup & Installation

### Prerequisites
- [Ollama](https://ollama.com/download) installed and running, with Qwen 2.5 7B pulled:
```bash
ollama pull qwen2.5:7b-instruct-q4_K_M
```
- Python 3.12 (PyTorch + CUDA support)
- NVIDIA GPU with CUDA 12.1+ recommended (CPU works, but ingestion is slower)

### Install Dependencies
```bash
pip install -r requirements.txt

# Install PyTorch with CUDA support separately
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### Build the Index
The PDFs are not included in this repo. Create a `docs/` folder and put your PDF files in it. The
evaluation used these four, saved under these names (titles come from `DOC_TITLES` in `src/config.py`):

| File | Document |
|---|---|
| `Annual_Report_FY2025_sbi.pdf` | State Bank of India Annual Report 2024-25 |
| `Axis_Bank_IR_24-25.pdf` | Axis Bank Integrated Annual Report 2024-25 |
| `MSME-ANNUAL-REPORT-2024-25-ENGLISH.pdf` | Ministry of MSME Annual Report 2024-25 |
| `bcbs189.pdf` | Basel III framework (BCBS 189) |

Then build the index:
```bash
python src/ingest.py
```
This takes about 3–4 minutes on an RTX 2070 Super. Re-run it whenever the documents change. It replaces the previous index, including one built by older versions of this project.

---

## 💬 Usage

### Streamlit app
```bash
python -m streamlit run src/app.py
```
Open `http://localhost:8501`. The sidebar lets you restrict the search to specific
documents and switch each pipeline stage on or off. Under every answer you get a
confidence badge, the cited sources with page numbers, and a retrieval trace showing
timings, query variants and the reranked candidates.

![Sources behind an answer, with page numbers](screenshots/sources.png)

### Terminal
```bash
python src/rag_chain.py                                   # interactive chat, follow-ups work
python src/rag_chain.py -q "What is the countercyclical capital buffer?"
python src/rag_chain.py --demo                            # three Basel III sample questions
python src/rag_chain.py --multi-query --hyde --verify --trace -q "..."
python src/rag_chain.py --doc bcbs189.pdf -q "..."        # search one document only
```

### Evaluation and tests
```bash
python src/evaluate.py generate --n 60    # new synthetic test set (uses the LLM)
python src/evaluate.py run                # compare retrieval strategies, write eval/results.md
python src/evaluate.py run --with-llm     # also measure multi-query and HyDE (slower)

pip install pytest
python -m pytest                          # unit tests, no models or Ollama needed
```

---

## ⚙️ Configuration

Every setting lives in `src/config.py` and can be overridden with an environment variable:

| Variable | Default | Meaning |
|---|---|---|
| `RAG_LLM_MODEL` | `qwen2.5:7b-instruct-q4_K_M` | Any Ollama model, e.g. `mistral` |
| `RAG_EMBED_MODEL` | `BAAI/bge-base-en-v1.5` | Embedding model (changing it requires re-running ingest) |
| `RAG_RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder, e.g. `BAAI/bge-reranker-base` |
| `RAG_TOP_K` | `5` | Parent passages given to the LLM |
| `RAG_MIN_RELEVANCE` | `0.02` | Relevance gate threshold (0–1) |
| `RAG_LLM_NUM_CTX` | `8192` | Ollama context window, fixed for all calls |
| `RAG_DEVICE` | `auto` | `cuda` or `cpu` for embeddings and reranker |
| `RAG_INDEX_DIR`, `RAG_DOCS_DIR` | `vectorstore/`, `docs/` | Paths |

---

## 📦 Tech Stack

| Tool | Purpose |
|---|---|
| Qwen 2.5 7B (Ollama) | Local LLM for answers, query rewriting and grounding checks |
| LangChain | Loaders, splitters, vector store and LLM integrations |
| ChromaDB | Persistent vector store (cosine HNSW) |
| bge-base-en-v1.5 | Sentence embeddings (GPU, fp16) |
| rank-bm25 | BM25 keyword search |
| ms-marco-MiniLM-L-6-v2 | Cross-encoder reranker |
| Streamlit | Interactive chat UI |
| PyPDF | PDF loading & parsing |

---

## 💡 Key Design Decisions

**Why hybrid search?**
Financial questions mix concepts ("capital adequacy") with exact tokens ("CET1", "Schedule 5",
"FY2024-25"). Dense vectors capture meaning, BM25 catches exact terms, and each misses what the
other finds. Together they reach 95% Hit@5 against 88–90% for either alone. Reciprocal Rank
Fusion combines them using ranks only, so BM25 and cosine scores never need calibrating
against each other.

**Why a cross-encoder reranker?**
Bi-encoders embed the question and the chunk separately. A cross-encoder reads them together and
judges relevance far more precisely, which lifts Hit@5 to 98%. Scoring 30 candidates takes about
50 ms on the GPU. Its 0–1 scores also drive the relevance gate and the confidence badge. The small
MiniLM model fits on an 8 GB GPU alongside the LLM; set `RAG_RERANK_MODEL` to try larger ones.

**Why small-to-big (parent/child) chunks?**
Small chunks match questions precisely but give the LLM too little context. Large chunks give
context but blur retrieval. Searching ~400-char children and answering from their ~2,000-char
parents gets both. Parents never cross a page boundary, so every citation points to one page.

**Why contextual headers and cleaning?**
A chunk from the middle of a table has no idea which bank or section it belongs to. Prefixing the
document title and page heading fixes that for BM25, embeddings and the reranker alike. Cleaning
matters for numbers: the SBI and Axis Bank PDFs encode ₹ through a custom font that extracts as
`H`, `J` or a backtick, so "₹610.77 Crore" arrived as "H610.77 Crore" before the repair step.

**Why condense follow-up questions?**
Without it, "What about Axis Bank?" retrieves nothing useful. The LLM rewrites follow-ups into
standalone questions, and the UI shows what was actually searched. Small models tend to merge the
previous topic into unrelated questions, so the prompt lets them answer `STANDALONE` instead of
asking them to repeat the question unchanged.

**Reducing hallucination:**
Four layers, which lower the risk but can't remove it. The relevance gate declines questions that match nothing, before any LLM call. The
prompt allows only passage content and requires a refusal sentence when the answer is missing.
Every claim must carry a `[n]` citation, and answers without citations are flagged in the UI. The
optional grounding check asks the LLM to verify the answer against the passages.

**Why Qwen 2.5 7B instead of Mistral 7B?**
The first version used Mistral. Asked how Axis Bank's gross NPA ratio changed, it answered "increased"
although the passage says it fell from 1.43% to 1.28%. On six "how did it change?" questions, each asked
three times, Qwen gave the right direction 18 times out of 18 and Mistral 15 out of 18. This is a small
check, not a benchmark. Either model can still cite a weaker passage than the best one, so check the
sources before relying on a figure.

**Why local LLM over OpenAI API?**
Zero inference cost and full data privacy, which matter for financial documents that may contain
sensitive information. All models (LLM, embeddings, reranker) run on one 8 GB consumer GPU.

---

## License

MIT, see [LICENSE](LICENSE). The PDF reports are not part of this repo and belong to their publishers.
