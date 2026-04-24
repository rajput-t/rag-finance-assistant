# 🏦 Finance RAG Assistant — Local LLM + Document Q&A

> A fully local Retrieval-Augmented Generation (RAG) pipeline that answers 
> questions grounded in financial documents using Mistral 7B — no API costs, 
> no internet required at inference time.

---

## 📌 Project Highlights

- Ingested **4 financial PDFs** (1,256 pages) into **8,568 chunks** via LangChain
- Embedded chunks using **all-MiniLM-L6-v2** running on GPU (CUDA)
- Stored and retrieved vectors using **ChromaDB** persistent vector store
- Answered questions using **Mistral 7B** running locally via **Ollama**
- Built interactive chat UI with **Streamlit** — source attribution on every answer
- Zero hallucination design — model explicitly declines out-of-scope questions

---

## 🗂️ Project Structure

```
rag-finance-assistant/
│
├── docs/                   ← Financial PDF documents
├── vectorstore/            ← ChromaDB persistent store (auto-generated)
├── src/
│   ├── ingest.py           ← PDF loading, chunking & embedding
│   ├── rag_chain.py        ← RAG pipeline (terminal version)
│   └── app.py              ← Streamlit chat UI
├── screenshots/
│   ├── chat_ui.png
│   └── sidebar.png
├── requirements.txt
└── README.md
```

---

## 🏗️ Architecture

```
User Question
      ↓
  Retriever (ChromaDB similarity search, k=6)
      ↓
Top 6 relevant chunks from 8,568
      ↓
  Prompt Template (context + question)
      ↓
  Mistral 7B (local, via Ollama)
      ↓
Grounded Answer + Source Attribution
```

---

## 💬 Demo

![Chat UI](screenshots/chat_ui.png)
![Sidebar](screenshots/sidebar.png)

---

## 🛠️ Setup & Installation

### Prerequisites
- [Ollama](https://ollama.com/download) installed and running
- Mistral 7B pulled locally:
```bash
ollama pull mistral
```
- Python 3.12 (PyTorch + CUDA support)
- NVIDIA GPU with CUDA 12.1+ recommended

### Install Dependencies
```bash
pip install -r requirements.txt

# Install PyTorch with CUDA support separately
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### Add Your Documents
Place PDF files in the `docs/` folder.

### Ingest Documents
```bash
cd src
python ingest.py
```

### Launch the App
```bash
cd src
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 📦 Tech Stack

| Tool | Purpose |
|---|---|
| Mistral 7B (Ollama) | Local LLM for answer generation |
| LangChain | RAG pipeline orchestration |
| ChromaDB | Persistent vector store |
| all-MiniLM-L6-v2 | Sentence embeddings (GPU) |
| Streamlit | Interactive chat UI |
| PyPDF | PDF loading & parsing |

---

## 💡 Key Design Decisions

**Why local LLM over OpenAI API?**
Zero inference cost, full data privacy — critical for financial documents which 
may contain sensitive information. Mistral 7B on an RTX 2070 Super delivers 
responses in 15-30 seconds, acceptable for a document Q&A use case.

**Why all-MiniLM-L6-v2 for embeddings?**
Lightweight (~90MB), fast on GPU, and strong semantic retrieval performance. 
Ideal for a corpus of this size (8,568 chunks) without needing a larger model.

**Why k=6 for retrieval?**
Lower k values (k=3-4) missed relevant chunks on complex multi-part questions. 
k=6 improved answer completeness while staying within Mistral's context window.

**Zero hallucination design:**
The prompt explicitly instructs the model to decline questions outside the 
document corpus rather than generating plausible-sounding but incorrect answers — 
critical for a finance domain application.