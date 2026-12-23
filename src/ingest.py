"""Build the search index from the PDFs in docs/.

Usage (from the project root or from src/):
    python src/ingest.py

Steps
  1. Load every PDF page, clean the extracted text and strip running headers
     and footers (page numbers, report titles repeated on every page).
  2. Split each page into PARENT chunks (~2,000 chars): the context the LLM reads.
  3. Split each parent into CHILD chunks (~400 chars): the units search matches.
     Each child is indexed with a contextual header (document title + page heading).
  4. Embed the children into Chroma and write the JSONL docstores used for BM25
     and parent lookup, plus manifest.json describing the build.

The index is rebuilt from scratch on every run, so re-running never
duplicates vectors.
"""

from __future__ import annotations

import config  # first import: applies the Windows import-order guard

import argparse
import json
import re
import shutil
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

# ─────────────────────────────────────────────
# 1. TEXT CLEANING
# ─────────────────────────────────────────────
_LINE_BREAK_HYPHEN = re.compile(r"(\w)-\n(\w)")
_SPACES = re.compile(r"[ \t\N{NO-BREAK SPACE}]+")
_EXTRA_BLANK_LINES = re.compile(r"\n{3,}")
_DIGIT_RUN = re.compile(r"\d+")
_PAGE_NUMBER = re.compile(r"^\(?\d{1,4}\)?$")
_ALPHA_WORD = re.compile(r"[A-Za-z]{3,}")

# Indian reports often typeset the rupee sign with a "Rupee" font whose glyph
# pypdf extracts as a backtick, "H" or "J" (e.g. "H610.77 Crore", "(` in crores)").
_RUPEE = "\N{INDIAN RUPEE SIGN}"
_AMOUNT_UNIT = r"(?i:lakhs?|lacs?|crores?|trillions?|billions?|millions?|thousands?|cr|bn|mn|each|per)\b"
_RUPEE_BACKTICK = re.compile(r"`(?=\s?(?:\d|(?i:in)\b))")
_RUPEE_LETTER_AMOUNT = re.compile(r"(?<![A-Za-z0-9])[HJ](?=\s?\d[\d,]*(?:\.\d+)?\s*" + _AMOUNT_UNIT + ")")
_RUPEE_LETTER_HEADER = re.compile(
    r"\([HJ](?=\s*(?i:in)\s+(?i:crores?|lakhs?|lacs?|thousands?|millions?|billions?|000)\b)"
)


def normalize_rupee(text: str) -> str:
    """Restore the rupee sign where the PDF font turned it into `, H or J.

    Letters are only converted in front of an amount followed by a unit
    ("H610.77 Crore", "J3,812 crores", "H1 each"), so half-years like
    "H1 FY25" stay untouched.
    """
    text = _RUPEE_BACKTICK.sub(_RUPEE, text)
    text = _RUPEE_LETTER_AMOUNT.sub(_RUPEE, text)
    return _RUPEE_LETTER_HEADER.sub("(" + _RUPEE, text)


def clean_text(text: str) -> str:
    """Normalise pypdf output: ligatures, tab-separated words, line-break hyphens, rupee signs."""
    text = unicodedata.normalize("NFKC", text).replace("\N{SOFT HYPHEN}", "")
    # Keep the hyphen: in these reports most breaks are compounds ("non-\nperforming").
    text = _LINE_BREAK_HYPHEN.sub(r"\1-\2", text)
    text = normalize_rupee(text)
    lines = [_SPACES.sub(" ", line).strip() for line in text.split("\n")]
    return _EXTRA_BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()


def _edge_indices(lines: list[str], n: int = 2) -> list[int]:
    """Indices of the first and last n non-empty lines (where headers/footers live).

    Short pages only contribute their first and last line, so their body text is
    never mistaken for a running header.
    """
    filled = [i for i, line in enumerate(lines) if line]
    if len(filled) <= 2 * n:
        n = 1
    return filled if len(filled) <= 2 * n else filled[:n] + filled[-n:]


def _signature(line: str) -> str:
    return _DIGIT_RUN.sub("#", line.lower())


def find_boilerplate(pages: list[str], min_share: float = 0.10, min_pages: int = 5) -> set[str]:
    """Signatures of lines that recur at the top or bottom of many pages of one PDF.

    Digits are masked so "18 Basel III ..." and "19 Basel III ..." match. Lines
    with more than two digit groups are never treated as boilerplate, which keeps
    repeated table rows such as totals.
    """
    counts: Counter[str] = Counter()
    for text in pages:
        lines = text.split("\n")
        counts.update({_signature(lines[i]) for i in _edge_indices(lines)})
    threshold = max(min_pages, int(min_share * len(pages)))
    return {sig for sig, count in counts.items() if count >= threshold and sig.count("#") <= 2}


def strip_boilerplate(text: str, boilerplate: set[str]) -> str:
    """Remove running headers/footers and bare page numbers from the page edges."""
    lines = text.split("\n")
    drop = {
        i for i in _edge_indices(lines)
        if _signature(lines[i]) in boilerplate or _PAGE_NUMBER.match(lines[i])
    }
    return "\n".join(line for i, line in enumerate(lines) if i not in drop).strip()


def page_heading(text: str) -> str:
    """Best-effort section title: the first short, title-like line of the page."""
    for line in [line for line in text.split("\n") if line][:3]:
        words = _ALPHA_WORD.findall(line)
        if len(words) < 2 or len(line.split()) > 12 or len(line) > 90:
            continue
        if line.endswith((".", ",", ";", ":")):
            continue
        capitalised = sum(word[0].isupper() for word in words) / len(words)
        letters = sum(ch.isalpha() for ch in line) / max(1, len(line.replace(" ", "")))
        if capitalised >= 0.6 and letters >= 0.6:
            return line
    return ""


def doc_title(path: Path, pdf_title: str | None) -> str:
    if path.name in config.DOC_TITLES:
        return config.DOC_TITLES[path.name]
    if pdf_title and len(pdf_title.strip()) > 3:
        return pdf_title.strip()
    return re.sub(r"[_\-]+", " ", path.stem).strip()


# ─────────────────────────────────────────────
# 2. LOAD PDFs
# ─────────────────────────────────────────────
def load_pages(docs_dir: Path) -> tuple[list[dict], list[dict]]:
    """Return (cleaned pages, per-document summary) for every PDF in docs_dir."""
    from langchain_community.document_loaders import PyPDFLoader

    pdfs = sorted(p for p in docs_dir.glob("*") if p.suffix.lower() == ".pdf")
    if not pdfs:
        raise SystemExit(f"No PDF files found in {docs_dir}")

    pages: list[dict] = []
    documents: list[dict] = []
    for path in pdfs:
        start = time.perf_counter()
        raw = PyPDFLoader(str(path)).load()
        title = doc_title(path, raw[0].metadata.get("title") if raw else None)
        texts = [clean_text(d.page_content) for d in raw]
        boilerplate = find_boilerplate(texts)
        kept = 0
        for d, text in zip(raw, texts):
            text = strip_boilerplate(text, boilerplate)
            if len(text) < config.MIN_PAGE_CHARS:
                continue
            pages.append({
                "source": path.name,
                "doc_title": title,
                "page": int(d.metadata.get("page", 0)) + 1,  # 1-based, as PDF viewers show
                "heading": page_heading(text),
                "text": text,
            })
            kept += 1
        documents.append({"source": path.name, "title": title, "pages": len(raw), "indexed_pages": kept})
        print(f"   ✅ {path.name}: {len(raw)} pages ({kept} with text), "
              f"{len(boilerplate)} header/footer patterns removed [{time.perf_counter() - start:.1f}s]")
    return pages, documents


# ─────────────────────────────────────────────
# 3. PARENT / CHILD CHUNKING
# ─────────────────────────────────────────────
def build_chunks(pages: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split pages into parents (LLM context) and children (search units)."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    separators = ["\n\n", "\n", ". ", "; ", ", ", " ", ""]
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.PARENT_CHUNK_SIZE, chunk_overlap=config.PARENT_CHUNK_OVERLAP,
        separators=separators, keep_separator="end",
    )
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHILD_CHUNK_SIZE, chunk_overlap=config.CHILD_CHUNK_OVERLAP,
        separators=separators, keep_separator="end",
    )

    parents: list[dict] = []
    children: list[dict] = []
    for page in pages:
        meta = {k: page[k] for k in ("source", "doc_title", "page", "heading")}
        header = page["doc_title"] + (f" - {page['heading']}" if page["heading"] else "")
        for parent_text in parent_splitter.split_text(page["text"]):
            parent = {"id": f"p{len(parents):05d}", "text": parent_text, **meta, "child_ids": []}
            for child_text in child_splitter.split_text(parent_text):
                child_id = f"c{len(children):06d}"
                children.append({
                    "id": child_id,
                    "parent_id": parent["id"],
                    "text": child_text,
                    # Contextual header: what gets embedded, BM25-indexed and reranked.
                    "search_text": f"{header}\n{child_text}",
                    **meta,
                })
                parent["child_ids"].append(child_id)
            parents.append(parent)
    return parents, children


# ─────────────────────────────────────────────
# 4. PERSIST
# ─────────────────────────────────────────────
def reset_index_dir(index_dir: Path) -> None:
    """Delete a previous index (any layout) so a rebuild never duplicates vectors."""
    if index_dir.exists():
        markers = ("manifest.json", "chroma", "chroma.sqlite3")
        if any(index_dir.iterdir()) and not any((index_dir / m).exists() for m in markers):
            raise SystemExit(f"Refusing to delete {index_dir}: it does not look like a search index.")
        try:
            shutil.rmtree(index_dir)
        except PermissionError as exc:
            raise SystemExit(
                f"Could not delete the old index ({exc}).\n"
                "Close the running Streamlit app (it keeps the index open) and run ingest again."
            ) from exc
    index_dir.mkdir(parents=True)


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_vector_index(children: list[dict], embeddings, batch_size: int = 512) -> None:
    from langchain_chroma import Chroma
    from langchain_core.documents import Document

    store = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(config.CHROMA_DIR),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )
    start = time.perf_counter()
    for i in range(0, len(children), batch_size):
        batch = children[i:i + batch_size]
        store.add_documents(
            [
                Document(
                    page_content=c["search_text"],
                    metadata={"source": c["source"], "page": c["page"], "parent_id": c["parent_id"]},
                    id=c["id"],
                )
                for c in batch
            ],
            ids=[c["id"] for c in batch],
        )
        done = i + len(batch)
        rate = done / (time.perf_counter() - start)
        print(f"\r   embedded {done:,}/{len(children):,} chunks ({rate:.0f}/s)", end="", flush=True)
    print()


def main() -> None:
    config.utf8_console()
    parser = argparse.ArgumentParser(description="Build the hybrid search index from docs/*.pdf")
    parser.add_argument("--skip-test", action="store_true", help="skip the retrieval smoke test")
    args = parser.parse_args()
    started = time.perf_counter()

    print(f"📄 Loading PDFs from {config.DOCS_DIR}")
    pages, documents = load_pages(config.DOCS_DIR)
    print(f"   {len(pages):,} pages with text")

    print("\n✂️  Chunking: parents (LLM context) → children (search units)")
    parents, children = build_chunks(pages)
    for doc in documents:
        doc["parents"] = sum(p["source"] == doc["source"] for p in parents)
        doc["children"] = sum(c["source"] == doc["source"] for c in children)
    print(f"   {len(parents):,} parents (avg {sum(len(p['text']) for p in parents) // len(parents)} chars), "
          f"{len(children):,} children (avg {sum(len(c['text']) for c in children) // len(children)} chars)")
    sample = children[min(10, len(children) - 1)]
    print(f"\n🔍 Sample child chunk (as indexed):\n{'-' * 40}\n{sample['search_text']}\n{'-' * 40}")

    print(f"\n💾 Rebuilding index in {config.INDEX_DIR}")
    reset_index_dir(config.INDEX_DIR)
    write_jsonl(config.PARENTS_PATH, parents)
    write_jsonl(config.CHILDREN_PATH, children)

    from retriever import load_embeddings

    device = config.resolve_device()
    print(f"\n🧠 Embedding children with {config.EMBED_MODEL} on {device}")
    embeddings = load_embeddings(device)
    build_vector_index(children, embeddings)

    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "embed_model": config.EMBED_MODEL,
        "embed_query_instruction": config.EMBED_QUERY_INSTRUCTION,
        "chunking": {
            "parent_size": config.PARENT_CHUNK_SIZE, "parent_overlap": config.PARENT_CHUNK_OVERLAP,
            "child_size": config.CHILD_CHUNK_SIZE, "child_overlap": config.CHILD_CHUNK_OVERLAP,
        },
        "counts": {"pages": len(pages), "parents": len(parents), "children": len(children)},
        "documents": documents,
    }
    config.MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"   ✅ Index ready: {len(children):,} vectors + BM25 corpus + {len(parents):,} parents")

    if not args.skip_test:
        from retriever import HybridRetriever

        query = "What are the minimum capital requirements for banks under Basel III?"
        print(f"\n🔎 Smoke test (hybrid + rerank): {query!r}")
        result = HybridRetriever(embeddings=embeddings).retrieve(query)
        for i, passage in enumerate(result.passages[:3], 1):
            p = passage.parent
            print(f"  [{i}] {p.doc_title} | page {p.page} | relevance {passage.score:.2f}")
            print(f"       {passage.evidence[0].text[:150].replace(chr(10), ' ')}...")

    print(f"\n✅ Ingestion complete in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
