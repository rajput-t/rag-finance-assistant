"""Hybrid retrieval for the Finance RAG Assistant.

    query ─┬─ dense search  (BGE embeddings in Chroma) ──┐
           ├─ sparse search (BM25 keyword index) ────────┤
           └─ HyDE search   (embedding of a draft answer)┴─ Reciprocal Rank Fusion
              ─ cross-encoder rerank ─ parent expansion (small-to-big) ─ passages

Search runs over small *child* chunks for precision; the LLM receives their
larger *parent* chunks for context. Every stage can be switched off through
RetrievalOptions, which is what the UI toggles and evaluate.py use.
"""

from __future__ import annotations

import config  # first import: applies the Windows import-order guard

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np


class IndexUnavailableError(RuntimeError):
    """The search index is missing or was built with different settings."""


# ─────────────────────────────────────────────
# Records
# ─────────────────────────────────────────────
@dataclass(frozen=True)
class Chunk:
    """A child chunk (search unit) or parent chunk (context unit)."""

    id: str
    text: str
    source: str  # PDF file name
    doc_title: str
    page: int  # 1-based page number
    heading: str = ""
    parent_id: str | None = None  # children only
    search_text: str = ""  # children only: contextual header + text


@dataclass
class Candidate:
    """A child chunk competing for a place in the LLM's context."""

    child_id: str
    rrf_score: float = 0.0
    rerank_score: float | None = None  # cross-encoder relevance, 0-1
    channels: set[str] = field(default_factory=set)  # which searches found it

    @property
    def score(self) -> float:
        return self.rerank_score if self.rerank_score is not None else self.rrf_score


@dataclass
class Passage:
    """A parent chunk selected as context, plus the child chunks that matched."""

    parent: Chunk
    score: float
    evidence: list[Chunk]
    channels: set[str]


@dataclass
class RetrievalOptions:
    dense: bool = True
    sparse: bool = True  # BM25; dense + sparse = hybrid search
    rerank: bool = True
    top_k: int = config.TOP_K
    sources: list[str] | None = None  # restrict search to these PDF file names


@dataclass
class RetrievalResult:
    passages: list[Passage]
    candidates: list[Candidate]  # fused pool in final order, for the trace view
    top_relevance: float | None  # best cross-encoder relevance; None without rerank
    timings: dict[str, float]  # seconds per stage


# ─────────────────────────────────────────────
# Pure helpers (unit-tested)
# ─────────────────────────────────────────────
_STOPWORDS = frozenset(
    "a an and are as at be been by can could did do does for from had has have how i in "
    "into is it its me my of on or our over per should so than that the their them then "
    "there these they this those to under us was we were what when where which while who "
    "whom why will with would you your".split()
)
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> list[str]:
    """BM25 tokenizer: lowercase words and numbers (keeps "12.5", "cet1", "fy25"),
    drops stopwords and folds simple plurals ("ratios" -> "ratio")."""
    tokens = []
    for token in _TOKEN.findall(text.lower()):
        if token in _STOPWORDS:
            continue
        if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
            token = token[:-1]
        tokens.append(token)
    return tokens


def reciprocal_rank_fusion(
    ranked_lists: Iterable[tuple[str, list[str]]], k: int = config.RRF_K
) -> list[Candidate]:
    """Fuse ranked id lists from several searches: score(d) = sum 1 / (k + rank_d).

    RRF needs only ranks, so it combines BM25 and cosine scores without having
    to calibrate them against each other.
    """
    fused: dict[str, Candidate] = {}
    for channel, ids in ranked_lists:
        for rank, child_id in enumerate(ids, start=1):
            candidate = fused.setdefault(child_id, Candidate(child_id))
            candidate.rrf_score += 1.0 / (k + rank)
            candidate.channels.add(channel)
    return sorted(fused.values(), key=lambda c: c.rrf_score, reverse=True)


def group_by_parent(
    candidates: list[Candidate], parent_of: dict[str, str], top_k: int
) -> list[tuple[str, list[Candidate]]]:
    """Walk candidates best-first and keep the first top_k distinct parents."""
    groups: dict[str, list[Candidate]] = {}
    for candidate in candidates:
        parent_id = parent_of[candidate.child_id]
        if parent_id in groups:
            groups[parent_id].append(candidate)
        elif len(groups) < top_k:
            groups[parent_id] = [candidate]
    return list(groups.items())


# ─────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────
def load_embeddings(device: str | None = None):
    """BGE embeddings; queries get the instruction prefix, passages don't."""
    from langchain_huggingface import HuggingFaceEmbeddings

    query_kwargs: dict = {"normalize_embeddings": True}
    if config.EMBED_QUERY_INSTRUCTION:
        query_kwargs["prompt"] = config.EMBED_QUERY_INSTRUCTION
    device = device or config.resolve_device()
    model_kwargs: dict = {"device": device}
    if device.startswith("cuda"):
        import torch

        # Half precision doubles embedding throughput on GPU at no measurable quality cost.
        model_kwargs["model_kwargs"] = {"dtype": torch.float16}
    return HuggingFaceEmbeddings(
        model_name=config.EMBED_MODEL,
        model_kwargs=model_kwargs,
        encode_kwargs={"normalize_embeddings": True, "batch_size": 64},
        query_encode_kwargs=query_kwargs,
    )


def load_reranker(device: str | None = None):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(config.RERANK_MODEL, device=device or config.resolve_device(), max_length=512)


def _read_chunks(path: Path) -> list[Chunk]:
    fields = Chunk.__dataclass_fields__
    with path.open(encoding="utf-8") as f:
        return [Chunk(**{k: v for k, v in json.loads(line).items() if k in fields}) for line in f]


def load_manifest() -> dict:
    if not config.MANIFEST_PATH.exists():
        legacy = (config.INDEX_DIR / "chroma.sqlite3").exists()
        reason = ("The index in vectorstore/ was built by an older version of ingest.py."
                  if legacy else f"No search index found in {config.INDEX_DIR}.")
        raise IndexUnavailableError(f"{reason} Build it with:  python src/ingest.py")
    manifest = json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("embed_model") != config.EMBED_MODEL:
        raise IndexUnavailableError(
            f"The index was built with {manifest.get('embed_model')}, but the configured "
            f"embedding model is {config.EMBED_MODEL}. Rebuild it with:  python src/ingest.py"
        )
    return manifest


# ─────────────────────────────────────────────
# Retriever
# ─────────────────────────────────────────────
class HybridRetriever:
    def __init__(self, *, embeddings=None, device: str | None = None, use_reranker: bool = True):
        from langchain_chroma import Chroma
        from rank_bm25 import BM25Okapi

        self.manifest = load_manifest()
        self.device = device or config.resolve_device()

        self.children = {c.id: c for c in _read_chunks(config.CHILDREN_PATH)}
        self.parents = {p.id: p for p in _read_chunks(config.PARENTS_PATH)}
        self.parent_of = {c.id: c.parent_id for c in self.children.values()}
        self._ids = list(self.children)
        self._id_sources = np.array([self.children[i].source for i in self._ids])
        self.bm25 = BM25Okapi([tokenize(self.children[i].search_text) for i in self._ids])

        self.embeddings = embeddings or load_embeddings(self.device)
        self.store = Chroma(
            collection_name=config.COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=str(config.CHROMA_DIR),
            create_collection_if_not_exists=False,
        )
        self.reranker = load_reranker(self.device) if use_reranker else None

    @property
    def documents(self) -> list[dict]:
        """Per-PDF summary from the manifest: source, title, pages, parents, children."""
        return self.manifest["documents"]

    # ---- individual searches: child ids, best first ----
    def dense_search(self, vector: list[float], k: int, sources: list[str] | None = None) -> list[str]:
        where = {"source": {"$in": list(sources)}} if sources else None
        hits = self.store.similarity_search_by_vector_with_relevance_scores(vector, k=k, filter=where)
        return [doc.id for doc, _distance in hits]

    def sparse_search(self, query: str, k: int, sources: list[str] | None = None) -> list[str]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        if sources:
            scores = np.where(np.isin(self._id_sources, list(sources)), scores, 0.0)
        top = np.argsort(scores)[::-1][:k]
        return [self._ids[i] for i in top if scores[i] > 0]

    def rerank(self, query: str, candidates: list[Candidate]) -> None:
        """Score (query, chunk) pairs jointly with the cross-encoder; sorts in place."""
        import torch

        pairs = [(query, self.children[c.child_id].search_text) for c in candidates]
        scores = self.reranker.predict(
            pairs, batch_size=32, activation_fn=torch.nn.Sigmoid(), show_progress_bar=False
        )
        for candidate, score in zip(candidates, scores):
            candidate.rerank_score = float(score)
        candidates.sort(key=lambda c: c.rerank_score, reverse=True)

    def retrieve(
        self,
        question: str,
        options: RetrievalOptions | None = None,
        *,
        extra_queries: Iterable[str] = (),
        hyde_passages: Iterable[str] = (),
    ) -> RetrievalResult:
        """Run the configured searches, fuse, rerank and expand to parent passages.

        extra_queries come from multi-query expansion; hyde_passages are draft
        answers that are embedded as documents (HyDE). Reranking always scores
        against the original question.
        """
        opts = options or RetrievalOptions()
        if not (opts.dense or opts.sparse):
            raise ValueError("Enable dense and/or sparse search.")
        queries = [question, *(q for q in extra_queries if q.strip())]
        ranked: list[tuple[str, list[str]]] = []
        timings: dict[str, float] = {}

        if opts.dense:
            start = time.perf_counter()
            for q in queries:
                ranked.append(("dense", self.dense_search(self.embeddings.embed_query(q), config.DENSE_K, opts.sources)))
            for passage in hyde_passages:
                if passage.strip():
                    vector = self.embeddings.embed_documents([passage])[0]
                    ranked.append(("hyde", self.dense_search(vector, config.DENSE_K, opts.sources)))
            timings["dense"] = time.perf_counter() - start
        if opts.sparse:
            start = time.perf_counter()
            for q in queries:
                ranked.append(("bm25", self.sparse_search(q, config.SPARSE_K, opts.sources)))
            timings["bm25"] = time.perf_counter() - start

        pool = reciprocal_rank_fusion(ranked)[: config.RERANK_POOL]
        top_relevance = None
        if opts.rerank and self.reranker is not None and pool:
            start = time.perf_counter()
            self.rerank(question, pool)
            timings["rerank"] = time.perf_counter() - start
            top_relevance = pool[0].rerank_score

        passages = [
            Passage(
                parent=self.parents[parent_id],
                score=group[0].score,
                evidence=[self.children[c.child_id] for c in group],
                channels=set().union(*(c.channels for c in group)),
            )
            for parent_id, group in group_by_parent(pool, self.parent_of, opts.top_k)
        ]
        return RetrievalResult(passages, pool, top_relevance, timings)
