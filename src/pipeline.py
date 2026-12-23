"""RAG pipeline: query understanding -> hybrid retrieval -> grounded, cited answer.

    question + chat history
      1. condense a follow-up into a standalone question     (LLM, only with history)
      2. optional multi-query expansion and HyDE draft        (LLM)
      3. HybridRetriever: dense + BM25 -> RRF -> rerank -> parent passages
      4. relevance gate: decline without calling the LLM when nothing relevant was found
      5. the LLM answers from numbered passages with [n] citations (streamed)
      6. optional grounding check of the answer against the passages (LLM)

prepare() / stream_answer() / finalize() are separate so a UI can show
progress, stream tokens and then render sources. ask() runs all three.
"""

from __future__ import annotations

import config  # first import: applies the Windows import-order guard

import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Iterator, Sequence

import prompts
from retriever import HybridRetriever, Passage, RetrievalOptions, RetrievalResult


class LLMUnavailableError(RuntimeError):
    """Ollama is not reachable or the model is not available."""


@dataclass
class RAGOptions:
    hybrid: bool = True  # add BM25 to dense search
    rerank: bool = True  # cross-encoder reranking (+ relevance gate)
    multi_query: bool = False  # +1 LLM call: alternative phrasings of the question
    hyde: bool = False  # +1 LLM call: search with a hypothetical answer
    verify: bool = False  # +1 LLM call: check the answer against the passages
    top_k: int = config.TOP_K
    sources: list[str] | None = None  # restrict search to these PDF file names

    def retrieval(self) -> RetrievalOptions:
        return RetrievalOptions(
            dense=True, sparse=self.hybrid, rerank=self.rerank, top_k=self.top_k, sources=self.sources
        )


@dataclass
class PreparedQuery:
    """Everything decided before generation: the search query, passages and gate."""

    question: str
    standalone_question: str
    options: RAGOptions
    retrieval: RetrievalResult
    confidence: str  # high | medium | low | unknown
    refuse: bool  # True: answer with the refusal, skip the LLM
    query_variants: list[str] = field(default_factory=list)
    hyde_passage: str = ""
    candidate_rows: list[dict] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def passages(self) -> list[Passage]:
        return self.retrieval.passages


@dataclass
class RAGResponse:
    prepared: PreparedQuery
    answer: str
    cited: list[int]  # passage numbers the answer cites
    invalid_citations: list[int]  # cited numbers that match no passage
    refused: bool
    grounding: tuple[str, str] | None = None  # (verdict, reason)

    def to_dict(self) -> dict:
        """JSON-friendly view used by the UI, the CLI and evaluation logs."""
        p = self.prepared
        top = p.retrieval.top_relevance
        return {
            "question": p.question,
            "standalone_question": p.standalone_question,
            "answer": self.answer,
            "refused": self.refused,
            # "gate": nothing relevant was retrieved, so the LLM was never called.
            # "model": passages were retrieved but the LLM found no answer in them.
            "refusal_reason": ("gate" if p.refuse else "model") if self.refused else None,
            "confidence": p.confidence,
            "top_relevance": None if top is None else round(top, 4),
            "score_kind": "relevance" if p.options.rerank else "rrf",
            "cited": self.cited,
            "invalid_citations": self.invalid_citations,
            "grounding": list(self.grounding) if self.grounding else None,
            "sources": [
                {
                    "n": n,
                    "doc_title": passage.parent.doc_title,
                    "source": passage.parent.source,
                    "page": passage.parent.page,
                    "heading": passage.parent.heading,
                    "score": round(passage.score, 4),
                    "channels": sorted(passage.channels),
                    "cited": n in self.cited,
                    "evidence": passage.evidence[0].text,
                }
                for n, passage in enumerate(p.passages, start=1)
            ],
            "query_variants": p.query_variants,
            "hyde_passage": p.hyde_passage,
            "candidates": p.candidate_rows,
            "timings": {k: round(v, 3) for k, v in p.timings.items()},
        }


# ─────────────────────────────────────────────
# Pure helpers (unit-tested)
# ─────────────────────────────────────────────
_CITATION = re.compile(r"\[(\d+(?:\s*[-,]\s*\d+)*)\]")
_LIST_PREFIX = re.compile(r"^\s*(?:[-*\N{BULLET}]+|\d+[.)]|(?i:query)\s*\d*\s*:)\s*")
_ANSWER_LABEL = re.compile(r"^(?i:(?:standalone|rewritten)?\s*question)\s*:\s*")
# Asides small models append to a rewrite, e.g. "(This question is not related to ...)".
_ASIDE = re.compile(
    r"\s*\([^()]*\b(?:question|conversation|previous|context|related|standalone|unchanged)\b[^()]*\)",
    re.IGNORECASE,
)


def extract_citations(answer: str, n_passages: int) -> tuple[list[int], list[int]]:
    """Return (valid cited passage numbers, out-of-range numbers), in order of appearance.

    Understands [1], [1][3], [1, 3] and [2-4].
    """
    cited: list[int] = []
    invalid: list[int] = []
    for match in _CITATION.finditer(answer):
        for part in match.group(1).split(","):
            bounds = [int(x) for x in part.split("-") if x.strip()]
            numbers = range(min(bounds), max(bounds) + 1) if len(bounds) == 2 else bounds
            for n in list(numbers)[:20]:
                target = cited if 1 <= n <= n_passages else invalid
                if n not in target:
                    target.append(n)
    return cited, invalid


def is_refusal(answer: str) -> bool:
    if answer.strip().startswith(prompts.REFUSAL):
        return True  # some models add citations after the refusal sentence
    text = answer.lower()
    return "enough information" in text and not _CITATION.search(answer)


def parse_query_variants(text: str, original: str, n: int) -> list[str]:
    """One query per line; drops numbering, preambles and duplicates of the original."""
    seen = {original.strip().lower()}
    variants: list[str] = []
    for line in text.splitlines():
        query = _LIST_PREFIX.sub("", line).strip().strip("\"'").strip()
        if len(query) < 8 or query.endswith(":") or query.lower() in seen:
            continue
        seen.add(query.lower())
        variants.append(query)
        if len(variants) == n:
            break
    return variants


def clean_condensed(text: str, fallback: str) -> str:
    """The rewritten question, or the original (fallback) when the model replied STANDALONE.

    Takes the first non-empty line and removes labels, quotes and trailing asides.
    """
    if re.match(rf"^\W*{prompts.STANDALONE}\b", text.strip()):  # all caps on purpose:
        return fallback  # "SBI's standalone net profit" is a real rewrite
    for line in text.splitlines():
        line = _ANSWER_LABEL.sub("", line.strip()).strip().strip("\"'").strip()
        line = _ASIDE.sub("", line).strip()
        if "?" in line:
            line = line[: line.rindex("?") + 1]  # drop commentary after the question
        line = line.strip("\"'").strip()
        if line:
            return line if len(line) <= max(300, 3 * len(fallback)) else fallback
    return fallback


_VERDICT = re.compile(
    r"\b(not\s+supported|unsupported|partial(?:ly)?(?:\s+supported)?|supported)\b", re.IGNORECASE
)


def parse_verdict(text: str) -> tuple[str, str]:
    """(SUPPORTED | PARTIAL | UNSUPPORTED | UNKNOWN, one-line reason) from the judge's reply."""
    match = _VERDICT.search(text)
    if not match:
        return "UNKNOWN", text.strip()[:300]
    word = match.group(1).lower()
    verdict = ("UNSUPPORTED" if word.startswith(("not", "un"))
               else "PARTIAL" if word.startswith("partial") else "SUPPORTED")
    reason = text[match.end():].strip(" \n:-.*")
    return verdict, reason.splitlines()[0][:300] if reason else ""


def format_history(history: Sequence[tuple[str, str]], max_chars: int = 600) -> str:
    """Render recent (role, content) turns for the condense prompt."""
    lines = []
    for role, content in history:
        content = _CITATION.sub("", content).strip()
        if len(content) > max_chars:
            content = content[:max_chars] + "..."
        lines.append(f"{'User' if role == 'user' else 'Assistant'}: {content}")
    return "\n".join(lines)


def confidence_label(top_relevance: float | None) -> str:
    if top_relevance is None:
        return "unknown"
    if top_relevance >= config.HIGH_RELEVANCE:
        return "high"
    if top_relevance >= config.MIN_RELEVANCE:
        return "medium"
    return "low"


# ─────────────────────────────────────────────
# LLM access
# ─────────────────────────────────────────────
def make_llm(temperature: float, max_tokens: int):
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=config.LLM_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=temperature,
        num_ctx=config.LLM_NUM_CTX,  # identical for every call, so Ollama never reloads
        num_predict=max_tokens,
        keep_alive=config.LLM_KEEP_ALIVE,
    )


def _llm_error(exc: Exception) -> LLMUnavailableError:
    return LLMUnavailableError(
        f"No response from Ollama model '{config.LLM_MODEL}' at {config.OLLAMA_BASE_URL} ({exc}). "
        f"Start Ollama and pull the model:  ollama pull {config.LLM_MODEL}"
    )


def _llm_exceptions() -> tuple[type[Exception], ...]:
    import httpx
    import ollama

    return (ConnectionError, httpx.HTTPError, ollama.ResponseError)


@contextmanager
def llm_guard():
    try:
        yield
    except _llm_exceptions() as exc:
        raise _llm_error(exc) from exc


# ─────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────
class RAGPipeline:
    def __init__(self, retriever: HybridRetriever | None = None):
        self.retriever = retriever or HybridRetriever()
        self.llm = make_llm(config.LLM_TEMPERATURE, config.LLM_MAX_ANSWER_TOKENS)
        self.helper_llm = make_llm(0.0, 256)  # deterministic rewriting and checking

    def _complete(self, prompt: str) -> str:
        with llm_guard():
            return str(self.helper_llm.invoke(prompt).content).strip()

    # ---- query understanding ----
    def condense_question(self, question: str, history: Sequence[tuple[str, str]]) -> str:
        if not history:
            return question
        recent = history[-2 * config.HISTORY_TURNS:]
        text = self._complete(prompts.CONDENSE.format(history=format_history(recent), question=question))
        return clean_condensed(text, fallback=question)

    def expand_queries(self, question: str, n: int = config.MULTI_QUERY_COUNT) -> list[str]:
        text = self._complete(prompts.MULTI_QUERY.format(n=n, question=question))
        return parse_query_variants(text, question, n)

    def hyde_passage(self, question: str) -> str:
        return self._complete(prompts.HYDE.format(question=question))

    # ---- stages ----
    def prepare(
        self,
        question: str,
        history: Sequence[tuple[str, str]] = (),
        options: RAGOptions | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> PreparedQuery:
        """Rewrite the question, retrieve passages and apply the relevance gate."""
        opts = options or RAGOptions()
        step = progress or (lambda _message: None)
        timings: dict[str, float] = {}

        def timed(name: str, message: str, fn):
            step(message)
            start = time.perf_counter()
            result = fn()
            timings[name] = time.perf_counter() - start
            return result

        standalone = question
        if history:
            standalone = timed("condense", "Rewriting the follow-up as a standalone question...",
                               lambda: self.condense_question(question, history))
        variants = (timed("multi_query", "Generating alternative search queries...",
                          lambda: self.expand_queries(standalone)) if opts.multi_query else [])
        hyde = (timed("hyde", "Drafting a hypothetical answer for HyDE search...",
                      lambda: self.hyde_passage(standalone)) if opts.hyde else "")

        mode = "hybrid search" if opts.hybrid else "vector search"
        step(f"Searching documents ({mode}{' + reranking' if opts.rerank else ''})...")
        result = self.retriever.retrieve(
            standalone, opts.retrieval(), extra_queries=variants, hyde_passages=[hyde] if hyde else []
        )
        timings.update(result.timings)

        refuse = not result.passages or (
            result.top_relevance is not None and result.top_relevance < config.MIN_RELEVANCE
        )
        return PreparedQuery(
            question=question,
            standalone_question=standalone,
            options=opts,
            retrieval=result,
            confidence=confidence_label(result.top_relevance),
            refuse=refuse,
            query_variants=variants,
            hyde_passage=hyde,
            candidate_rows=self._candidate_rows(result),
            timings=timings,
        )

    def stream_answer(self, prepared: PreparedQuery) -> Iterator[str]:
        """Yield answer tokens; yields the refusal without an LLM call when gated."""
        if prepared.refuse:
            yield prompts.REFUSAL
            return
        messages = prompts.answer_messages(prepared.standalone_question, prepared.passages)
        try:
            for chunk in self.llm.stream(messages):
                if chunk.content:
                    yield str(chunk.content)
        except _llm_exceptions() as exc:
            raise _llm_error(exc) from exc

    def finalize(self, prepared: PreparedQuery, answer: str) -> RAGResponse:
        """Parse citations and, if enabled, check the answer's grounding."""
        answer = answer.strip()
        cited, invalid = extract_citations(answer, len(prepared.passages))
        refused = prepared.refuse or is_refusal(answer)
        if refused:
            cited = []  # a refusal has no claims to cite
        grounding = None
        if prepared.options.verify and not refused:
            start = time.perf_counter()
            text = self._complete(prompts.GROUNDING.format(
                passages=prompts.format_passages(prepared.passages), answer=answer))
            grounding = parse_verdict(text)
            prepared.timings["verify"] = time.perf_counter() - start
        return RAGResponse(prepared, answer, cited, invalid, refused, grounding)

    def ask(
        self,
        question: str,
        history: Sequence[tuple[str, str]] = (),
        options: RAGOptions | None = None,
    ) -> RAGResponse:
        prepared = self.prepare(question, history, options)
        start = time.perf_counter()
        answer = "".join(self.stream_answer(prepared))
        prepared.timings["generate"] = time.perf_counter() - start
        return self.finalize(prepared, answer)

    # ---- trace ----
    def _candidate_rows(self, result: RetrievalResult, limit: int = 15) -> list[dict]:
        used = {e.id for passage in result.passages for e in passage.evidence}
        rows = []
        for rank, candidate in enumerate(result.candidates[:limit], start=1):
            child = self.retriever.children[candidate.child_id]
            rows.append({
                "rank": rank,
                "document": child.doc_title,
                "page": child.page,
                "found_by": " + ".join(sorted(candidate.channels)),
                "rrf": round(candidate.rrf_score, 4),
                "rerank": None if candidate.rerank_score is None else round(candidate.rerank_score, 4),
                "used": candidate.child_id in used,
                "text": child.text[:160].replace("\n", " "),
            })
        return rows
