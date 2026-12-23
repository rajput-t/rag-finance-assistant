"""Retrieval evaluation harness.

    python src/evaluate.py generate --n 60   # synthetic test set via the local LLM -> eval/testset.json
    python src/evaluate.py run               # compare retrieval strategies -> eval/results.md
    python src/evaluate.py run --with-llm    # also multi-query and HyDE (one LLM call per question)

How it works: the LLM writes one question for each sampled passage, spread
evenly over the documents with at most one question per page. A strategy
scores a hit@k when one of its top-k passages comes from that same page.
Metrics are Hit@1/3/5 and MRR@k (mean reciprocal rank of the first correct page).

Caveats: generated questions borrow wording from their passage, which favours
keyword search, and only one page counts as correct even when a fact appears on
several pages. Use the numbers to compare strategies, not as absolute accuracy.
"""

from __future__ import annotations

import config  # first import: applies the Windows import-order guard

import argparse
import json
import random
import re
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone

import prompts

TESTSET_PATH = config.EVAL_DIR / "testset.json"
RESULTS_MD = config.EVAL_DIR / "results.md"
RESULTS_JSON = config.EVAL_DIR / "results.json"

STRATEGIES = {
    "Dense only": {"dense": True, "sparse": False, "rerank": False},
    "BM25 only": {"dense": False, "sparse": True, "rerank": False},
    "Hybrid (RRF)": {"dense": True, "sparse": True, "rerank": False},
    "Dense + rerank": {"dense": True, "sparse": False, "rerank": True},
    "Hybrid + rerank (default)": {"dense": True, "sparse": True, "rerank": True},
}
LLM_STRATEGIES = {  # on top of the default strategy
    "Hybrid + rerank + multi-query": "multi_query",
    "Hybrid + rerank + HyDE": "hyde",
}
# Questions the corpus cannot answer: the relevance gate should decline them.
OUT_OF_SCOPE = [
    "What is the capital of France?",
    "Who won the 2018 FIFA World Cup?",
    "How do I bake sourdough bread at home?",
    "What is the boiling point of water at sea level?",
    "Explain the offside rule in football.",
    "What is the plot of the movie Inception?",
    "How many moons does Jupiter have?",
    "What programming language is best for web development?",
]


# ─────────────────────────────────────────────
# Test set generation
# ─────────────────────────────────────────────
def good_passage(text: str) -> bool:
    """Enough prose to ask a sensible question (skips tables of bare numbers)."""
    return len(text) >= 600 and sum(ch.isalpha() for ch in text) / len(text) >= 0.55


def clean_question(text: str) -> str | None:
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not lines:
        return None
    question = re.sub(r"^(?i:question)\s*:\s*", "", lines[0]).strip().strip("\"'").strip()
    if not (15 <= len(question) <= 250 and question.endswith("?")):
        return None
    if re.search(r"\b(passage|the text|this document)\b", question, re.IGNORECASE):
        return None
    return question


def generate(n: int, seed: int) -> None:
    from pipeline import llm_guard, make_llm
    from retriever import _read_chunks, load_manifest

    manifest = load_manifest()
    by_doc: dict[str, list] = defaultdict(list)
    for parent in _read_chunks(config.PARENTS_PATH):
        if good_passage(parent.text):
            by_doc[parent.source].append(parent)
    docs = sorted(by_doc)
    quotas = {doc: n // len(docs) + (1 if i < n % len(docs) else 0) for i, doc in enumerate(docs)}

    rng = random.Random(seed)
    llm = make_llm(0.0, 96)
    items: list[dict] = []
    print(f"Generating {n} questions with {config.LLM_MODEL} ({', '.join(f'{d}: {q}' for d, q in quotas.items())})")
    for doc in docs:
        pool = by_doc[doc][:]
        rng.shuffle(pool)
        pages_used: set[int] = set()
        for parent in pool:
            if len(pages_used) >= quotas[doc]:
                break
            if parent.page in pages_used:
                continue
            with llm_guard():
                reply = llm.invoke(prompts.QUESTION_GEN.format(title=parent.doc_title, passage=parent.text))
            question = clean_question(str(reply.content))
            if not question:
                continue
            pages_used.add(parent.page)
            items.append({
                "id": f"q{len(items) + 1:03d}",
                "question": question,
                "source": parent.source,
                "doc_title": parent.doc_title,
                "page": parent.page,
                "passage_id": parent.id,
            })
            print(f"  [{len(items):>3}] {parent.doc_title[:28]:28} p.{parent.page:<4} {question}")

    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    TESTSET_PATH.write_text(json.dumps({
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": config.LLM_MODEL,
        "seed": seed,
        "index_built_at": manifest["built_at"],
        "items": items,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n✅ Saved {len(items)} questions to {TESTSET_PATH}")


# ─────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────
def first_hit_rank(pages: list[tuple[str, int]], target: tuple[str, int]) -> int | None:
    return next((rank for rank, page in enumerate(pages, start=1) if page == target), None)


def metrics(ranks: list[int | None], k: int) -> dict[str, float]:
    n = len(ranks)
    scores = {f"hit@{c}": sum(1 for r in ranks if r and r <= c) / n for c in (1, 3, 5) if c <= k}
    scores[f"mrr@{k}"] = sum(1 / r for r in ranks if r) / n
    return scores


def run_strategy(retriever, items, flags: dict, k: int, pipeline=None, llm_feature: str | None = None):
    from retriever import RetrievalOptions

    ranks, latencies, relevance = [], [], []
    for item in items:
        start = time.perf_counter()
        extra, hyde = [], []
        if llm_feature == "multi_query":
            extra = pipeline.expand_queries(item["question"])
        elif llm_feature == "hyde":
            hyde = [pipeline.hyde_passage(item["question"])]
        result = retriever.retrieve(item["question"], RetrievalOptions(top_k=k, **flags),
                                    extra_queries=extra, hyde_passages=hyde)
        latencies.append(time.perf_counter() - start)
        pages = [(p.parent.source, p.parent.page) for p in result.passages]
        ranks.append(first_hit_rank(pages, (item["source"], item["page"])))
        relevance.append(result.top_relevance)
    return ranks, latencies, relevance


def run(k: int, with_llm: bool) -> None:
    from pipeline import RAGPipeline
    from retriever import HybridRetriever

    if not TESTSET_PATH.exists():
        sys.exit(f"No test set at {TESTSET_PATH}. Create one with:  python src/evaluate.py generate")
    testset = json.loads(TESTSET_PATH.read_text(encoding="utf-8"))
    items = testset["items"]
    print(f"Loading retriever... ({len(items)} questions, k={k})")
    retriever = HybridRetriever()
    pipeline = RAGPipeline(retriever) if with_llm else None
    docs = {d["source"]: d["title"] for d in retriever.documents}

    strategies = [(name, flags, None) for name, flags in STRATEGIES.items()]
    if with_llm:
        default = STRATEGIES["Hybrid + rerank (default)"]
        strategies += [(name, default, feature) for name, feature in LLM_STRATEGIES.items()]

    rows, per_question = [], {item["id"]: {"question": item["question"]} for item in items}
    default_relevance: list[float] = []
    for name, flags, feature in strategies:
        print(f"  running: {name}")
        ranks, latencies, relevance = run_strategy(retriever, items, flags, k, pipeline, feature)
        by_doc = defaultdict(list)
        for item, rank in zip(items, ranks):
            by_doc[item["source"]].append(rank)
            per_question[item["id"]][name] = rank
        rows.append({
            "strategy": name,
            **metrics(ranks, k),
            "latency_ms": 1000 * statistics.mean(latencies),
            "hit@5_by_doc": {doc: metrics(r, k).get("hit@5", 0.0) for doc, r in by_doc.items()},
        })
        if name == "Hybrid + rerank (default)":
            default_relevance = [r for r in relevance if r is not None]

    ood = [retriever.retrieve(q).top_relevance for q in OUT_OF_SCOPE]
    gate = {
        "min_relevance": config.MIN_RELEVANCE,
        "answerable_declined": sum(r < config.MIN_RELEVANCE for r in default_relevance),
        "answerable_total": len(default_relevance),
        "answerable_relevance_p10": sorted(default_relevance)[len(default_relevance) // 10] if default_relevance else None,
        "out_of_scope_declined": sum(r < config.MIN_RELEVANCE for r in ood),
        "out_of_scope_total": len(ood),
        "out_of_scope_max_relevance": max(ood),
    }
    report = render_report(rows, gate, docs, testset, k)
    print("\n" + report)
    RESULTS_MD.write_text(report, encoding="utf-8")
    RESULTS_JSON.write_text(json.dumps({
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "k": k, "embed_model": config.EMBED_MODEL, "rerank_model": config.RERANK_MODEL,
        "strategies": rows, "relevance_gate": gate, "per_question_rank": per_question,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n✅ Saved {RESULTS_MD} and {RESULTS_JSON}")


def render_report(rows: list[dict], gate: dict, docs: dict[str, str], testset: dict, k: int) -> str:
    metric_keys = [key for key in rows[0] if key.startswith(("hit@", "mrr@")) and key != "hit@5_by_doc"]
    lines = [
        "# Retrieval evaluation",
        "",
        f"{len(testset['items'])} synthetic questions generated by `{testset['generator']}` "
        f"(one per page, spread evenly over {len(docs)} documents). A hit means one of the top-{k} "
        "passages comes from the page the question was written from.",
        "",
        f"Embeddings `{config.EMBED_MODEL}`, reranker `{config.RERANK_MODEL}`.",
        "",
        "| Strategy | " + " | ".join(key.replace("hit@", "Hit@").replace("mrr@", "MRR@") for key in metric_keys)
        + " | Avg latency |",
        "|---|" + "---:|" * (len(metric_keys) + 1),
    ]
    for row in rows:
        values = " | ".join(f"{row[key]:.3f}" if key.startswith("mrr") else f"{row[key]:.0%}" for key in metric_keys)
        lines.append(f"| {row['strategy']} | {values} | {row['latency_ms']:.0f} ms |")
    lines += [
        "",
        "Hit@1 is strict here: annual reports repeat many figures on several pages (highlights, "
        "management discussion, notes), and only the page a question was written from counts as correct.",
    ]
    if any(row["strategy"] in LLM_STRATEGIES for row in rows):
        lines.append(f"Multi-query and HyDE rows used `{config.LLM_MODEL}` to rewrite queries; "
                     "their latency includes that LLM call.")
    doc_order = list(docs)
    lines += [
        "",
        "## Hit@5 by document",
        "",
        "| Strategy | " + " | ".join(docs[d] for d in doc_order) + " |",
        "|---|" + "---:|" * len(doc_order),
    ]
    for row in rows:
        lines.append(f"| {row['strategy']} | "
                     + " | ".join(f"{row['hit@5_by_doc'].get(d, 0.0):.0%}" for d in doc_order) + " |")
    lines += [
        "",
        f"## Relevance gate (decline below {gate['min_relevance']})",
        "",
        f"- Answerable test questions declined: {gate['answerable_declined']} of {gate['answerable_total']}",
        f"- Out-of-scope questions declined: {gate['out_of_scope_declined']} of {gate['out_of_scope_total']}"
        f" (highest out-of-scope relevance {gate['out_of_scope_max_relevance']:.3f})",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    config.utf8_console()
    parser = argparse.ArgumentParser(description="Evaluate retrieval strategies on a synthetic test set.")
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="create eval/testset.json with the local LLM")
    gen.add_argument("--n", type=int, default=60, help="number of questions")
    gen.add_argument("--seed", type=int, default=7)
    ev = sub.add_parser("run", help="compare retrieval strategies on the test set")
    ev.add_argument("--k", type=int, default=5, help="passages per question")
    ev.add_argument("--with-llm", action="store_true", help="include multi-query and HyDE (slow)")
    args = parser.parse_args()

    from pipeline import LLMUnavailableError
    from retriever import IndexUnavailableError

    try:
        if args.command == "generate":
            generate(args.n, args.seed)
        else:
            run(args.k, args.with_llm)
    except (IndexUnavailableError, LLMUnavailableError) as exc:
        sys.exit(f"❌ {exc}")


if __name__ == "__main__":
    main()
