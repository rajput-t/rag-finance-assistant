"""Terminal interface to the RAG pipeline.

    python src/rag_chain.py                     # interactive chat (follow-up questions work)
    python src/rag_chain.py -q "What is the countercyclical capital buffer?"
    python src/rag_chain.py --demo              # the three Basel III sample questions
    python src/rag_chain.py --multi-query --hyde --verify --trace -q "..."
    python src/rag_chain.py --doc bcbs189.pdf -q "..."   # search one document only
"""

from __future__ import annotations

import config  # first import: applies the Windows import-order guard

import argparse
import sys
import time

from pipeline import LLMUnavailableError, RAGOptions, RAGPipeline, RAGResponse
from retriever import IndexUnavailableError

DEMO_QUESTIONS = [
    "What are the minimum capital requirements for banks under Basel III?",
    "How does leverage ratio work in banking regulations?",
    "What is the countercyclical capital buffer?",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask questions about the financial documents.")
    parser.add_argument("-q", "--question", help="ask one question and exit")
    parser.add_argument("--demo", action="store_true", help="run the Basel III sample questions")
    parser.add_argument("--no-hybrid", action="store_true", help="vector search only (no BM25)")
    parser.add_argument("--no-rerank", action="store_true", help="skip cross-encoder reranking")
    parser.add_argument("--multi-query", action="store_true", help="add LLM-generated query variants")
    parser.add_argument("--hyde", action="store_true", help="add HyDE (hypothetical answer) search")
    parser.add_argument("--verify", action="store_true", help="check the answer's grounding")
    parser.add_argument("--top-k", type=int, default=config.TOP_K, help="passages given to the LLM")
    parser.add_argument("--doc", action="append", metavar="FILE.pdf", help="restrict search (repeatable)")
    parser.add_argument("--trace", action="store_true", help="print the retrieval trace")
    return parser.parse_args()


def print_details(response: RAGResponse, trace: bool) -> None:
    d = response.to_dict()
    print(f"\n📊 Confidence: {d['confidence']}"
          + (f" (top relevance {d['top_relevance']:.2f})" if d["top_relevance"] is not None else ""))
    if d["grounding"]:
        verdict, reason = d["grounding"]
        print(f"🛡️  Grounding check: {verdict}" + (f" - {reason}" if reason else ""))
    if not d["refused"] and not d["cited"]:
        print("⚠️  The answer cites no passage; check it against the sources.")
    if d["invalid_citations"]:
        print(f"⚠️  Citations without a matching passage: {d['invalid_citations']}")
    print("\n📚 Sources:")
    for s in d["sources"]:
        mark = "cited" if s["cited"] else "     "
        print(f"   [{s['n']}] {mark}  {s['doc_title']} | page {s['page']} | "
              f"{d['score_kind']} {s['score']:.3f} | {'+'.join(s['channels'])}")
    if trace:
        print("\n🔍 Trace")
        if d["query_variants"]:
            print("   query variants:", *d["query_variants"], sep="\n     - ")
        if d["hyde_passage"]:
            print(f"   HyDE draft: {d['hyde_passage'][:200]}...")
        print("   timings:", ", ".join(f"{k} {v * 1000:.0f}ms" for k, v in d["timings"].items()))
        print("   top candidates:")
        for row in d["candidates"][:10]:
            rerank = f"{row['rerank']:.3f}" if row["rerank"] is not None else "  -  "
            print(f"     {row['rank']:>2}. rerank {rerank} rrf {row['rrf']:.4f} "
                  f"{'*' if row['used'] else ' '} {row['document'][:40]} p.{row['page']} [{row['found_by']}]")


def run_question(pipeline: RAGPipeline, question: str, history: list[tuple[str, str]],
                 options: RAGOptions, trace: bool) -> RAGResponse:
    prepared = pipeline.prepare(question, history, options, progress=lambda m: print(f"   ... {m}"))
    if prepared.standalone_question != question:
        print(f"🔎 Searching for: {prepared.standalone_question}")
    print("\nA: ", end="", flush=True)
    start = time.perf_counter()
    parts = []
    for token in pipeline.stream_answer(prepared):
        parts.append(token)
        print(token, end="", flush=True)
    print()
    prepared.timings["generate"] = time.perf_counter() - start
    response = pipeline.finalize(prepared, "".join(parts))
    print_details(response, trace)
    return response


def main() -> None:
    config.utf8_console()
    args = parse_args()
    options = RAGOptions(
        hybrid=not args.no_hybrid, rerank=not args.no_rerank, multi_query=args.multi_query,
        hyde=args.hyde, verify=args.verify, top_k=args.top_k, sources=args.doc or None,
    )
    print("Loading embedding model, reranker and search index...")
    try:
        pipeline = RAGPipeline()
    except IndexUnavailableError as exc:
        sys.exit(f"❌ {exc}")
    known = {d["source"] for d in pipeline.retriever.documents}
    unknown = [doc for doc in (options.sources or []) if doc not in known]
    if unknown:
        sys.exit(f"❌ Unknown document(s): {unknown}. Indexed: {sorted(known)}")
    counts = pipeline.retriever.manifest["counts"]
    print(f"✅ Ready: {counts['children']:,} search chunks from {len(known)} documents "
          f"(LLM: {config.LLM_MODEL} via Ollama)\n")

    try:
        if args.question or args.demo:
            for question in [args.question] if args.question else DEMO_QUESTIONS:
                print(f"{'=' * 70}\nQ: {question}\n{'=' * 70}")
                run_question(pipeline, question, [], options, args.trace)
                print()
            return

        print("Ask a question (follow-ups are understood). Commands: /reset, /exit\n")
        history: list[tuple[str, str]] = []
        while True:
            try:
                question = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not question:
                continue
            if question.lower() in {"/exit", "/quit", "exit", "quit"}:
                break
            if question.lower() == "/reset":
                history.clear()
                print("(conversation cleared)\n")
                continue
            response = run_question(pipeline, question, history, options, args.trace)
            history += [("user", question), ("assistant", response.answer)]
            print()
    except LLMUnavailableError as exc:
        sys.exit(f"\n❌ {exc}")


if __name__ == "__main__":
    main()
