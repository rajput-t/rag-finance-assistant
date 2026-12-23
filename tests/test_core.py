"""Fast unit tests for the pure logic (no models, index or Ollama needed).

    python -m pytest
"""

from evaluate import clean_question, first_hit_rank, metrics
from ingest import clean_text, find_boilerplate, normalize_rupee, page_heading, strip_boilerplate
from pipeline import (
    clean_condensed,
    confidence_label,
    extract_citations,
    format_history,
    is_refusal,
    parse_query_variants,
    parse_verdict,
)
from retriever import Candidate, group_by_parent, reciprocal_rank_fusion, tokenize

RUPEE = "\N{INDIAN RUPEE SIGN}"


# ── ingestion ────────────────────────────────────────────────────────────────
def test_clean_text_keeps_compound_hyphens_and_collapses_whitespace():
    text = "non-\nperforming\tassets  rose\n\n\n\nNext"
    assert clean_text(text) == "non-performing assets rose\n\nNext"


def test_clean_text_expands_ligatures():
    assert clean_text("pro\N{LATIN SMALL LIGATURE FI}t") == "profit"


def test_normalize_rupee_fixes_font_artifacts():
    assert normalize_rupee("CSR spend H610.77 Crore") == f"CSR spend {RUPEE}610.77 Crore"
    assert normalize_rupee("rose to `1,609,930 crores") == f"rose to {RUPEE}1,609,930 crores"
    assert normalize_rupee("(` in crores)") == f"({RUPEE} in crores)"
    assert normalize_rupee("(H in Crore)") == f"({RUPEE} in Crore)"
    assert normalize_rupee("face value of H1 each") == f"face value of {RUPEE}1 each"


def test_normalize_rupee_leaves_half_years_and_words_alone():
    for text in ("H1 FY25 results", "H2 FY2024", "Hindustan 500 crore", "BH 100 crore"):
        assert normalize_rupee(text) == text


def test_boilerplate_detected_and_stripped_only_at_page_edges():
    pages = [f"Annual Report | 2024-25\nBody text {i} about credit.\nMore body.\n{i}" for i in range(20)]
    boilerplate = find_boilerplate(pages)
    stripped = strip_boilerplate(pages[3], boilerplate)
    assert stripped == "Body text 3 about credit.\nMore body."


def test_repeated_table_rows_are_not_boilerplate():
    pages = [f"Header {i}\nTotal 1,234 5,678 9,012\nText" for i in range(20)]
    assert not any("total" in sig for sig in find_boilerplate(pages))


def test_page_heading():
    assert page_heading("SUSTAINABLE FINANCE\nInvesting in a\nfuture") == "SUSTAINABLE FINANCE"
    assert page_heading("we invest in sectors that\ndrive growth across") == ""


# ── retrieval ────────────────────────────────────────────────────────────────
def test_tokenize_keeps_finance_terms():
    assert tokenize("The Tier-1 capital ratios of CET1 were 12.5% in FY25") == [
        "tier", "1", "capital", "ratio", "cet1", "12.5", "fy25",
    ]


def test_reciprocal_rank_fusion_rewards_agreement():
    fused = reciprocal_rank_fusion([("dense", ["a", "b", "c"]), ("bm25", ["b", "d"])], k=60)
    assert [c.child_id for c in fused][:2] == ["b", "a"]
    by_id = {c.child_id: c for c in fused}
    assert by_id["b"].channels == {"dense", "bm25"}
    assert abs(by_id["b"].rrf_score - (1 / 62 + 1 / 61)) < 1e-12


def test_group_by_parent_dedupes_and_keeps_order():
    candidates = [Candidate(cid) for cid in ["c1", "c2", "c3", "c4", "c5"]]
    parent_of = {"c1": "p1", "c2": "p1", "c3": "p2", "c4": "p3", "c5": "p2"}
    groups = group_by_parent(candidates, parent_of, top_k=2)
    assert [(pid, [c.child_id for c in group]) for pid, group in groups] == [
        ("p1", ["c1", "c2"]), ("p2", ["c3", "c5"]),
    ]


# ── generation ───────────────────────────────────────────────────────────────
def test_extract_citations_handles_lists_ranges_and_invalid_numbers():
    answer = "CET1 rises [1]. Buffers apply [2, 3] and [3-4]. See also [9]."
    assert extract_citations(answer, n_passages=5) == ([1, 2, 3, 4], [9])


def test_is_refusal():
    assert is_refusal("I don't have enough information in the provided documents to answer this.")
    assert is_refusal("I don't have enough information in the provided documents to answer this. [1][2]")
    assert not is_refusal("The buffer is 2.5% [1]. Details on X: not enough information [2].")


def test_parse_query_variants_strips_numbering_and_duplicates():
    text = "Here are three queries:\n1. Basel III leverage ratio definition\n- leverage ratio Basel III\n" \
           "2) What is the leverage ratio?\n3. leverage ratio Basel III"
    assert parse_query_variants(text, "What is the leverage ratio?", n=3) == [
        "Basel III leverage ratio definition", "leverage ratio Basel III",
    ]


def test_clean_condensed_falls_back_when_empty():
    assert clean_condensed('Standalone question: "What was SBI\'s net profit?"', "it?") == "What was SBI's net profit?"
    assert clean_condensed("   \n", "original?") == "original?"


def test_clean_condensed_keeps_original_when_standalone():
    original = "How is the liquidity coverage ratio calculated?"
    assert clean_condensed("STANDALONE (User's latest question: ...)", original) == original
    assert clean_condensed("STANDALONE: " + original + " (no dependency)", original) == original
    assert clean_condensed("What was SBI's standalone net profit in FY2024-25?", "And standalone?") == \
        "What was SBI's standalone net profit in FY2024-25?"


def test_clean_condensed_drops_model_asides():
    rewrite = ("What is the capital of France? (This question is not related to the previous "
               "conversation about the countercyclical capital buffer.)")
    assert clean_condensed(rewrite, "What is the capital of France?") == "What is the capital of France?"
    assert clean_condensed("What is CET1? How is it calculated? Note: kept as is.", "x?") == \
        "What is CET1? How is it calculated?"
    assert clean_condensed("Summarise SBI's capital adequacy (as of March 2025)", "it?") == \
        "Summarise SBI's capital adequacy (as of March 2025)"


def test_parse_verdict():
    assert parse_verdict("SUPPORTED\nAll claims match.") == ("SUPPORTED", "All claims match")
    assert parse_verdict("Verdict: NOT SUPPORTED - the figure is missing")[0] == "UNSUPPORTED"
    assert parse_verdict("Partially supported.")[0] == "PARTIAL"
    assert parse_verdict("no idea")[0] == "UNKNOWN"


def test_format_history_drops_citations_and_truncates():
    text = format_history([("user", "What is CET1?"), ("assistant", "It is common equity [1][2]." + "x" * 700)])
    assert text.startswith("User: What is CET1?\nAssistant: It is common equity .")
    assert text.endswith("...") and "[1]" not in text


def test_confidence_label_thresholds():
    assert confidence_label(None) == "unknown"
    assert confidence_label(0.99) == "high"
    assert confidence_label(0.0001) == "low"


# ── evaluation ───────────────────────────────────────────────────────────────
def test_metrics_and_ranks():
    target = ("a.pdf", 3)
    assert first_hit_rank([("a.pdf", 1), ("a.pdf", 3)], target) == 2
    assert first_hit_rank([("b.pdf", 3)], target) is None
    scores = metrics([1, 2, None, 4], k=5)
    assert scores["hit@1"] == 0.25 and scores["hit@3"] == 0.5 and scores["hit@5"] == 0.75
    assert abs(scores["mrr@5"] - (1 + 0.5 + 0.25) / 4) < 1e-12


def test_clean_question():
    assert clean_question("Question: What drove SBI's deposit growth in FY2024-25?") == \
        "What drove SBI's deposit growth in FY2024-25?"
    assert clean_question("According to the passage, what is X?") is None
    assert clean_question("Not a question") is None
