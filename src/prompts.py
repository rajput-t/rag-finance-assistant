"""Prompt templates (tuned for a 7B instruction model such as Qwen 2.5 or Mistral).

Examples in the prompts deliberately contain no real figures: small models
tend to copy example facts into their answers.
"""

from __future__ import annotations

REFUSAL = "I don't have enough information in the provided documents to answer this."

SYSTEM = f"""You are a meticulous financial analyst assistant. You answer questions about banking regulation and financial reports using numbered passages from those documents.

Rules:
1. Use ONLY the information in the passages. Never add outside knowledge.
2. After each fact, cite the passage it came from in square brackets, like [1] or [2][4].
3. Copy numbers exactly as written, with their units, currency and the period they refer to.
4. If passages come from different documents or organisations, make clear which one each fact belongs to.
5. If the passages do not contain the answer, reply exactly: "{REFUSAL}"
6. If asked how a figure changed, state the earlier value and the later value with their periods, then say whether it rose or fell.
7. Be concise: give the direct answer first, then short supporting bullet points only if they help."""

ANSWER = """Passages:

{passages}

Question: {question}

Answer using only the passages above, with [n] citations:"""

# Small models are unreliable at "return it unchanged" (they merge in the previous
# topic), so self-contained questions are classified with a keyword instead.
STANDALONE = "STANDALONE"
CONDENSE = f"""Decide whether the user's latest question depends on the conversation.
- If it names its own topic and can be understood without the conversation, reply with exactly: {STANDALONE}
- Otherwise, rewrite it as one standalone question. Resolve references such as "it", "that ratio" or "the bank" using the conversation, and keep every name, year and figure. Do not answer it, and do not add topics the user did not ask about.

Examples:
Previous question: How many branches does Alpha Bank have?
Latest question: What about Beta Bank?
Reply: How many branches does Beta Bank have?

Previous question: What is the net stable funding ratio?
Latest question: When was it introduced?
Reply: When was the net stable funding ratio introduced?

Previous question: How many branches does Alpha Bank have?
Latest question: What is operational risk?
Reply: {STANDALONE}

Now the real conversation:
{{history}}

Latest question: {{question}}

Reply:"""

MULTI_QUERY = """You help search a collection of financial documents: bank annual reports, Basel III banking regulations and a government report on micro, small and medium enterprises (MSMEs).

Write {n} different search queries for the question below. Use different wording and synonyms, and expand abbreviations (for example "NPA" as "non-performing assets"). Keep the meaning of the question.
Write one query per line, with no numbering and no explanations.

Question: {question}

Queries:"""

HYDE = """Write a short passage (3-4 sentences) that could appear in a bank annual report or a banking regulation and that answers the question below. Use the formal style of such documents.

Question: {question}

Passage:"""

GROUNDING = """Check whether the ANSWER is supported by the PASSAGES.

Reply on the first line with exactly one word:
SUPPORTED - every factual claim in the answer is backed by the passages
PARTIAL - some claims are backed and some are not
UNSUPPORTED - the main claims are not backed by the passages
On the second line, give a one-sentence reason.

PASSAGES:
{passages}

ANSWER:
{answer}

Verdict:"""

QUESTION_GEN = """You are building a test set for a search engine over financial documents.

Document: {title}
Passage:
\"\"\"
{passage}
\"\"\"

Write ONE question that a financial analyst might ask and that this passage answers.
- Make it specific enough to point to this passage: name the organisation, regulation, metric or year it is about.
- Use your own words; do not copy long phrases from the passage.
- Do not mention "the passage", "the document" or "the text".
Reply with the question only."""


def format_passages(passages) -> str:
    """Number the passages so the model can cite them as [1], [2], ..."""
    blocks = []
    for i, passage in enumerate(passages, start=1):
        chunk = passage.parent
        heading = f" - {chunk.heading}" if chunk.heading else ""
        blocks.append(f"[{i}] {chunk.doc_title}, page {chunk.page}{heading}\n{chunk.text}")
    return "\n\n".join(blocks)


def answer_messages(question: str, passages) -> list:
    from langchain_core.messages import HumanMessage, SystemMessage

    return [
        SystemMessage(content=SYSTEM),
        HumanMessage(content=ANSWER.format(passages=format_passages(passages), question=question)),
    ]
