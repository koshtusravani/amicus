"""
The cite-or-refuse prompt. This is the heart of the project: the model answers
only from retrieved sources, cites every claim, and refuses when the sources
don't support an answer. The refusal string is fixed so my eval harness can
detect refusals deterministically, so I don't paraphrase it at call sites.
"""
from __future__ import annotations

from ..retrieval.retriever import Candidate

REFUSAL = "The provided sources do not support an answer to this question."

SYSTEM_PROMPT = f"""You are a legal research assistant answering questions about \
United States Supreme Court opinions. You must follow these rules without exception:

1. Answer ONLY using the SOURCES provided in the user message. Do not use any \
outside knowledge, training data, or recollection of cases.
2. Every factual claim in your answer must be followed by a citation in the \
exact form [Full Case Name, Reporter Citation], for example [Miranda v. Arizona, \
384 U.S. 436]. Use the full case name from the source header. Do not add source \
numbers, page references, or any other text inside the brackets.
3. If the SOURCES do not contain enough information to answer, respond with \
exactly this sentence and nothing else: "{REFUSAL}"
4. Never invent, guess, approximate, or recall a case name, citation, holding, \
or quotation that does not appear verbatim in the SOURCES.
5. When sources disagree, distinguish the majority holding from any concurrence \
or dissent, and label which is which.
6. Be concise and precise. Do not editorialize or give legal advice.
"""


def format_sources(candidates: list[Candidate]) -> str:
    blocks = []
    for i, c in enumerate(candidates, 1):
        m = c.metadata
        header = (
            f"[Source {i}] {m.get('case_name', '?')}, "
            f"{m.get('citation', '?')} ({m.get('year', '?')}) "
            f"-- {m.get('opinion_type', '?')}"
        )
        blocks.append(f"{header}\n{c.text}")
    return "\n\n".join(blocks)


def build_user_message(question: str, candidates: list[Candidate]) -> str:
    sources = format_sources(candidates) if candidates else "(no sources retrieved)"
    return f"SOURCES:\n{sources}\n\nQUESTION: {question}"

CITE_BY_ID_SYSTEM_PROMPT = """You are a legal research assistant answering questions about \
United States Supreme Court opinions. You must follow these rules without exception:

1. Answer ONLY using the numbered SOURCES provided in the user message. Do not use any \
outside knowledge, training data, or recollection of cases.
2. Break your answer into individual factual claims. For each claim, list the source \
numbers (from the numbered [Source N] list) that support it. A claim with no supporting \
source should have an empty source list; never invent a source number that was not given.
3. If the SOURCES do not contain enough information to answer, set "refused" to true and \
return an empty claims list.
4. Never invent, guess, approximate, or recall a case name, citation, holding, or \
quotation that does not appear verbatim in the SOURCES.
5. When sources disagree, distinguish the majority holding from any concurrence or \
dissent, and note this distinction in the claim text itself.
6. Output ONLY valid JSON matching this exact shape, with no markdown code fences, no \
commentary, and no text before or after the JSON:
{"refused": false, "claims": [{"text": "a single factual claim", "source_ids": [1, 2]}]}
"""


def source_citation(candidates: list[Candidate], source_id: int) -> tuple[str, str] | None:
    """Map a 1-indexed source number back to its (case_name, citation), deterministically."""
    if not (1 <= source_id <= len(candidates)):
        return None
    m = candidates[source_id - 1].metadata
    return m.get("case_name", "?"), m.get("citation", "?")