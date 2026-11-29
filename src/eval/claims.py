"""
Normalizes both citation modes into one shared claim format
({"text": ..., "source_ids": [...]}), so the judge can score free-form and
cite-by-id answers identically. Cite-by-id claims already arrive in this
shape from the model's structured output; free-form claims are split at
sentence boundaries, with each [Case, Citation] tag mapped back to the
source_id of a retrieved candidate, when one matches.
"""
from __future__ import annotations
import re

from ..retrieval.retriever import Candidate

_CITATION_RE = re.compile(r"\[([^\]]+?),\s*([^\]]+?)\]")


def _normalize(s: str) -> str:
    return re.sub(r"\s*\(\d{4}\)\s*$", "", s).strip().lower()


def _match_source_id(case_name: str, citation: str, top: list[Candidate]) -> int | None:
    target_case = _normalize(case_name)
    target_cite = _normalize(citation)
    for i, c in enumerate(top, 1):
        m = c.metadata
        if _normalize(m.get("case_name", "")) == target_case or \
           _normalize(m.get("citation", "")) == target_cite:
            return i
    return None


def extract_claims_free_form(answer_text: str, top: list[Candidate]) -> list[dict]:
    """
    Splits a free-form answer into claims at sentence boundaries, pairing
    each sentence with the source_ids of any [Case, Citation] tags it
    contains. A citation that does not match any retrieved source maps to
    no source_id at all: citing something outside the given context is
    worth tracking separately from a correctly matched citation, since it
    signals the model referenced a source it was not actually given.
    """
    sentences = re.split(r"(?<=[.;:])\s+", answer_text)
    claims = []
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        tags = _CITATION_RE.findall(sent)
        source_ids = []
        for case_name, citation in tags:
            sid = _match_source_id(case_name, citation, top)
            if sid is not None:
                source_ids.append(sid)
        clean_text = _CITATION_RE.sub("", sent).strip()
        if clean_text:
            claims.append({"text": clean_text, "source_ids": source_ids})
    return claims


def claims_for_trace(trace, top: list[Candidate]) -> list[dict]:
    """Claims in the shared format, regardless of which mode produced the trace."""
    if trace.claims is not None:  # cite_by_id mode already produced this shape
        return trace.claims
    return extract_claims_free_form(trace.answer, top)