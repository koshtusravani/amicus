"""
Normalizes both citation modes into one shared claim format
({"text": ..., "source_ids": [...]}), so the judge can score free-form and
cite-by-id answers identically. Cite-by-id claims already arrive in this
shape from the model's structured output. Free-form claims are split at
citation tag boundaries rather than sentence punctuation, since legal text
is full of periods that are not sentence boundaries ("v.", "U.S.C.",
"Corp.", initials), which broke naive sentence splitting. Each citation
tag marks the end of the claim it supports; trailing text after the last
citation (if any) becomes a final, uncited claim.
"""
from __future__ import annotations
import re

from ..retrieval.retriever import Candidate
from ..generation.prompt import REFUSAL

_CITATION_RE = re.compile(r"\[([^\]]+?),\s*([^\]]+?)\]")
_NOISE_RE = re.compile(r"^[\d.\)\(ivxlcdmIVXLCDM\s]*$")


def _normalize(s: str) -> str:
    return re.sub(r"\s*\(\d{4}\)\s*$", "", s).strip().lower()


def _match_source_id(case_name: str, citation: str, top: list[Candidate]) -> int | None:
    target_case = _normalize(case_name)
    target_cite = _normalize(citation)

    matches = [
        i for i, c in enumerate(top, 1)
        if _normalize(c.metadata.get("case_name", "")) == target_case
        or _normalize(c.metadata.get("citation", "")) == target_cite
    ]
    if not matches:
        return None

    majority_matches = [i for i in matches if top[i - 1].metadata.get("opinion_type") == "majority"]
    return majority_matches[0] if majority_matches else matches[0]


def extract_claims_free_form(answer_text: str, top: list[Candidate]) -> list[dict]:
    if answer_text.strip() == REFUSAL:
        return []

    claims = []
    last_end = 0
    for m in _CITATION_RE.finditer(answer_text):
        case_name, citation = m.group(1), m.group(2)
        segment = answer_text[last_end:m.end()]
        clean_text = _CITATION_RE.sub("", segment).strip()
        sid = _match_source_id(case_name, citation, top)
        if clean_text:
            claims.append({"text": clean_text, "source_ids": [sid] if sid is not None else []})
        last_end = m.end()

    tail = _CITATION_RE.sub("", answer_text[last_end:]).strip()
    is_noise = tail and _NOISE_RE.fullmatch(tail)
    if tail and not is_noise:
        claims.append({"text": tail, "source_ids": []})

    return claims


def claims_for_trace(trace, top: list[Candidate]) -> list[dict]:
    """Claims in the shared format, regardless of which mode produced the trace."""
    if trace.claims is not None:  # cite_by_id mode already produced this shape
        return trace.claims
    return extract_claims_free_form(trace.answer, top)