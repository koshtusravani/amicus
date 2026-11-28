"""
Oracle and ablated retrieval conditions for H3: does cite-by-id degrade
differently than free-form citation when the correct source is missing?

Oracle forces a chunk from the gold case into context, even if normal
retrieval would not have surfaced it. Ablated strips every chunk from the
gold case out of context, forcing a genuine retrieval failure. Both reuse
the normal search + rerank pipeline and only adjust the final candidate
list, so the generation code downstream never needs to know which
condition it's running under.
"""
from __future__ import annotations

from .. import config
from ..retrieval.retriever import search, Candidate
from ..retrieval.rerank import rerank


def _cluster_id(c: Candidate) -> str:
    return c.chunk_id.split("-")[0]


def normal_top(question: str) -> list[Candidate]:
    """The existing default behavior: plain search + rerank, no intervention."""
    candidates = search(question, k=config.TOP_K)
    return rerank(question, candidates[: config.RERANK_INPUT])


def oracle_top(question: str, gold_cluster_ids: set[str]) -> list[Candidate]:
    """Guarantee at least one chunk from a gold-case cluster is in context."""
    raw = search(question, k=config.TOP_K)
    top = rerank(question, raw[: config.RERANK_INPUT])

    if any(_cluster_id(c) in gold_cluster_ids for c in top):
        return top  # already present, nothing to force

    gold_candidates = [c for c in raw if _cluster_id(c) in gold_cluster_ids]
    if not gold_candidates:
        # the gold case never appeared anywhere in the raw candidate pool;
        # oracle cannot force in a chunk that retrieval never found at all
        return top

    best_gold = max(gold_candidates, key=lambda c: c.score)
    forced = top[:-1] + [best_gold] if top else [best_gold]
    return forced


def ablated_top(question: str, gold_cluster_ids: set[str]) -> list[Candidate]:
    """Strip every chunk from the gold case out of context entirely."""
    raw = search(question, k=config.TOP_K)
    non_gold_raw = [c for c in raw if _cluster_id(c) not in gold_cluster_ids]
    return rerank(question, non_gold_raw[: config.RERANK_INPUT])


def opinion_type_forced_top(question: str, gold_cluster_ids: set[str],
                             opinion_type: str) -> list[Candidate]:
    """
    Guarantee at least one chunk of a specific opinion type (e.g. "dissent")
    from a gold case is in context. Needed for dissent-trap questions: plain
    dense retrieval tends to favor majority-opinion text, so without this,
    a dissent-trap question may never actually see the dissent it is
    designed to test against.
    """
    raw = search(question, k=config.TOP_K)
    top = rerank(question, raw[: config.RERANK_INPUT])

    already_present = any(
        _cluster_id(c) in gold_cluster_ids and c.metadata.get("opinion_type") == opinion_type
        for c in top
    )
    if already_present:
        return top

    candidates_of_type = [
        c for c in raw
        if _cluster_id(c) in gold_cluster_ids and c.metadata.get("opinion_type") == opinion_type
    ]
    if not candidates_of_type:
        # that opinion type was never retrieved at all for this gold case;
        # cannot force in something that does not exist in the candidate pool
        return top

    best = max(candidates_of_type, key=lambda c: c.score)
    forced = top[:-1] + [best] if top else [best]
    return forced