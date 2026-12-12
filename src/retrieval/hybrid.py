"""
Hybrid retrieval: dense (embedding) search fused with BM25 keyword search via
Reciprocal Rank Fusion (RRF), the standard fusion method when combining two
retrievers with incomparable score scales (cosine similarity vs. BM25 score).

RRF score for a chunk = sum over each retriever it appears in of
1 / (RRF_K + rank_in_that_retriever), rank starting at 1. RRF_K=60 is the
standard constant from Cormack et al. 2009, chosen for stability rather than
tuned on this corpus.
"""
from __future__ import annotations

from .. import config
from .retriever import Candidate, search
from .bm25_search import bm25_search

RRF_K = 60


def hybrid_search(query: str, k: int | None = None) -> list[Candidate]:
    k = k or config.TOP_K

    dense_hits = search(query, k=config.TOP_K)
    bm25_hits = bm25_search(query, k=config.TOP_K)

    fused_scores: dict[str, float] = {}
    by_id: dict[str, Candidate] = {}

    for rank, c in enumerate(dense_hits, start=1):
        fused_scores[c.chunk_id] = fused_scores.get(c.chunk_id, 0.0) + 1.0 / (RRF_K + rank)
        by_id[c.chunk_id] = c
    for rank, c in enumerate(bm25_hits, start=1):
        fused_scores[c.chunk_id] = fused_scores.get(c.chunk_id, 0.0) + 1.0 / (RRF_K + rank)
        by_id.setdefault(c.chunk_id, c)

    ranked_ids = sorted(fused_scores, key=lambda cid: fused_scores[cid], reverse=True)[:k]
    out = []
    for cid in ranked_ids:
        c = by_id[cid]
        out.append(Candidate(chunk_id=c.chunk_id, text=c.text, metadata=c.metadata,
                              score=fused_scores[cid]))
    return out