"""
BM25 keyword retrieval over the same indexed chunks Chroma already holds.
Pulls every chunk's text/metadata out of the existing collection once (no
re-chunking, no re-ingestion) and builds an in-memory BM25 index on top.

This is the keyword half of H1's dense-vs-keyword-vs-hybrid comparison.
"""
from __future__ import annotations
import re
from functools import lru_cache

from .retriever import Candidate
from ..ingestion.index import get_collection

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@lru_cache(maxsize=1)
def _bm25_index():
    from rank_bm25 import BM25Okapi

    coll = get_collection()
    data = coll.get(include=["documents", "metadatas"])
    ids = data["ids"]
    docs = data["documents"]
    metas = data["metadatas"]

    tokenized = [_tokenize(d) for d in docs]
    bm25 = BM25Okapi(tokenized)
    return bm25, ids, docs, metas


def bm25_search(query: str, k: int | None = None) -> list[Candidate]:
    from .. import config
    k = k or config.TOP_K

    bm25, ids, docs, metas = _bm25_index()
    scores = bm25.get_scores(_tokenize(query))

    ranked = sorted(range(len(ids)), key=lambda i: scores[i], reverse=True)[:k]
    return [
        Candidate(chunk_id=ids[i], text=docs[i], metadata=metas[i], score=float(scores[i]))
        for i in ranked
    ]