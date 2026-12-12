"""
H1: dense vs. keyword (BM25) vs. hybrid retrieval comparison. No reranking --
the cross-encoder reranker takes ~5 minutes per query on this machine, which
makes a 3x-reranked sweep impractical before the deadline. Reranking's effect
is already documented separately (dense vs. dense+rerank, from the existing
README numbers); this script isolates the retrieval-method question alone.

No LLM calls, no API key needed. Local compute only, fast (seconds).

Run: python -m src.eval.run_retrieval_variants
"""
from __future__ import annotations

from .. import config
from ..retrieval.retriever import search
from ..retrieval.bm25_search import bm25_search
from ..retrieval.hybrid import hybrid_search
from .labeled_set import LABELED_SET, case_to_cluster, resolve_relevant
from .ir_metrics import aggregate


def _clusters(chunks) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for c in chunks:
        cid = c.chunk_id.split("-")[0]
        if cid not in seen:
            seen.add(cid)
            out.append(cid)
    return out


def _rows(retrieve_fn, mapping: dict[str, str]):
    rows = []
    for q in LABELED_SET:
        if q.should_refuse:
            continue
        hits = retrieve_fn(q.question, k=config.TOP_K)
        rows.append({"retrieved": _clusters(hits), "relevant": resolve_relevant(q, mapping)})
    return rows


def _print(name: str, m: dict) -> None:
    print(f"\n{name}")
    for k in ("recall_at_1", "recall_at_3", "recall_at_5", "recall_at_20", "mrr", "ndcg_at_10"):
        print(f"  {k:16s}: {m[k]:.3f}")


def main() -> None:
    mapping = case_to_cluster()
    n = sum(1 for q in LABELED_SET if not q.should_refuse)
    print(f"Corpus: {len(mapping)} cases | retrieval queries: {n}\n")
    print("Retrieval variants (no reranking -- see README for rerank's separate effect):")

    variants = [
        ("Dense only", search),
        ("BM25 only", bm25_search),
        ("Hybrid (RRF) only", hybrid_search),
    ]

    for name, fn in variants:
        m = aggregate(_rows(fn, mapping), ks=(1, 3, 5, 10, 20))
        _print(name, m)


if __name__ == "__main__":
    main()