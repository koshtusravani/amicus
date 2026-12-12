"""
Re-aggregates the already-cached per-question judged results in data/study_run/*.json
into per-question breakdowns, with NO new LLM calls (pure disk read + arithmetic).
Produces exactly what's needed for: McNemar's test (paired, per-question),
PARTIAL-sensitivity bounds, per-question claim-count/verbosity check, and a
per-question refusal table -- all from data already on disk from the Dec 12 run.

Run from the project root: python -m src.eval.reaggregate
(or place this file at src/eval/reaggregate.py and run that way)
"""
from __future__ import annotations
import json
from pathlib import Path

from .. import config
from .query_set import QUERY_SET

CACHE = config.DATA_DIR / "study_run"
MODES = ("free_form", "cite_by_id")


def _load(key: str):
    f = CACHE / f"{key}.json"
    if not f.exists():
        return None
    return json.loads(f.read_text(encoding="utf-8"))


def main() -> None:
    rows = []
    for i, q in enumerate(QUERY_SET):
        if q.category == "out_of_corpus":
            continue
        per_mode = {}
        for mode in MODES:
            key = f"q{i:02d}_normal_{mode}"
            data = _load(key)
            if data is None:
                per_mode[mode] = None
                continue
            claims = data["claims"]
            n = len(claims)
            sup = sum(1 for c in claims if c["verdict"] == "SUPPORTED")
            par = sum(1 for c in claims if c["verdict"] == "PARTIAL")
            uns = sum(1 for c in claims if c["verdict"] == "UNSUPPORTED")
            per_mode[mode] = {
                "refused": data["refused"],
                "n_claims": n,
                "supported": sup,
                "partial": par,
                "unsupported": uns,
                "has_unsupported": uns > 0,
                "answer_chars": len(data["answer"]),
            }
        rows.append({"idx": i, "category": q.category, "question": q.question[:50], **per_mode})

    print(f"{'idx':>3} {'category':14s} {'ff_refused':>10} {'ff_claims':>9} {'ff_unsup':>8} {'ci_refused':>10} {'ci_claims':>9} {'ci_unsup':>8}")
    for r in rows:
        ff = r.get("free_form") or {}
        ci = r.get("cite_by_id") or {}
        print(f"{r['idx']:>3} {r['category']:14s} "
              f"{str(ff.get('refused')):>10} {ff.get('n_claims',''):>9} {ff.get('unsupported',''):>8} "
              f"{str(ci.get('refused')):>10} {ci.get('n_claims',''):>9} {ci.get('unsupported',''):>8}")

    # McNemar 2x2: per-question, does >=1 unsupported claim appear under each mode
    b = c = a = d = 0  # a: both yes, b: ff yes ci no, c: ff no ci yes, d: both no
    ff_chars = []
    ci_chars = []
    both_valid = 0
    for r in rows:
        ff = r.get("free_form")
        ci = r.get("cite_by_id")
        if not ff or not ci:
            continue
        both_valid += 1
        ff_chars.append(ff["answer_chars"])
        ci_chars.append(ci["answer_chars"])
        fy, cy = ff["has_unsupported"], ci["has_unsupported"]
        if fy and cy: a += 1
        elif fy and not cy: b += 1
        elif not fy and cy: c += 1
        else: d += 1

    print(f"\nQuestions with both modes cached: {both_valid}")
    print(f"McNemar table: both-unsupported={a}, free_form-only={b}, cite_by_id-only={c}, neither={d}")
    print(f"avg answer length (chars): free_form={sum(ff_chars)/len(ff_chars):.0f}, cite_by_id={sum(ci_chars)/len(ci_chars):.0f}")

    refused_ff = sum(1 for r in rows if (r.get("free_form") or {}).get("refused"))
    refused_ci = sum(1 for r in rows if (r.get("cite_by_id") or {}).get("refused"))
    print(f"refused count (of {len(rows)} answerable): free_form={refused_ff}, cite_by_id={refused_ci}")


if __name__ == "__main__":
    main()