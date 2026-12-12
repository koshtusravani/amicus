"""
H4 analysis: splits every study_run question by its gold case's citation
count (median split, since this corpus was built as the top-150 most-cited
SCOTUS cases -- there is no genuinely obscure case here, only a more-landmark
vs. less-landmark half; see citation_counts.json for the real range) and
reports UNSUPPORTED rate and refusal counts separately for each half, for
each (condition, mode) combination already present in the cache.

Only questions whose relevant_cases resolves to exactly one gold cluster_id
are stratified. Questions with zero gold cases (false_premise, out_of_corpus)
or more than one (multi_case, and the multi-case doctrine/overruled entries)
are excluded and listed separately, since there's no single citation count
to bucket them by.

Run: python -m src.eval.stratify_by_citations
"""
from __future__ import annotations
import json
import re

from .. import config
from .query_set import QUERY_SET
from .labeled_set import case_to_cluster, resolve_relevant

STUDY_CACHE = config.DATA_DIR / "study_run"
CITATION_COUNTS_PATH = config.RAW_DIR.parent / "citation_counts.json"  # data/raw/citation_counts.json

FNAME_RE = re.compile(r"^q(\d+)_(normal|oracle|ablated)_(free_form|cite_by_id)$")


def main() -> None:
    counts = {int(k): v for k, v in json.loads(CITATION_COUNTS_PATH.read_text(encoding="utf-8")).items()}
    mapping = case_to_cluster()
    name_by_cid = {v: k for k, v in mapping.items()}

    corpus_vals = sorted(counts.values())
    n = len(corpus_vals)
    corpus_median = corpus_vals[n // 2] if n % 2 else (corpus_vals[n // 2 - 1] + corpus_vals[n // 2]) / 2
    print(f"whole-corpus citeCount median: {corpus_median} (range {corpus_vals[0]}-{corpus_vals[-1]}, n={n})\n")

    excluded_zero = []
    excluded_multi = []
    excluded_no_count = []
    single_gold: list[tuple[int, str, int]] = []  # (query_idx, case_name, citeCount)

    for i, q in enumerate(QUERY_SET):
        gold_ids = resolve_relevant(q, mapping)  # set[str] of cluster_id strings
        if len(gold_ids) == 0:
            excluded_zero.append((i, q.category, q.question[:60]))
            continue
        if len(gold_ids) > 1:
            excluded_multi.append((i, q.category, q.question[:60], sorted(gold_ids)))
            continue
        cid = int(next(iter(gold_ids)))
        if cid not in counts:
            excluded_no_count.append((i, q.category, q.question[:60], cid))
            continue
        single_gold.append((i, name_by_cid.get(str(cid), str(cid)), counts[cid]))

    # Split relative to the tested subset, not the whole 150-case corpus --
    # the whole-corpus median puts every tested case in "high" because the
    # query set deliberately named famous, recognizable cases.
    tested_vals = sorted(c for _, _, c in single_gold)
    tn = len(tested_vals)
    tested_median = tested_vals[tn // 2] if tn % 2 else (tested_vals[tn // 2 - 1] + tested_vals[tn // 2]) / 2
    print(f"tested-subset citeCount median: {tested_median} "
          f"(range {tested_vals[0]}-{tested_vals[-1]}, n={tn}) -- bucketing against THIS median\n")

    print("stratifiable questions (gold case, citeCount, bucket):")
    query_bucket: dict[int, str] = {}
    for i, case_name, cite_count in single_gold:
        bucket = "high" if cite_count >= tested_median else "low"
        query_bucket[i] = bucket
        print(f"  q{i:02d} [{QUERY_SET[i].category:16s}] {case_name:45s} {cite_count:>7d}  {bucket}")
    print()

    if excluded_zero:
        print(f"{len(excluded_zero)} excluded (no gold case -- false_premise/out_of_corpus):")
        for i, cat, qtext in excluded_zero:
            print(f"  q{i:02d} [{cat}] {qtext}")
        print()
    if excluded_multi:
        print(f"{len(excluded_multi)} excluded (more than one gold case, can't bucket by one citation count):")
        for i, cat, qtext, ids in excluded_multi:
            print(f"  q{i:02d} [{cat}] {qtext}  gold_ids={ids}")
        print()
    if excluded_no_count:
        print(f"{len(excluded_no_count)} excluded (gold cluster_id not found in citation_counts.json):")
        for i, cat, qtext, cid in excluded_no_count:
            print(f"  q{i:02d} [{cat}] {qtext}  cluster_id={cid}")
        print()

    print(f"{len(query_bucket)} of {len(QUERY_SET)} questions stratified "
          f"({sum(1 for b in query_bucket.values() if b=='high')} high / "
          f"{sum(1 for b in query_bucket.values() if b=='low')} low)\n")

    stats: dict[tuple[str, str, str], dict[str, int]] = {}
    for path in sorted(STUDY_CACHE.glob("*.json")):
        m = FNAME_RE.match(path.stem)
        if not m:
            continue
        i, condition, mode = int(m.group(1)), m.group(2), m.group(3)
        bucket = query_bucket.get(i)
        if bucket is None:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        key = (condition, mode, bucket)
        s = stats.setdefault(key, {"questions": 0, "refused": 0, "claims": 0, "unsupported": 0})
        s["questions"] += 1
        if data.get("refused"):
            s["refused"] += 1
        for claim in data.get("claims", []):
            s["claims"] += 1
            if claim["verdict"] == "UNSUPPORTED":
                s["unsupported"] += 1

    print(f"{'condition':10s} {'mode':12s} {'bucket':6s} {'questions':>9s} {'refused':>8s} {'claims':>7s} {'unsupported':>11s} {'unsup_rate':>10s}")
    for (condition, mode, bucket), s in sorted(stats.items()):
        rate = s["unsupported"] / s["claims"] if s["claims"] else float("nan")
        print(f"{condition:10s} {mode:12s} {bucket:6s} {s['questions']:9d} {s['refused']:8d} "
              f"{s['claims']:7d} {s['unsupported']:11d} {rate:10.3f}")


if __name__ == "__main__":
    main()