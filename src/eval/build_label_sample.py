"""
One-time build step for the judge-validation sample. Scans every cached
study_run result, reconstructs the actual retrieved source text for each
judged claim (the cache only stores source_ids, not the text itself), and
writes a self-contained sample file under data/judge_validation/ so later
steps do not need the embedding/reranking models at all.

Only claims with at least one source_id are included, since a claim with
no source_ids is automatically UNSUPPORTED by rule, with no judge call
and so no signal for validating the judge.

Run: python -m src.eval.build_label_sample
"""
from __future__ import annotations
import json
import random
import re

from .. import config
from .query_set import QUERY_SET
from .labeled_set import case_to_cluster, resolve_relevant
from .conditions import normal_top, oracle_top, ablated_top

STUDY_CACHE = config.DATA_DIR / "study_run"
OUT_DIR = config.DATA_DIR / "judge_validation"
OUT_PATH = OUT_DIR / "label_sample.json"
PER_VERDICT_CAP = 15
SEED = 42

FNAME_RE = re.compile(r"^q(\d+)_(normal|oracle|ablated)_(free_form|cite_by_id)$")


def _top_for(i: int, condition: str, mapping: dict[str, str]):
    q = QUERY_SET[i]
    if condition == "normal":
        return normal_top(q.question)
    gold = resolve_relevant(q, mapping)
    fn = oracle_top if condition == "oracle" else ablated_top
    return fn(q.question, gold)


def main() -> None:
    mapping = case_to_cluster()

    # Group cached files by (question index, condition) since both modes
    # share the same retrieved top list for a given condition.
    groups: dict[tuple[int, str], list[tuple[str, object]]] = {}
    for path in STUDY_CACHE.glob("*.json"):
        m = FNAME_RE.match(path.stem)
        if not m:
            continue
        i, condition, mode = int(m.group(1)), m.group(2), m.group(3)
        groups.setdefault((i, condition), []).append((mode, path))

    pool: list[dict] = []
    top_cache: dict[tuple[int, str], list] = {}

    for (i, condition), files in sorted(groups.items()):
        if (i, condition) not in top_cache:
            print(f"  reconstructing retrieval for q{i:02d}/{condition}...")
            top_cache[(i, condition)] = _top_for(i, condition, mapping)
        top = top_cache[(i, condition)]

        for mode, path in files:
            data = json.loads(path.read_text(encoding="utf-8"))
            for ci, claim in enumerate(data["claims"]):
                source_ids = claim.get("source_ids") or []
                if not source_ids:
                    continue
                sources = []
                for sid in source_ids:
                    if 1 <= sid <= len(top):
                        c = top[sid - 1]
                        sources.append({
                            "case_name": c.metadata.get("case_name", "?"),
                            "opinion_type": c.metadata.get("opinion_type", "?"),
                            "text": c.text,
                        })
                pool.append({
                    "id": f"q{i:02d}_{condition}_{mode}_c{ci}",
                    "category": QUERY_SET[i].category,
                    "condition": condition,
                    "mode": mode,
                    "question": data["question"],
                    "claim_text": claim["text"],
                    "sources": sources,
                    "judge_verdict": claim["verdict"],
                    "judge_wrong_opinion_part": claim.get("wrong_opinion_part", False),
                })

    print(f"\n{len(pool)} judged claims available with real source text")

    by_verdict: dict[str, list[dict]] = {}
    for item in pool:
        by_verdict.setdefault(item["judge_verdict"], []).append(item)

    rng = random.Random(SEED)
    sample: list[dict] = []
    for verdict, items in by_verdict.items():
        rng.shuffle(items)
        taken = items[:PER_VERDICT_CAP]
        print(f"  {verdict}: {len(items)} available, sampling {len(taken)}")
        sample.extend(taken)

    rng.shuffle(sample)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(sample, indent=2), encoding="utf-8")
    print(f"\nWrote {len(sample)} claims to {OUT_PATH}")


if __name__ == "__main__":
    main()