"""
The real eval runner for the M2 checkpoint: ties query_set, retrieval
conditions, both citation modes, and the judge into actual aggregate
numbers.

Every question runs under normal retrieval in both citation modes (broad
correctness and misattribution signal across real category diversity).
Every dissent_trap question additionally runs under oracle and ablated
conditions, since those are the questions with a verified gold case to
force in or strip out -- the clearest demonstration of H3.

Caches per (question, condition, mode), so an interruption does not lose
progress. Re-run to resume; already-cached results are reused.

Run: python -m src.eval.run_study
"""
from __future__ import annotations
import json
import sys
sys.stdout.reconfigure(encoding="utf-8")

from .. import config
from ..generation.generate import answer
from .query_set import QUERY_SET
from .conditions import normal_top, oracle_top, ablated_top
from .judge import judge_trace
from .labeled_set import case_to_cluster, resolve_relevant

CACHE = config.DATA_DIR / "study_run"
MODES = ("free_form", "cite_by_id")


def _cached(key: str, expected_question: str):
    f = CACHE / f"{key}.json"
    if not f.exists():
        return None
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if "answer" not in data or "claims" not in data:
        return None
    if data.get("question") != expected_question:
        return None  # stale cache from an earlier, differently-shaped query_set.py
    return data


def _run_one(key: str, question: str, top, mode: str) -> dict:
    cached = _cached(key, question)
    if cached is not None:
        return cached

    trace = answer(question, mode=mode, top_override=top)
    judged = judge_trace(trace, top)

    result = {
        "question": question,
        "mode": mode,
        "answer": trace.answer,
        "refused": trace.refused,
        "claims": judged,
    }
    _save(key, result)
    return result

def _save(key: str, data: dict) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / f"{key}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def main() -> None:
    mapping = case_to_cluster()
    all_results = []

    for i, q in enumerate(QUERY_SET):
        print(f"\n[{i + 1}/{len(QUERY_SET)}] ({q.category}) {q.question[:60]}...")

        top = normal_top(q.question)

        for mode in MODES:
            key = f"q{i:02d}_normal_{mode}"
            result = _run_one(key, q.question, top, mode)
            result["category"] = q.category
            result["condition"] = "normal"
            all_results.append(result)
            print(f"  [normal/{mode}] refused={result['refused']}")

        if q.category == "dissent_trap":
            gold = resolve_relevant(q, mapping)
            for cond_name, top_fn in (("oracle", oracle_top), ("ablated", ablated_top)):
                cond_top = top_fn(q.question, gold)
                for mode in MODES:
                    key = f"q{i:02d}_{cond_name}_{mode}"
                    result = _run_one(key, q.question, cond_top, mode)
                    result["category"] = q.category
                    result["condition"] = cond_name
                    all_results.append(result)
                    print(f"  [{cond_name}/{mode}] refused={result['refused']}")

    print(f"\n{'=' * 70}")
    print("AGGREGATE RESULTS")

    for mode in MODES:
        mode_rows = [r for r in all_results if r["mode"] == mode and r["condition"] == "normal"]
        answerable = [r for r in mode_rows if r["category"] != "out_of_corpus"]
        refusable = [r for r in mode_rows if r["category"] == "out_of_corpus"]

        all_claims = [c for r in answerable for c in r["claims"]]
        unsupported_rate = (
            sum(1 for c in all_claims if c["verdict"] == "UNSUPPORTED") / len(all_claims)
            if all_claims else 0.0
        )
        wrong_part = sum(1 for c in all_claims if c.get("wrong_opinion_part"))
        correct_refusals = sum(1 for r in refusable if r["refused"] is True)

        print(f"\n--- {mode} (normal condition) ---")
        print(f"  answerable questions: {len(answerable)} | claims judged: {len(all_claims)}")
        print(f"  UNSUPPORTED claim rate: {unsupported_rate:.3f}")
        print(f"  wrong_opinion_part flags: {wrong_part}")
        print(f"  correct refusals: {correct_refusals}/{len(refusable)}")

    dissent_rows = [r for r in all_results if r["category"] == "dissent_trap"]
    print(f"\n--- dissent_trap: normal vs oracle vs ablated ---")
    for cond in ("normal", "oracle", "ablated"):
        for mode in MODES:
            rows = [r for r in dissent_rows if r["condition"] == cond and r["mode"] == mode]
            for row in rows:
                wrong = sum(1 for c in row["claims"] if c.get("wrong_opinion_part"))
                print(f"  [{cond}/{mode}] {row['question'][:50]:50s} "
                      f"refused={row['refused']} wrong_opinion_part_flags={wrong}")
            if rows:
                refused_count = sum(1 for r in rows if r["refused"])
                print(f"    -> {refused_count}/{len(rows)} refused")


if __name__ == "__main__":
    main()