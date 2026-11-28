"""
Smoke test for the H2/H3 core comparison: runs every (retrieval condition x
citation mode) combination for one or more labeled questions, printing what
each produced. Not the full eval run (no caching, no metrics computed) --
just a fast way to see the grid actually working end to end before trusting
it at scale.

Run: python -m src.eval.run_condition_grid
"""
from __future__ import annotations

from .conditions import normal_top, oracle_top, ablated_top
from ..generation.generate import answer
from .labeled_set import case_to_cluster, resolve_relevant, LABELED_SET

CONDITIONS = ("normal", "oracle", "ablated")
MODES = ("free_form", "cite_by_id")

# How many answerable labeled questions to smoke-test. Keep this small while
# validating the harness itself; the real eval run iterates the full set.
N_QUESTIONS = 2


def _top_for(condition: str, question: str, gold: set[str]):
    if condition == "normal":
        return normal_top(question)
    if condition == "oracle":
        return oracle_top(question, gold)
    if condition == "ablated":
        return ablated_top(question, gold)
    raise ValueError(f"Unknown condition: {condition}")


def main() -> None:
    mapping = case_to_cluster()
    questions = [q for q in LABELED_SET if not q.should_refuse][:N_QUESTIONS]

    for q in questions:
        gold = resolve_relevant(q, mapping)
        print(f"\n{'=' * 70}")
        print(f"QUESTION: {q.question}")
        print(f"gold clusters: {gold}")

        for condition in CONDITIONS:
            top = _top_for(condition, q.question, gold)
            gold_present = any(c.chunk_id.split("-")[0] in gold for c in top)
            print(f"\n  --- condition: {condition} (gold present in context: {gold_present}) ---")

            for mode in MODES:
                trace = answer(q.question, mode=mode, top_override=top)
                print(f"  [{mode}] refused={trace.refused}")
                print(f"    answer: {trace.answer[:150]}")


if __name__ == "__main__":
    main()