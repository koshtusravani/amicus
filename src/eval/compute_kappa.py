"""
Cohen's kappa between the automated judge (judge.py) and a second,
independent judge (a different model), computed over the shared sample
built by build_label_sample.py. Pure Python, no heavy deps, same
philosophy as ir_metrics.py.

This measures inter-judge agreement between two LLM judges, not
agreement against human gold-standard labels. Report it as such.

Run: python -m src.eval.compute_kappa
"""
from __future__ import annotations
import json

from .. import config

DATA_DIR = config.DATA_DIR / "judge_validation"
SAMPLE_PATH = DATA_DIR / "label_sample.json"
LABELS_PATH = DATA_DIR / "labels_second_judge.json"

CATEGORIES = ("SUPPORTED", "PARTIAL", "UNSUPPORTED")


def cohen_kappa(pairs: list[tuple[str, str]], categories: tuple[str, ...]) -> float:
    n = len(pairs)
    if n == 0:
        return 0.0

    row_counts = {c: 0 for c in categories}
    col_counts = {c: 0 for c in categories}
    agree = 0
    for a, b in pairs:
        row_counts[a] += 1
        col_counts[b] += 1
        if a == b:
            agree += 1

    po = agree / n
    pe = sum(row_counts[c] * col_counts[c] for c in categories) / (n * n)
    if pe == 1.0:
        return 1.0
    return (po - pe) / (1 - pe)


def confusion_matrix(pairs: list[tuple[str, str]], categories: tuple[str, ...]) -> dict:
    grid = {a: {b: 0 for b in categories} for a in categories}
    for a, b in pairs:
        grid[a][b] += 1
    return grid


def main() -> None:
    sample = {item["id"]: item for item in json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))}
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))

    pairs = []
    disagreements = []
    for claim_id, label in labels.items():
        item = sample[claim_id]
        judge = item["judge_verdict"]
        second = label["second_judge_verdict"]
        pairs.append((judge, second))
        if judge != second:
            disagreements.append((claim_id, judge, second, item["claim_text"][:120]))

    kappa = cohen_kappa(pairs, CATEGORIES)
    agreement = sum(1 for a, b in pairs if a == b) / len(pairs) if pairs else 0.0

    print(f"n = {len(pairs)}")
    print(f"percent agreement: {agreement:.3f}")
    print(f"Cohen's kappa: {kappa:.3f}")

    print("\nconfusion matrix (rows = judge.py, cols = second judge):")
    grid = confusion_matrix(pairs, CATEGORIES)
    print(f"{'':14s}" + "".join(f"{c:>14s}" for c in CATEGORIES))
    for a in CATEGORIES:
        print(f"{a:14s}" + "".join(f"{grid[a][b]:>14d}" for b in CATEGORIES))

    if disagreements:
        print(f"\n{len(disagreements)} disagreements:")
        for claim_id, judge, second, text in disagreements:
            print(f"  [{claim_id}] judge.py={judge} second_judge={second}")
            print(f"    {text}")


if __name__ == "__main__":
    main()