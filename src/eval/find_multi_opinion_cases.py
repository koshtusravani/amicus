"""
Lists every cached case that has more than one opinion type (a dissent
and/or concurrence alongside the majority), so new dissent-trap and
opinion-part questions can be written against real, checkable text
instead of recalled-from-memory case facts.

Run: python -m src.eval.find_multi_opinion_cases
"""
from __future__ import annotations
import json

from .. import config


def main() -> None:
    multi_opinion = []

    for path in sorted(config.RAW_DIR.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        types = [op["opinion_type"] for op in record["opinions"]]
        distinct = set(types)
        if len(distinct) > 1:
            multi_opinion.append((record["case_name"], record["cluster_id"], types))

    print(f"{len(multi_opinion)} of {len(list(config.RAW_DIR.glob('*.json')))} "
          f"cached cases have more than one opinion type:\n")

    for case_name, cluster_id, types in multi_opinion:
        print(f"  {case_name} (cluster {cluster_id}): {types}")

    print(f"\nTo write a new dissent-trap or opinion-part question, pick one of the "
          f"cases above, then read its actual dissent/concurrence text before writing "
          f"the question -- e.g.:")
    print(f"  python -c \"import json; r=json.load(open('data/raw/scotus/<cluster_id>.json')); "
          f"[print(o['opinion_type'], ':', o['text'][:500]) for o in r['opinions']]\"")


if __name__ == "__main__":
    main()