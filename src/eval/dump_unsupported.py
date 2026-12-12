"""
Prints every UNSUPPORTED claim from the cached normal/free_form study_run
results, for manual review of the judge's reasoning on each one.

Run: python -m src.eval.dump_unsupported
"""
from __future__ import annotations
import json

from .. import config

CACHE = config.DATA_DIR / "study_run"


def main() -> None:
    for path in sorted(CACHE.glob("q*_normal_free_form.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for claim in data["claims"]:
            if claim["verdict"] == "UNSUPPORTED":
                print(f"--- {path.name} ---")
                print(f"question: {data['question']}")
                print(f"claim text: {claim['text']}")
                print(f"source_ids: {claim['source_ids']}")
                print(f"reasoning: {claim['reasoning']}")
                print()


if __name__ == "__main__":
    main()