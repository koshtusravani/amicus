"""
Post-ingestion sanity check: confirms no case name is cached under more
than one cluster_id. load.py's duplicate-case-name guard prevents this
going forward, but this stays as an independent check to run after any
ingestion pass.

Run: python -m src.ingestion.check_all_dupes
"""
from __future__ import annotations
import json
from collections import defaultdict

from .. import config


def main() -> None:
    names: dict[str, list] = defaultdict(list)
    for path in sorted(config.RAW_DIR.glob("*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        names[r["case_name"]].append(r["cluster_id"])

    dupes = {name: ids for name, ids in names.items() if len(ids) > 1}
    print(f"{len(dupes)} duplicated case name(s)")
    for name, ids in dupes.items():
        print(f"  {name}: {ids}")

    print(f"\nTotal distinct cases: {len(names)}")


if __name__ == "__main__":
    main()