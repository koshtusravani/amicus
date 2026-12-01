"""
Removes CourtListener's synthetic "combined-opinion" entries, which are
pure syllabus/header boilerplate (not real holding text), from both the
cached raw JSON records and the Chroma index. Detected reliably by the
opinion's own id equaling its cluster_id, a pattern specific to this
synthetic entry, confirmed by directly inspecting real text content.

This is a purely local fix: no CourtListener API calls needed, since the
real opinion text is already safely cached. Run this once after applying
the load.py fix, then re-run chunk/index as usual.

Run: python -m src.ingestion.clean_combined_opinions
"""
from __future__ import annotations
import json

from .. import config
from .index import get_collection

_SYLLABUS_MARKERS = ("(Slip Opinion)", "Syllabus\n", "NOTE: Where it is feasible")


def _is_syllabus(text: str) -> bool:
    head = text[:500]
    return any(marker in head for marker in _SYLLABUS_MARKERS)


def clean_raw_records() -> int:
    cleaned = 0
    for path in sorted(config.RAW_DIR.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        cluster_id = record["cluster_id"]

        before = len(record["opinions"])
        kept = [
            op for op in record["opinions"]
            if op["opinion_id"] != cluster_id and not _is_syllabus(op["text"])
            ]

        if len(kept) < before:
            # safety check: never strip every opinion from a record
            if not kept:
                print(f"  SKIPPED {record['case_name']}: would remove its only opinion")
                continue
            record["opinions"] = kept
            path.write_text(json.dumps(record, indent=2), encoding="utf-8")
            print(f"  cleaned {record['case_name']} (cluster {cluster_id}): "
                  f"{before} -> {len(kept)} opinions")
            cleaned += 1
    return cleaned


def clean_chroma_index() -> int:
    coll = get_collection()
    all_ids = coll.get(include=[])["ids"]

    stale_ids = []
    for cid in all_ids:
        parts = cid.split("-")
        if len(parts) >= 2 and parts[0] == parts[1]:
            stale_ids.append(cid)

    if stale_ids:
        coll.delete(ids=stale_ids)
    return len(stale_ids)


def main() -> None:
    print("Cleaning cached raw JSON records...")
    n_records = clean_raw_records()
    print(f"\n{n_records} records cleaned.\n")

    print("Cleaning Chroma index of stale combined-opinion chunks...")
    n_chunks = clean_chroma_index()
    print(f"{n_chunks} stale chunks deleted from the index.")

    print("\nNext: re-run 'python -m src.ingestion.index' to pick up any "
          "chunking differences from the now-cleaned raw records.")


if __name__ == "__main__":
    main()