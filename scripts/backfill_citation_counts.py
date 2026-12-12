"""
One-off backfill: recovers each cached case's CourtListener citation count
(citeCount) by re-paginating the same search endpoint load.py used for
ingestion (order_by=citeCount desc), without re-fetching any opinion text.

This does NOT modify the existing cached records in data/raw/scotus/ -- it
writes a separate side file, data/raw/citation_counts.json, mapping
cluster_id -> citeCount, so nothing that already works can break.

Run from the project root: python scripts/backfill_citation_counts.py
"""
from __future__ import annotations
import json
import sys
import time
import urllib.parse
from pathlib import Path

# running this as a plain script (not `python -m`) only puts this file's own
# folder on sys.path, so add the project root (one level up from scripts/)
# before importing anything under src/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.ingestion.load import _get  # reuse the same rate-limit-aware GET


def main() -> None:
    cached_ids = {
        int(p.stem) for p in config.RAW_DIR.glob("*.json")
    }
    print(f"{len(cached_ids)} cached cluster_ids to match")

    params = urllib.parse.urlencode(
        {"type": "o", "court": config.CL_COURT, "order_by": config.CL_ORDER_BY}
    )
    url = f"{config.CL_BASE}/search/?{params}"

    counts: dict[int, int] = {}
    seen_keys_printed = False
    pages = 0

    while url and len(counts) < len(cached_ids):
        page = _get(url)
        pages += 1
        for res in page.get("results", []):
            cid = res.get("cluster_id")
            if not seen_keys_printed:
                print("Sample result keys:", sorted(res.keys()))
                print("Sample citeCount-ish fields:",
                      {k: v for k, v in res.items() if "cite" in k.lower()})
                seen_keys_printed = True
            if cid in cached_ids and cid not in counts:
                cite_count = res.get("citeCount")
                counts[cid] = cite_count
        url = page.get("next")
        time.sleep(config.CL_SLEEP)
        print(f"  page {pages}: matched {len(counts)}/{len(cached_ids)} so far")

    missing = cached_ids - set(counts.keys())
    out_path = config.RAW_DIR.parent / "citation_counts.json"
    out_path.write_text(json.dumps(counts, indent=2), encoding="utf-8")

    print(f"\nWrote {len(counts)} citation counts to {out_path}")
    if missing:
        print(f"{len(missing)} cached cases NOT found in this search sweep "
              f"(likely sorted further down, or ingested via a different path): {sorted(missing)[:10]}...")

    if counts:
        vals = sorted(counts.values())
        n = len(vals)
        median = vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2
        print(f"citeCount range: min={vals[0]}, median={median}, max={vals[-1]}")


if __name__ == "__main__":
    main()