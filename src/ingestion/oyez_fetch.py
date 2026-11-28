"""
Fetch Oyez reference data (question presented, conclusion, facts of the case)
for every cached SCOTUS record, used as reference holdings for answer-
correctness grading.

Oyez has no documented free-text search parameter, so this matches cases
locally: pull the full case list for a given term (year) via
api.oyez.org/cases?filter=term:{year}&per_page=0, then substring-match
against the cached record's case_name, the same approach labeled_set.py
already uses for CourtListener matching.

Resumable: already-matched clusters are skipped on re-run. Test on a small
batch first (see LIMIT below) before running against the full corpus, since
the matching logic has not been validated against real Oyez data yet.
"""
from __future__ import annotations
import json
import re
import time
import urllib.request

from .. import config

OYEZ_DIR = config.DATA_DIR / "oyez"
TERM_LIST_CACHE = config.DATA_DIR / "oyez_terms"

# Set to a small number (e.g. 5) to test matching before running on everything.
# Set to None to process every cached record.
LIMIT = None


def _get(url: str, retries: int = 5) -> dict | list | None:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "amicus-research/1.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                return json.load(r)
        except Exception as e:
            print(f"    fetch failed ({e}), attempt {attempt + 1}/{retries}")
            time.sleep(2 ** attempt)
    return None


_ABBREV_EXPANSIONS = {
    r"\bcorp\b": "corporation",
    r"\bco\b": "company",
    r"\bdept\b": "department",
    r"\bservs\b": "services",
    r"\bltd\b": "limited",
    r"\binc\b": "incorporated",
    r"\bmfg\b": "manufacturing",
    r"\bassn\b": "association",
}


def _normalize_name(name: str) -> str:
    name = name.lower()
    name = re.sub(r"[^\w\s]", " ", name)
    name = re.sub(r"\s+", " ", name).strip()
    for pattern, expansion in _ABBREV_EXPANSIONS.items():
        name = re.sub(pattern, expansion, name)
    return name

def _term_cases(year: int) -> list[dict]:
    """All Oyez case stubs for a given term (year), cached locally per term."""
    TERM_LIST_CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = TERM_LIST_CACHE / f"{year}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    url = f"https://api.oyez.org/cases?filter=term:{year}&per_page=0"
    data = _get(url)
    cases = data if isinstance(data, list) else []
    cache_file.write_text(json.dumps(cases, indent=2), encoding="utf-8")
    time.sleep(1.0)
    return cases


_STOPWORDS = {"the", "of", "a", "an", "and", "et", "al", "v", "vs"}


def _tokens(name: str) -> set[str]:
    return {w for w in name.split() if w not in _STOPWORDS}


def _best_match(case_name: str, year: int) -> dict | None:
    """Try the exact year first, then +/-1 year (cases sometimes span terms)."""
    target = _normalize_name(case_name)
    target_tokens = _tokens(target)
    best_stub, best_score = None, 0.0

    for y in (year, year - 1, year + 1):
        if y is None:
            continue
        stubs = _term_cases(y)
        for stub in stubs:
            stub_name = _normalize_name(stub.get("name", ""))
            if not stub_name:
                continue
            if target in stub_name or stub_name in target:
                return stub  # exact containment, fast path
            stub_tokens = _tokens(stub_name)
            if not target_tokens or not stub_tokens:
                continue
            overlap = len(target_tokens & stub_tokens) / min(len(target_tokens), len(stub_tokens))
            if overlap > best_score:
                best_stub, best_score = stub, overlap

    return best_stub if best_score >= 0.6 else None

def fetch_oyez_for_record(record: dict) -> dict | None:
    cluster_id = record["cluster_id"]
    cache_file = OYEZ_DIR / f"{cluster_id}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    year = record.get("year")
    case_name = record.get("case_name", "")
    if not year or not case_name:
        return None

    stub = _best_match(case_name, year)
    if stub is None:
        print(f"  NO MATCH: {case_name} ({year})")
        return None

    detail = _get(stub["href"])
    time.sleep(1.0)
    if detail is None:
        return None

    out = {
        "cluster_id": cluster_id,
        "case_name": case_name,
        "oyez_name": detail.get("name", ""),
        "oyez_term": detail.get("term", ""),
        "oyez_docket": detail.get("docket_number", ""),
        "question": detail.get("question", ""),
        "conclusion": detail.get("conclusion", ""),
        "facts_of_the_case": detail.get("facts_of_the_case", ""),
    }
    OYEZ_DIR.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    paths = sorted(config.RAW_DIR.glob("*.json"))
    if LIMIT is not None:
        paths = paths[:LIMIT]
        print(f"TEST MODE: processing only {LIMIT} records. Set LIMIT = None to run all.\n")

    matched, skipped = 0, 0
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        print(f"{record['case_name']} ({record.get('year')})")
        result = fetch_oyez_for_record(record)
        if result and result.get("conclusion"):
            matched += 1
            print(f"  matched -> {result['oyez_name']} ({result['oyez_term']})")
            print(f"  conclusion: {result['conclusion'][:150]}...")
        else:
            skipped += 1

    print(f"\nMatched {matched}, skipped {skipped}, out of {len(paths)} processed.")


if __name__ == "__main__":
    main()