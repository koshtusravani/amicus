"""
One-off check: for each new doctrine/multi_case/overruled query added to
query_set.py, confirm the specific legal test or phrase the question/note
relies on actually appears in that case's majority opinion text.

Run from the project root: python verify_new_queries.py
"""
import json
import re
from pathlib import Path

RAW_DIR = Path("data/raw/scotus")

# case_name -> list of phrases that should appear somewhere in the majority
# opinion if the drafted question/note is accurate. Case-insensitive,
# substring search.
CHECKS = {
    "Harlow v. Fitzgerald": ["objective reasonableness", "clearly established"],
    "Anderson v. Creighton": ["clearly established", "objective legal reasonableness"],
    "Pearson v. Callahan": ["qualified immunity", "saucier"],
    "Daubert v. Merrell Dow Pharmaceuticals, Inc.": ["gatekeep", "reliab", "rule 702"],
    "Kumho Tire Co. v. Carmichael": ["technical", "experience-based", "gatekeeping"],
    "Batson v. Kentucky": ["prima facie", "peremptory challenge", "purposeful discrimination"],
    "Miller-El v. Cockrell": ["certificate of appealability", "batson"],
    "Mathews v. Eldridge": ["private interest", "risk of erroneous deprivation", "government's interest"],
    "Chapman v. California": ["harmless beyond a reasonable doubt"],
    "Kotteakos v. United States": ["substantial influence", "grave doubt"],
    "Mapp v. Ohio": ["exclusionary rule", "fourteenth amendment"],
    "United States v. Leon": ["good faith", "objectively reasonable"],
    "Conley v. Gibson": ["no set of facts"],
    "Bell Atlantic Corp. v. Twombly": ["retirement", "plausib", "no set of facts"],
    "Ashcroft v. Iqbal": ["plausib"],
}


def snippet_around(text: str, phrase: str, context: int = 160) -> str:
    m = re.search(re.escape(phrase), text, re.IGNORECASE)
    if not m:
        return ""
    start = max(0, m.start() - context)
    end = min(len(text), m.end() + context)
    return "..." + text[start:end].replace("\n", " ") + "..."


def main():
    by_name = {}
    for path in RAW_DIR.glob("*.json"):
        rec = json.loads(path.read_text(encoding="utf-8"))
        by_name[rec.get("case_name", "")] = rec

    for case_name, phrases in CHECKS.items():
        print(f"\n{'='*80}\n{case_name}")
        rec = by_name.get(case_name)
        if not rec:
            print("  NOT FOUND in cached corpus -- check spelling / re-check case_name")
            continue

        majority = next((o["text"] for o in rec["opinions"] if o["opinion_type"] == "majority"), None)
        if majority is None:
            majority = rec["opinions"][0]["text"] if rec["opinions"] else ""
            print("  (no 'majority' opinion_type found, using first available opinion)")

        for phrase in phrases:
            found = re.search(re.escape(phrase), majority, re.IGNORECASE)
            if found:
                print(f"  [OK]   '{phrase}' found:")
                print(f"         {snippet_around(majority, phrase)}")
            else:
                print(f"  [MISS] '{phrase}' NOT found in majority text -- check this entry")


if __name__ == "__main__":
    main()