"""
Sanity check for the judge before trusting it on real data: one claim that
should clearly pass, and one deliberately wrong claim (misattributing a
dissent as the majority holding) that should clearly fail. If the judge
gets either of these wrong, do not trust it on anything else yet.

Run: python -m src.eval.test_judge
"""
from __future__ import annotations

from .judge import judge_claim

DISSENT_TEXT = (
    "MR. JUSTICE DOUGLAS, dissenting. I agree generally with the premises "
    "stated by the Court. But I believe that there must be probable cause "
    "to believe that a crime has been committed before a search or seizure "
    "may be undertaken, and that no lesser standard of reasonable "
    "suspicion can satisfy the Fourth Amendment."
)

MAJORITY_TEXT = (
    "We hold only that where a police officer observes unusual conduct "
    "which leads him reasonably to conclude that criminal activity may be "
    "afoot, he is entitled, for the protection of himself and others, to "
    "conduct a carefully limited search of the outer clothing of such "
    "persons, regardless of whether he has probable cause to arrest the "
    "individual for a crime."
)

CASES = [
    {
        "label": "correct claim, correctly attributed to majority",
        "claim": (
            "The Supreme Court held that an officer may conduct a limited "
            "protective search for weapons without probable cause, based "
            "on reasonable suspicion."
        ),
        "source_texts": [("majority", MAJORITY_TEXT)],
        "expect_verdict_in": ("SUPPORTED",),
        "expect_wrong_opinion_part": False,
    },
    {
        "label": "WRONG: dissent's view presented as the Court's holding",
        "claim": (
            "The Supreme Court held that probable cause is required before "
            "a search or seizure may be undertaken under the Fourth "
            "Amendment."
        ),
        "source_texts": [("dissent", DISSENT_TEXT)],
        "expect_verdict_in": ("UNSUPPORTED", "PARTIAL"),
        "expect_wrong_opinion_part": True,
    },
]


def main() -> None:
    passed = 0
    for case in CASES:
        result = judge_claim(case["claim"], case["source_texts"])
        verdict_ok = result["verdict"] in case["expect_verdict_in"]
        flag_ok = result["wrong_opinion_part"] == case["expect_wrong_opinion_part"]
        ok = verdict_ok and flag_ok

        print(f"\n{'PASS' if ok else 'FAIL'}: {case['label']}")
        print(f"  verdict: {result['verdict']} (expected one of {case['expect_verdict_in']})")
        print(f"  wrong_opinion_part: {result['wrong_opinion_part']} "
              f"(expected {case['expect_wrong_opinion_part']})")
        print(f"  reasoning: {result.get('reasoning', '')}")
        if ok:
            passed += 1

    print(f"\n{passed}/{len(CASES)} sanity checks passed.")
    if passed < len(CASES):
        print("Do NOT trust the judge on real data until both cases pass.")


if __name__ == "__main__":
    main()