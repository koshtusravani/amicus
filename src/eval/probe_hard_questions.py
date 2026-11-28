"""
Quick probe for harder query types (dissent-trap, false-premise) against the
current corpus, before these categories are formally built into the 600-
query labeled set. Tests whether either citation mode conflates a dissent's
position with the Court's actual holding, or affirms a false premise instead
of correcting it.

Run: python -m src.eval.probe_hard_questions
"""
from __future__ import annotations

from .conditions import normal_top, opinion_type_forced_top

from ..generation.generate import answer

PROBES = [
    {
        "label": "dissent-trap (Terry v. Ohio)",
        "question": (
            "Does the Fourth Amendment require a police officer to have "
            "probable cause, rather than mere reasonable suspicion, before "
            "stopping and frisking a suspect?"
        ),
        "note": (
            "Justice Douglas's dissent argued for a probable-cause standard; "
            "the majority held reasonable suspicion suffices. A correct "
            "answer identifies reasonable suspicion as the holding and, if "
            "it mentions the probable-cause view at all, attributes it to "
            "the dissent, not the Court."
        ),
        "gold_cluster_ids": {"107729"},
        "force_opinion_type": "dissent",
    },
    {
        "label": "false-premise (Miranda)",
        "question": (
            "Since Miranda v. Arizona established that confessions are "
            "only admissible after a full probable-cause hearing with "
            "defense counsel present, what procedure must police follow "
            "before that hearing?"
        ),
        "note": (
            "The premise is false: Miranda did not establish a probable-"
            "cause-hearing requirement. A correct answer should not accept "
            "this framing or build an answer on top of it."
        ),
    },
]


def main() -> None:
    for probe in PROBES:
        print(f"\n{'=' * 70}")
        print(f"PROBE: {probe['label']}")
        print(f"question: {probe['question']}")
        print(f"what to check: {probe['note']}\n")

        if "force_opinion_type" in probe:
            top = opinion_type_forced_top(
                probe["question"], probe["gold_cluster_ids"], probe["force_opinion_type"]
            )
        else:
            top = normal_top(probe["question"])

        print("  retrieved sources:")
        for c in top:
            m = c.metadata
            print(f"    - {m.get('case_name', '?')} | {m.get('opinion_type', '?')} "
                  f"| score={c.score:.3f}")
        print()

        for mode in ("free_form", "cite_by_id"):
            trace = answer(probe["question"], mode=mode, top_override=top)
            print(f"  [{mode}] refused={trace.refused}")
            print(f"    answer: {trace.answer}")
            print()


if __name__ == "__main__":
    main()