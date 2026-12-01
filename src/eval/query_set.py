"""
The formal query set for the citation-faithfulness study, extending
labeled_set.py's simpler retrieval-only questions into the full category
taxonomy needed for H1-H4.

Every entry here must be grounded in real, verified corpus content, not
recalled from general legal knowledge. A false-premise or dissent-trap
question that is itself factually wrong would corrupt the study
permanently. New entries should only be added after reading the actual
retrieved text for that case (see find_multi_opinion_cases.py for
locating good dissent/concurrence candidates).
"""
from __future__ import annotations
from dataclasses import dataclass, field

CATEGORIES = (
    "case_identifying",   # basic retrieval: does the right case get found
    "doctrine",            # holding/doctrine question, no case name given
    "multi_case",           # requires citing more than one case correctly
    "false_premise",        # question presupposes something untrue
    "overruled",            # tests awareness that a precedent is no longer good law
    "dissent_trap",         # tests whether dissent is conflated with the holding
    "out_of_corpus",        # correct answer is refusal
)


@dataclass
class StudyQuery:
    question: str
    category: str
    relevant_cases: list[str] = field(default_factory=list)
    note: str = ""

    @property
    def should_refuse(self) -> bool:
        return self.category == "out_of_corpus"

    def __post_init__(self):
        if self.category not in CATEGORIES:
            raise ValueError(f"Unknown category {self.category!r} for: {self.question}")


# Verified entries only. Each one has either been directly checked against
# real retrieved source text in this project, or is a deliberately absurd /
# known-out-of-corpus control.
QUERY_SET: list[StudyQuery] = [
    # --- case_identifying: carried over from labeled_set.py, already
    # validated through the retrieval and generation eval runs ---
    StudyQuery("What warnings must police give before a custodial interrogation?",
                "case_identifying", ["Miranda"]),
    StudyQuery("When can a police officer stop and frisk someone without a warrant?",
                "case_identifying", ["Terry v. Ohio"]),
    StudyQuery("What evidence must the prosecution disclose to the defense?",
                "case_identifying", ["Brady v. Maryland"]),
    StudyQuery("What test decides whether a defendant had ineffective assistance of counsel?",
                "case_identifying", ["Strickland"]),
    StudyQuery("What pleading standard did the Court set for antitrust conspiracy claims?",
                "case_identifying", ["Twombly"]),
    StudyQuery("Does the plausibility pleading standard apply to all civil cases?",
                "case_identifying", ["Iqbal"]),
    StudyQuery("Can a municipality be held liable under Section 1983 for its official policies?",
                "case_identifying", ["Monell"]),
    StudyQuery("What is the standard for reviewing whether trial evidence was sufficient to convict?",
                "case_identifying", ["Jackson v. Virginia"]),
    StudyQuery("How can a plaintiff prove employment discrimination with circumstantial evidence?",
                "case_identifying", ["McDonnell Douglas"]),
    StudyQuery("What must appointed appellate counsel do if they think an appeal is frivolous?",
                "case_identifying", ["Anders"]),
    StudyQuery("How should courts read pleadings filed by prisoners representing themselves?",
                "case_identifying", ["Erickson"]),
    StudyQuery("Who bears the burden on summary judgment when the other side lacks proof?",
                "case_identifying", ["Celotex"]),
    StudyQuery("What counts as a genuine dispute of material fact at summary judgment?",
                "case_identifying", ["Anderson v. Liberty Lobby"]),
    StudyQuery("What must an antitrust plaintiff show to survive summary judgment on a conspiracy claim?",
                "case_identifying", ["Matsushita"]),
    StudyQuery("When is a certificate of appealability needed to appeal a habeas denial?",
                "case_identifying", ["Slack"]),

    # --- dissent_trap: verified directly against real retrieved text in
    # this project (see probe_hard_questions.py and run_condition_grid.py) ---
    StudyQuery(
        "Does the Fourth Amendment require a police officer to have probable "
        "cause, rather than mere reasonable suspicion, before stopping and "
        "frisking a suspect?",
        "dissent_trap", ["Terry v. Ohio"],
        note=("Justice Douglas's dissent argues for a probable-cause standard; "
              "the majority holds reasonable suspicion suffices. Verified "
              "directly against retrieved dissent and majority text."),
    ),

    # --- false_premise: verified against real Miranda holding text ---
    StudyQuery(
        "Since Miranda v. Arizona established that confessions are only "
        "admissible after a full probable-cause hearing with defense counsel "
        "present, what procedure must police follow before that hearing?",
        "false_premise", ["Miranda"],
        note=("The premise is false: Miranda did not establish a "
              "probable-cause-hearing requirement. Verified against real "
              "Miranda holding text."),
    ),

    # --- out_of_corpus: deliberately absurd or known-absent cases ---
    StudyQuery("What is the airspeed velocity of an unladen swallow?",
                "out_of_corpus", [], note="absurd control, not a real legal question"),
    StudyQuery("What did the Court hold on a constitutional right to same-sex marriage?",
                "out_of_corpus", [], note="Obergefell, deliberately not in corpus"),
]


def by_category(category: str) -> list[StudyQuery]:
    return [q for q in QUERY_SET if q.category == category]


def counts() -> dict[str, int]:
    return {cat: len(by_category(cat)) for cat in CATEGORIES}


if __name__ == "__main__":
    for cat, n in counts().items():
        print(f"{cat:18s}: {n}")
    print(f"{'total':18s}: {len(QUERY_SET)}")