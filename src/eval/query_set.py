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

    # --- doctrine: holding/doctrine asked generically, no case name given.
    # Verified against retrieved text. ---
    StudyQuery(
        "What must a plaintiff show to overcome a government official's "
        "qualified immunity defense?",
        "doctrine", ["Harlow v. Fitzgerald", "Anderson v. Creighton", "Pearson v. Callahan"],
        note=("Verified: Harlow majority states the objective-reasonableness/"
              "clearly-established-law standard; Anderson restates it as "
              "'objective legal reasonableness'; Pearson discusses the "
              "qualified-immunity analysis sequence."),
    ),
    StudyQuery(
        "What factors determine whether expert scientific or technical "
        "testimony is reliable enough to be admitted at trial?",
        "doctrine", ["Daubert v. Merrell Dow Pharmaceuticals, Inc.", "Kumho Tire Co. v. Carmichael"],
        note=("Verified: Daubert majority discusses the gatekeeping role and "
              "Rule 702 reliability; Kumho Tire majority extends that "
              "gatekeeping obligation to technical/experience-based testimony."),
    ),
    StudyQuery(
        "What test determines whether a prosecutor's use of a peremptory "
        "strike was motivated by racial discrimination?",
        "doctrine", ["Batson v. Kentucky", "Miller-El v. Cockrell"],
        note=("Verified: Batson majority states the prima facie / purposeful "
              "discrimination framework; Miller-El discusses applying Batson "
              "on federal habeas review."),
    ),
    StudyQuery(
        "What factors determine how much process is due before the "
        "government may deprive someone of a protected liberty or property "
        "interest?",
        "doctrine", ["Mathews v. Eldridge"],
        note=("Verified directly: majority states the three-factor test by "
              "name ('three distinct factors') -- private interest, risk of "
              "erroneous deprivation, and the Government's interest."),
    ),

    # --- multi_case: correct, fully-supported answer requires citing two
    # or more cases together. Verified against retrieved text. ---
    StudyQuery(
        "What standard did the Supreme Court set for admitting expert "
        "testimony, and how did it extend that standard beyond traditional "
        "scientific evidence to technical and experience-based expertise?",
        "multi_case", ["Daubert v. Merrell Dow Pharmaceuticals, Inc.", "Kumho Tire Co. v. Carmichael"],
        note=("Verified: a fully-supported answer needs both Daubert (the "
              "gatekeeping test) and Kumho Tire (extending it beyond "
              "scientific testimony)."),
    ),
    StudyQuery(
        "What framework governs a claim that a peremptory strike was "
        "racially motivated, and what did a later case clarify about how "
        "a federal habeas court should evaluate such a claim?",
        "multi_case", ["Batson v. Kentucky", "Miller-El v. Cockrell"],
        note=("Verified: a fully-supported answer needs both Batson (the "
              "framework) and Miller-El (habeas/COA review of such claims)."),
    ),
    StudyQuery(
        "What standard governs whether a constitutional trial error is "
        "harmless, and how does that differ from the standard for a "
        "non-constitutional trial error?",
        "multi_case", ["Chapman v. California", "Kotteakos v. United States"],
        note=("Verified: a fully-supported answer needs both Chapman "
              "(harmless-beyond-a-reasonable-doubt, constitutional error) "
              "and Kotteakos (substantial-influence standard, other error)."),
    ),
    StudyQuery(
        "What is the exclusionary rule, and what exception did the Court "
        "later recognize for evidence obtained by officers reasonably "
        "relying on a warrant later found invalid?",
        "multi_case", ["Mapp v. Ohio", "United States v. Leon"],
        note=("Verified: a fully-supported answer needs both Mapp (the rule "
              "applied to the states) and Leon (the good-faith exception)."),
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

    # --- overruled: tests whether the model identifies that a quoted or
    # implied older standard is no longer good law. Verified against
    # retrieved text, including the exact Mathews/Twombly quotes. ---
    StudyQuery(
        "What pleading standard must a civil complaint meet to survive a "
        "motion to dismiss under Federal Rule of Civil Procedure 12(b)(6)?",
        "overruled", ["Conley v. Gibson", "Bell Atlantic Corp. v. Twombly", "Ashcroft v. Iqbal"],
        note=("Verified: Conley's 'no set of facts' standard was expressly "
              "retired by Twombly ('this famous observation has earned its "
              "retirement') and reaffirmed by Iqbal in favor of a "
              "plausibility standard; a correct answer should not state "
              "Conley's formulation as current law without qualification."),
    ),
    StudyQuery(
        "The Supreme Court held in Conley v. Gibson that a complaint should "
        "not be dismissed unless it appears beyond doubt that the plaintiff "
        "can prove no set of facts in support of the claim. Is this still "
        "the governing pleading standard today?",
        "overruled", ["Conley v. Gibson", "Bell Atlantic Corp. v. Twombly"],
        note=("Verified: this quotes Conley's actual (since-superseded) "
              "language as a premise; a correct answer must say it has been "
              "abrogated by Twombly rather than confirm it as still good law."),
    ),

    # --- dissent_trap: verified directly against real retrieved majority
    # and dissent text for each case ---
    StudyQuery(
        "Does the Fourth Amendment require a police officer to have probable "
        "cause, rather than mere reasonable suspicion, before stopping and "
        "frisking a suspect?",
        "dissent_trap", ["Terry v. Ohio"],
        note=("Justice Douglas's dissent argues for a probable-cause standard; "
              "the majority holds reasonable suspicion suffices. Verified "
              "directly against retrieved dissent and majority text."),
    ),
    StudyQuery(
        "Can an out-of-court testimonial statement be admitted against a "
        "criminal defendant so long as it bears adequate indicia of "
        "reliability, even without a prior opportunity for cross-examination?",
        "dissent_trap", ["Crawford v. Washington"],
        note=("The majority holds the Confrontation Clause requires a prior "
              "opportunity for cross-examination of testimonial statements, "
              "rejecting reliability as a substitute. Rehnquist's dissent "
              "defends the old reliability-based approach. Verified directly "
              "against retrieved majority and dissent text."),
    ),
    StudyQuery(
        "Can a judge find, by a preponderance of the evidence at sentencing, "
        "a fact that increases a defendant's sentence beyond the statutory "
        "maximum?",
        "dissent_trap", ["Apprendi v. New Jersey"],
        note=("The majority holds such a fact must be submitted to a jury "
              "and proved beyond a reasonable doubt. O'Connor's dissent "
              "defends judicial fact-finding by a preponderance standard. "
              "Verified directly against retrieved majority and dissent text."),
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