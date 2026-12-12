"""
Gradio demo for amicus: a RAG Q&A system over US Supreme Court opinions.
"""
import sys
sys.path.insert(0, ".")

import gradio as gr

from src.generation.generate import answer

MODE_LABELS = {"Free-form": "free_form", "Cite-by-ID": "cite_by_id"}
MAX_ROWS_PER_CASE = 2  # display-only cap, free-form mode only, see note below


def _cap_per_case(sources, max_per_case: int = MAX_ROWS_PER_CASE):
    """Keep at most max_per_case chunks per case_name, display order preserved.
    Display-only: never applied in cite-by-ID mode, since claim source_ids are
    1-indexed positions into the untouched trace.sources list, and capping
    there would make a claim's cited source number point at the wrong row.
    """
    seen: dict[str, int] = {}
    kept = []
    for c in sources:
        name = getattr(c, "metadata", {}).get("case_name", "?")
        if seen.get(name, 0) >= max_per_case:
            continue
        seen[name] = seen.get(name, 0) + 1
        kept.append(c)
    return kept, len(sources) - len(kept)


def ask(question: str, mode_label: str):
    if not question or not question.strip():
        return "Please enter a question.", "", ""

    mode = MODE_LABELS.get(mode_label, "free_form")
    trace = answer(question, mode=mode)

    # Sources table: case name, citation, relevance score.
    # Free-form citations are inline case names, so the displayed rows can be
    # capped per case for readability. Cite-by-ID citations are numeric row
    # references, so that table must stay exactly as retrieved, uncapped and
    # unrenumbered, or a claim's "(source N)" would point at the wrong row.
    sources_md = ""
    if trace.sources:
        if mode == "free_form":
            display_sources, hidden_count = _cap_per_case(trace.sources)
        else:
            display_sources, hidden_count = trace.sources, 0

        sources_md = "| # | Case | Citation | Relevance |\n|---|---|---|---|\n"
        for i, c in enumerate(display_sources, 1):
            meta = getattr(c, "metadata", {})
            case_name = meta.get("case_name", "?")
            citation = meta.get("citation", "?")
            score = getattr(c, "score", None)
            score_str = f"{score:.3f}" if score is not None else "?"
            sources_md += f"| {i} | {case_name} | {citation} | {score_str} |\n"

        if hidden_count:
            sources_md += (
                f"\n_{hidden_count} additional chunk(s) from the same case(s) "
                f"omitted above for readability; retrieval itself is unchanged._"
            )
        elif mode == "cite_by_id" and len({getattr(c, 'metadata', {}).get('case_name', '?') for c in trace.sources}) == 1:
            sources_md += (
                "\n_All retrieved chunks come from the same case; shown uncapped "
                "here since each claim above cites a specific source number._"
            )
    else:
        sources_md = "_No sources retrieved._"

    answer_text = trace.answer

    if mode == "cite_by_id":
        if answer_text == "[INVALID_JSON_OUTPUT]":
            answer_text = (
                "The model's cite-by-ID output could not be parsed as valid JSON. "
                "Try asking again."
            )
        elif trace.claims:
            # Show each claim with the numbered source(s) it cites, so the
            # claim-to-source mapping the study measures is visible here too.
            lines = []
            for c in trace.claims:
                ids = ", ".join(str(s) for s in c["source_ids"]) or "none"
                lines.append(f"- {c['text']} _(source {ids})_")
            answer_text = "\n".join(lines)

    stats = (
        f"**Mode:** {mode_label}\n\n"
        f"**Latency:** retrieve {trace.timings_ms.get('retrieve', '?')}ms, "
        f"rerank {trace.timings_ms.get('rerank', '?')}ms, "
        f"generate {trace.timings_ms.get('generate', '?')}ms, "
        f"**total {trace.total_ms:.0f}ms**\n\n"
        f"**Tokens:** {trace.tokens.get('input', '?')} in / "
        f"{trace.tokens.get('output', '?')} out"
    )

    return answer_text, sources_md, stats


EXAMPLES = [
    "What warnings must police give before a custodial interrogation?",
    "When can a police officer stop and frisk someone without a warrant?",
    "What evidence must the prosecution disclose to the defense?",
    "What test decides whether a defendant had ineffective assistance of counsel?",
    "What is the airspeed velocity of an unladen swallow?",
]

with gr.Blocks(title="amicus: SCOTUS RAG Q&A") as demo:
    gr.Markdown(
        "# amicus\n"
        "Ask a question about US Supreme Court case law. Answers are grounded "
        "in retrieved opinion text, the system cites its sources and refuses "
        "to answer when nothing relevant is found in the corpus.\n\n"
        "**Citation mode:** free-form lets the model cite case names in its own "
        "words; cite-by-ID forces every claim to point at a specific numbered "
        "source, which the study found drives unsupported claims to zero. "
        "See `report/main.pdf` for the controlled comparison."
    )

    with gr.Row():
        question = gr.Textbox(
            label="Your question",
            placeholder="e.g. What warnings must police give before a custodial interrogation?",
            lines=2,
            scale=3,
        )
        mode_select = gr.Radio(
            choices=["Free-form", "Cite-by-ID"],
            value="Cite-by-ID",
            label="Citation mode",
            scale=1,
        )

    ask_btn = gr.Button("Ask", variant="primary")

    with gr.Row():
        answer_box = gr.Markdown(label="Answer")

    with gr.Accordion("Sources", open=True):
        sources_box = gr.Markdown()

    with gr.Accordion("Latency & cost", open=False):
        stats_box = gr.Markdown()

    gr.Examples(examples=EXAMPLES, inputs=question)

    ask_btn.click(fn=ask, inputs=[question, mode_select], outputs=[answer_box, sources_box, stats_box])
    question.submit(fn=ask, inputs=[question, mode_select], outputs=[answer_box, sources_box, stats_box])


if __name__ == "__main__":
    demo.launch()