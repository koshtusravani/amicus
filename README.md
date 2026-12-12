# amicus

Retrieval-augmented Q&A over US Supreme Court opinions. It retrieves real cases,
cites every claim, refuses when the sources don't support an answer, and measures
its own citation faithfulness under controlled failure conditions, not just
whether it answers correctly.

> v1 scope: US Supreme Court opinions only. Federal circuit courts are a stretch feature.

## Why retrieval and not a plain LLM

A general LLM answers legal questions from memory and will confidently invent
cases that don't exist, the failure mode that has gotten lawyers sanctioned. I
retrieve real opinions and constrain the model to answer only from them, with
citations I can verify. A controlled study (`report/main.pdf`) quantifies when
this actually works and when it doesn't.

## Architecture

```
Ingestion (offline):
  load (CourtListener API) -> chunk (metadata-tagged) -> embed -> index (dense + BM25)

Query (online):
  query -> embed -> dense / BM25 / hybrid (RRF) search -> cross-encoder rerank (optional)
  -> cite-or-refuse prompt (free-form or cite-by-ID) -> LLM -> answer + sources

Evaluation (offline):
  31-question query set, 3 retrieval conditions (normal/oracle/ablated), 2 citation
  modes -> claim-level LLM judge (validated against hand labels) -> faithfulness,
  refusal, and retrieval-quality metrics across four hypotheses
```

## Stack

| Layer        | Choice                                       |
|--------------|----------------------------------------------|
| Corpus       | 150 US Supreme Court opinions, CourtListener v4 API |
| Embeddings   | sentence-transformers (`BAAI/bge-large-en-v1.5`) |
| Retrieval    | Dense (ANN), BM25 (`rank_bm25`), hybrid (reciprocal rank fusion, k=60) |
| Reranking    | cross-encoder (`BAAI/bge-reranker-v2-m3`), optional, CPU cost noted below |
| Vector DB    | Chroma (local dev), Qdrant (deployment)       |
| Generation   | Gemini 3.5 Flash-Lite, with an open-source comparison planned |
| Claim judge  | Claude Haiku, validated against hand labels (Cohen's kappa 0.620) |
| Demo         | Gradio, runs locally                          |

## Chunking

I split by opinion type first (so a dissent never blends into the holding), then
recursively within each (~700 tokens, ~12% overlap). Every chunk carries
`case_name`, `citation`, `year`, `court`, `opinion_type`, and `paragraph_index`,
which powers filtered retrieval and verifiable citations.

## Final study: Citation Faithfulness Under Retrieval Failure

The full writeup is `report/main.pdf` (NeurIPS format, LaTeX source in
`report/main.tex`). It runs a controlled study around four hypotheses, each
isolating one design choice in the pipeline:

| Hypothesis | Question | Headline result |
|------------|----------|------------------|
| H1: retrieval method | Does dense beat BM25 or a hybrid? | Dense matches or beats both on every metric but one; hybrid adds no measured benefit on this corpus |
| H2: citation mode | Does cite-by-ID beat free-form citation? | Unsupported-claim rate drops from 0.253 to 0.000 (McNemar's exact test, p = 0.00195) |
| H3: retrieval failure | Does the system refuse when the right source is removed? | Refusal rate rises from 0/6 to 4/6 instances under ablation (Fisher's exact p = 0.061) |
| H4: case prominence | Are landmark cases cited more faithfully than obscure ones? | No, the unsupported rate runs slightly higher on landmark cases, but the reversal isn't distinguishable from chance (p = 0.213) |

Every number in the report carries a 95% confidence interval and a significance
test. The judge itself is validated against 39 hand-labeled claims before being
trusted (substantial agreement, kappa = 0.620), and the report documents one
specific judge blind spot found during review: a citation-provenance failure
where the system correctly cites a case for a quoted legal rule, but that case
is itself quoting an earlier case as the rule's true source, an error the
judge's claim-vs-source text match cannot catch.

A stale-cache bug (mismatched cached answers after the query set was expanded)
was found and fixed before any of these numbers were generated; see
`src/eval/run_study.py` and the Experimental Setup section of the report for
details.

## Cost and latency per query

Measured locally on CPU (no GPU). Numbers below are from the current study
(50-candidate rerank pool, 150-case corpus) and are not directly comparable to
the smaller-scale numbers further down, which predate the corpus expansion.

| Stage                   | Cost per call | Notes                                 |
|-------------------------|:-------------:|----------------------------------------|
| Dense retrieval         | <1 s          | After embedding model load              |
| BM25 retrieval          | <1 s          | After one-time index build              |
| Hybrid (RRF) index build| 52 s (once)   | Amortized across all hybrid queries     |
| Cross-encoder rerank    | 325 s         | Per 50-candidate pool, per query        |

The cross-encoder rerank is the clear CPU bottleneck, roughly 1,000x the cost
of retrieval alone, which is why the retrieval-method comparison (H1) is run
without reranking across all three methods rather than repeating a ~4-hour
reranked sweep for each. See the report's Limitations section for what this
scope decision leaves untested.

Earlier, smaller-scale measurements (15-case corpus, 20-candidate rerank pool,
`gemini-3.5-flash-lite` generation) are kept below for historical reference:

| Stage    | Latency        | Notes                                      |
|----------|:--------------:|---------------------------------------------|
| Retrieve | ~200 ms        | Dense ANN search, bi-encoder query embed     |
| Rerank   | 70-120 s       | Cross-encoder over 20 candidates, CPU-bound  |
| Generate | 1.2-3.3 s      | Gemini 3.5 Flash-Lite                        |
| **Total**| **~75-125 s**  | Dominated entirely by CPU reranking          |

| Metric        | Value (representative query) |
|---------------|:-----------------------------:|
| Input tokens  | ~5,500                        |
| Output tokens | ~175                          |
| Est. cost     | ~$0.002 per query              |

`QueryTrace` in `src/generation/generate.py` captures per-stage timings and
token counts on every query.

## Libraries and packages

Full pinned list is in `requirements.txt`. Direct dependencies:

| Package              | Version   | Used for                                    |
|----------------------|:---------:|----------------------------------------------|
| sentence-transformers | >=3.0    | Dense embeddings and cross-encoder reranking  |
| chromadb              | >=0.5    | Local vector store (dev)                      |
| datasets              | >=2.19   | Corpus loading utilities                      |
| qdrant-client         | >=1.9    | Vector store (deployment)                     |
| anthropic             | >=0.34   | Claude Haiku claim-level judge                |
| google-genai          | >=1.0    | Gemini 3.5 Flash-Lite generation              |
| ragas                 | >=0.1.7  | Evaluation metrics                            |
| fastapi               | >=0.111  | API layer                                     |
| uvicorn               | >=0.30   | ASGI server for the API                       |
| gradio                | >=4.44   | Local demo UI                                 |
| python-dotenv         | >=1.0    | Environment variable loading                  |
| pytest                | >=8.0    | Test suite                                    |

Not yet in `requirements.txt` but required by the current retrieval code and
study scripts, add these before running `run_retrieval_variants.py` or
`stratify_by_citations.py`:

| Package     | Used for                          |
|-------------|------------------------------------|
| rank_bm25   | BM25 keyword retrieval             |
| scipy       | Wilson CIs, Fisher's exact, McNemar's exact test in the study scripts |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
```

## Running the demo

```bash
python app.py
```

Opens a local Gradio UI for asking questions against the corpus, with sources
and per-query latency shown alongside each answer. A citation-mode toggle lets
you compare free-form citation against cite-by-ID live, the same distinction
measured in the study (`report/main.pdf`). In cite-by-ID mode the source table
is shown exactly as retrieved, uncapped, since each claim's cited source number
is a real index into that list. In free-form mode, where citations are inline
case names rather than numeric references, the source table caps at 2 chunks
per case for readability; this only affects what's displayed, never retrieval
or ranking itself.

## Reproducing the study

```bash
python -m src.eval.run_study                 # main study driver, all H2/H3 numbers
python -m src.eval.run_retrieval_variants    # H1: dense/BM25/hybrid comparison
python -m src.eval.stratify_by_citations     # H4: citation-count stratification
python -m src.eval.reaggregate                # McNemar table + answer-length comparison from cached results
python -m src.eval.build_label_sample          # builds the judge-validation sample
python -m src.eval.compute_kappa              # Cohen's kappa against hand labels
python -m src.eval.dump_unsupported           # prints every UNSUPPORTED claim for manual review
python -m src.ingestion.check_all_dupes       # post-ingestion duplicate-case sanity check
python scripts/backfill_citation_counts.py    # fetches citeCount per case for H4
python scripts/verify_new_queries.py          # checks hand-written queries against real case text
```

All study results are cached under `data/study_run/` keyed by question index and
condition, so a re-run only regenerates missing or stale entries rather than
repeating every call.

## Repo layout

```
src/ingestion/   load, chunk, embed, index, duplicate-case sanity check
src/retrieval/   dense ANN search, BM25, hybrid (RRF), cross-encoder rerank
src/generation/  cite-or-refuse prompt + instrumented query path
src/eval/        query set, study driver, claim judge, retrieval variants,
                 citation stratification, judge validation, reaggregation
scripts/         one-off utilities (citation-count backfill, query validation)
report/          final NeurIPS-format writeup (main.tex, main.pdf, figs/)
app.py           Gradio demo
tests/           smoke tests
```

## Roadmap

- Open-source vs closed LLM comparison on the eval set
- Ground-truth reference answers for context-precision/recall style metrics
- Reranking re-measured on the current 150-case corpus (currently a historical, smaller-corpus number only)
- Provenance-aware claim judge, able to resolve quotation chains across cited cases
- Larger query set to confirm H3 and H4 at statistical significance
- DeepEval in CI
- Expand corpus to federal circuit courts