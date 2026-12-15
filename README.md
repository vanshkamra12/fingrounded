# FinGround: evidence-grounded QA over SEC filings

A benchmark harness for a narrow question: **when an LLM answers questions about a company's filings, does it find the right page, cite it, and say "not reported" when the answer isn't there?**

It runs on [FinanceBench](https://github.com/patronus-ai/financebench) (Islam et al., 2023): 150 analyst-written questions over 84 real filings (10-K, 10-Q, 8-K, earnings releases), each with gold evidence page numbers.

```
question ──► filing router ──► page retrieval ──► LLM reader ──► answer + page citations | abstain
            (company, year,    (BM25 / TF-IDF,     (JSON output,
             document type)     financial glossary, cites sources)
                                rank fusion)
```

## What's measured

| Stage | Metric | How |
|---|---|---|
| Filing routing | accuracy | routed filing equals the gold filing |
| Page retrieval | hit@k, MRR, full-evidence recall@5 | gold evidence page in the top k pages |
| Answer | numeric accuracy | deterministic match within 1% for 52 single-number questions |
| Answer | judge accuracy | optional LLM judge for open-ended answers, reported separately |
| Grounding | citation hit / precision | cited pages vs gold evidence pages |
| Abstention | abstain rate on unanswerable questions | 50 metric questions shifted to a fiscal year the filing can't report |

Two design choices keep the numbers honest:

* **Held-out companies.** The 32 companies are split 50/50 by a fixed hash into dev and test. Results are reported on all questions and on the test half. Because the split is by company, a test company's filings never appear in dev.
* **Company-level paired bootstrap.** With 71 test questions from 16 companies, differences of a few points are noise. Questions about the same filing are correlated, so each method is compared with BM25 on the same questions by resampling whole companies (10,000 resamples). That gives wider, more honest 95% CIs than resampling single questions; both are written to `results/retrieval_results.json`.

## Retrieval results (measured)

12,013 pages parsed with PyMuPDF. Unit of retrieval = one page.

**Single-doc** (search only inside the right filing), hit@5:

| method | all (n=150) | held-out test (n=71) | 95% CI (test) |
|---|---|---|---|
| BM25 | 38.0% | 40.8% | 29.6–52.1 |
| TF-IDF (1–2-grams) | 33.3% | 36.6% | 25.4–47.9 |
| BM25 + financial glossary | 60.7% | **63.4%** | 52.1–74.6 |
| Hybrid (RRF) + glossary | **61.3%** | 62.0% | 50.7–73.2 |

On held-out companies, the glossary adds **+22.5 points** of hit@5 over BM25 (company-level bootstrap CI +11.3 to +37.7). MRR goes from 0.31 to 0.46.

**Shared store** (search all 84 filings at once, which is the realistic setting):

| method | hit@5 all | hit@5 test | right filing in top 5 (test) |
|---|---|---|---|
| BM25 | 13.3% | 21.1% | 74.6% |
| BM25 + glossary | 20.0% | 28.2% | 63.4% |
| Hybrid + glossary | 20.0% | 32.4% | 62.0% |
| **Filing router → hybrid + glossary** | **54.7%** | **56.3%** | 91.5% |

Routing first adds **+35.2 points** over BM25 on held-out companies (company-level CI +21.4 to +52.2).

### What the results say

1. **Vocabulary mismatch is the main failure.** People ask for "capex"; filings print "Purchases of property, plant and equipment". By question type, the glossary lifts metric questions from 30% to 70% hit@5 and domain questions from 26% to 50%. Novel-generated questions, which already reuse the filing's wording, barely change (58% to 64%).
2. **Query expansion helps within a filing but hurts across filings.** In the shared store, the glossary raises page hits but lowers the chance of landing in the right filing (74.6% to 63.4%). The added generic terms ("net sales", "balance sheets") match every company's 10-K and drown out the company and year. Fixing this needs a different step, not a better ranker: resolve *which filing* first. That takes the right filing from 62% to 91.5%.
3. **Most remaining routing errors are real ambiguity.** Errors are mostly 10-K vs earnings release for the same company and year, or questions that never name the company.

## Generation results

Run `notebooks/run_llm_experiments.ipynb` on Colab with either the Gemini API (free tier) or Qwen2.5-7B on a T4 via Ollama. `fingrounded.score` writes the table below; paste it in here.

| condition | numeric acc | citation hit | abstain on unanswerable | false abstain |
|---|---|---|---|---|
| closed-book | _run notebook_ | – | – | |
| RAG (routed, top-5) | | | – | |
| oracle pages | | | – | |
| unanswerable (year-shifted) | – | – | | – |

## Reproduce

```bash
git clone --depth 1 https://github.com/patronus-ai/financebench.git
pip install -r requirements.txt
python -m fingrounded.eval_retrieval --bench financebench --out results     # ~1 min on CPU
python -m pytest -q
# LLM stage (any OpenAI-compatible endpoint)
python -m fingrounded.generate --bench financebench --model <id> --base-url <url> --out results/gen.jsonl
python -m fingrounded.score results/gen.jsonl
```

## Layout

```
fingrounded/
  data.py            load questions, parse PDFs to pages, company dev/test split
  glossary.py        metric name → GAAP line-item vocabulary
  retrieval.py       sparse-matrix BM25, TF-IDF, reciprocal rank fusion
  router.py          company / fiscal-year / document-type filing router
  metrics.py         hit@k, MRR, bootstrap and paired-bootstrap CIs
  eval_retrieval.py  retrieval benchmark → results/retrieval_results.json
  unanswerable.py    year-shifted control questions
  generate.py        LLM reader with citations + abstention, resumable
  score.py           numeric matcher, optional LLM judge, grounding + abstention metrics
```

## Limitations

* **Small sample.** 150 questions from 32 companies; company-level CIs on differences are roughly ±13 points. Only differences whose paired CI excludes zero are claimed.
* **Router rules were refined after looking at errors.** That covered quarter formats like "Q22023" and the "JnJ" short name, and used all 150 questions, so routing accuracy is optimistic. The glossary was written from accounting definitions and was not tuned on the test companies.
* **No dense retrieval yet.** The build environment could not download embedding models, so dense and hybrid-dense retrieval is the obvious next comparison.
* **Page alignment.** Gold page numbers come from FinanceBench's own PDF extraction. PyMuPDF splits a few pages differently, which costs a small amount of recall for every method equally.
* **Page hits are not answers.** Many questions need a calculation (DPO, capex/revenue), so retrieval hit@5 is an upper bound on what the reader can do, not answer accuracy.
* **Year-shifted questions only move forward** (asked period ≥ filing year + 2). A backward shift would often still be answerable, because a 10-K includes two to three years of comparatives.
* **The numeric matcher is lenient** about sign and units (×100, ×1000). Use the LLM judge for open-ended answers.

## How it was built

I built this with Claude as the coding agent, the same way I built [india-market-news-analyzer](https://github.com/vanshkamra12/india-market-news-analyzer). The agent wrote the code, ran the retrieval experiments and drafted this README in one session in December 2026. The scope came from me: an evaluation of grounded financial QA, measured honestly, with held-out companies and no tuning on the test set. Before the code went up, an independent review panel asked for company-level bootstrap CIs and limitation notes, and both were added.

The LLM-stage results will come from my own runs of `notebooks/run_llm_experiments.ipynb`. Until they're in the table above, nothing in this repository claims answer accuracy.

## Citation

Islam, P. et al. *FinanceBench: A New Benchmark for Financial Question Answering.* arXiv:2311.11944 (2023).
