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

## Generation results (measured)

Model: **Gemini 3.5 Flash-Lite**, temperature 0, one run of all 500 prompts (150 questions × closed-book / RAG / oracle, plus 50 unanswerable). RAG uses the routed hybrid retriever, top-5 pages. Accuracy is scored deterministically on the 52 questions whose answer is a single number. Raw outputs are in `results/runs/`.

| condition | numeric accuracy (n=52) | 95% CI | abstained on answerable questions | cited a gold page (when answering) |
|---|---|---|---|---|
| closed-book (no documents) | **17.3%** | 7.7–28.8% | 8.7% | – |
| RAG (retrieved pages) | **50.0%** | 36.5–63.5% | 42.7% | 67.4% |
| oracle (gold evidence pages) | **69.2%** | 55.8–80.8% | 16.0% | 99.2% |
| unanswerable (year-shifted) | – | – | **abstained on 50 / 50** | – |

Paired differences, resampling whole companies: RAG − closed-book **+32.7 pts** (CI +15.4 to +48.2); oracle − RAG **+19.2 pts** (CI +10.2 to +29.2).

### What the generation results say

1. **Without documents the model guesses.** It answered 50 of 52 numeric questions closed-book, and 41 of those answers were wrong (for example $1,756M for 3M's FY2018 capex; the filing says $1,577M). It almost never said it didn't know.
2. **Retrieval closes most of the gap, and retrieval is the bottleneck.** RAG abstained on 64 answerable questions; in 46 of them the retrieved pages did not contain the evidence, so abstaining was the right call. Better page retrieval, not a better reader, is where the next gain is.
3. **Abstention is well calibrated on missing periods but too cautious on judgment questions.** It refused all 50 questions about a year the filing cannot contain. Given the gold pages, it still abstained 24 times; 13 of those were judgment questions ("is operating margin a useful metric for AMEX?"). The prompt tells it to abstain when the pages don't *state* the answer, and it reads analyst judgments as not stated.
4. **Fiscal-year labels trip it up.** Four of the oracle abstentions are Ulta Beauty questions about "FY2023", whose filing calls the same period "fiscal 2022" (the year ending January 2023). The model treated them as different years.
5. **With the right pages, the remaining errors are arithmetic.** Most wrong oracle answers are multi-step calculations that come out close but wrong: days payable outstanding 97.47 vs 93.86, a 3-year average capex/revenue of 9.9% vs 7.9%.

`python -m fingrounded.analyze_generation results/runs/<run>.jsonl --bench <financebench>` reproduces this breakdown.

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
  analyze_generation.py  CIs, abstention causes and error list for a generation run
```

## Limitations

* **Small sample.** 150 questions from 32 companies; company-level CIs on differences are roughly ±13 points. Only differences whose paired CI excludes zero are claimed.
* **Router rules were refined after looking at errors.** That covered quarter formats like "Q22023" and the "JnJ" short name, and used all 150 questions, so routing accuracy is optimistic. The glossary was written from accounting definitions and was not tuned on the test companies.
* **No dense retrieval yet.** The build environment could not download embedding models, so dense and hybrid-dense retrieval is the obvious next comparison.
* **Page alignment.** Gold page numbers come from FinanceBench's own PDF extraction. PyMuPDF splits a few pages differently, which costs a small amount of recall for every method equally.
* **Page hits are not answers.** Many questions need a calculation (DPO, capex/revenue), so retrieval hit@5 is an upper bound on what the reader can do, not answer accuracy.
* **Year-shifted questions only move forward** (asked period ≥ filing year + 2). A backward shift would often still be answerable, because a 10-K includes two to three years of comparatives.
* **The numeric matcher is lenient** about sign and units (×100, ×1000), and accepts an answer that equals the gold value at the gold value's own precision (FinanceBench stores some ratios rounded, e.g. ROA 0.01). Open-ended answers need the LLM judge, which has not been run yet.
* **One model, one run.** The generation results come from a single model at temperature 0; numeric accuracy rests on 52 questions.

## Citation

Islam, P. et al. *FinanceBench: A New Benchmark for Financial Question Answering.* arXiv:2311.11944 (2023).
