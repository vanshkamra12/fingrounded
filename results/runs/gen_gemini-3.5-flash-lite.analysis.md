## Generation analysis: gemini-3.5-flash-lite

| condition | numeric accuracy | 95% CI |
|---|---|---|
| closed-book | 17.3% | 7.7%–28.8% |
| rag | 50.0% | 36.5%–63.5% |
| oracle | 69.2% | 55.8%–80.8% |

Paired differences, resampling whole companies:

- rag − closed-book: +32.7% (CI +15.4% to +48.2%)
- oracle − rag: +19.2% (CI +10.2% to +29.2%)

Closed-book answered 50 of 52 numeric questions; 41 of those answers were wrong.

RAG abstained on 64 of 150 answerable questions: 46 times the retrieved pages lacked the evidence, 18 times the evidence was there.
Given the gold pages, it still abstained 24 times; 13 were judgment questions ("is X a useful metric", "is liquidity healthy").
Year-shifted unanswerable questions: abstained on 50 of 50.

Numeric answers still wrong with the gold pages:

| id | gold | model |
|---|---|---|
| financebench_id_02987 | 24.26 | 24.62 |
| financebench_id_07966 | 1.9% | 2.0% |
| financebench_id_10420 | -0.02 | -1.39% |
| financebench_id_06655 | 93.86 | 97.47 days |
| financebench_id_05718 | $0.40 | $0.389 billion |
| financebench_id_02981 | 10.3% | 12.7% |
| financebench_id_05915 | 17.98 | 16.14 |
| financebench_id_03718 | 0.4% | 0.9% |
| financebench_id_03849 | 7.9% | 9.9% |
| financebench_id_04458 | 5.4% | 11.19% |
| financebench_id_04302 | 55.1% | 53.6% |
| financebench_id_04481 | 16.5% | 17.7% |
| financebench_id_00283 | 77.78 | approximately $70 million |
| financebench_id_06247 | 42.69 | 43.14 days |
| financebench_id_06741 | 6.2% | 6.0% |
