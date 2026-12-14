"""Financial query expansion.

Analysts ask for metrics by their textbook names ("capex", "operating cash
flow"), but 10-K filings print line items under different labels
("Purchases of property, plant and equipment", "Net cash provided by
operating activities"). Lexical retrievers miss that gap. This glossary maps
common metric names to the line-item vocabulary that appears in US GAAP
financial statements, plus the statement each metric lives on.

The entries come from standard accounting definitions, not from the
benchmark questions. Results are reported on held-out companies (see
data.company_split) to check that the expansion is not tuned to the test set.
"""
from __future__ import annotations

import re

# metric phrase (regex, lower-case) -> extra terms appended to the query
GLOSSARY: dict[str, str] = {
    r"\bcapex\b|capital expenditure": "purchases of property plant and equipment additions to property capital spending cash flows investing activities",
    r"operating cash flow|cash flow from operations|cash from operations": "net cash provided by operating activities statement of cash flows",
    r"free cash flow": "net cash provided by operating activities purchases of property plant and equipment statement of cash flows",
    r"\brevenue|\bsales\b|top line": "net sales total revenues net revenues consolidated statements of income operations",
    r"cost of goods sold|\bcogs\b|cost of sales": "cost of sales cost of revenues cost of products sold statements of income",
    r"gross margin|gross profit": "gross profit net sales cost of sales statements of income",
    r"operating margin|operating income|\bebit\b": "operating income income from operations net sales statements of income",
    r"\bebitda\b": "operating income depreciation and amortization statements of income cash flows",
    r"net income|net profit|net earnings|\bnet margin": "net income net earnings attributable statements of income",
    r"\beps\b|earnings per share": "earnings per share basic diluted net income per share",
    r"dividend": "cash dividends paid dividends declared per share financing activities",
    r"total assets|return on assets|\broa\b": "total assets consolidated balance sheets net income",
    r"\broe\b|return on equity|shareholders.? equity|stockholders.? equity": "total shareholders equity stockholders equity balance sheets net income",
    r"working capital|current ratio|quick ratio": "total current assets total current liabilities cash and cash equivalents receivables inventories balance sheets",
    r"inventory turnover|days inventory|\bdio\b": "inventories cost of sales balance sheets statements of income",
    r"days payable|\bdpo\b|accounts payable": "accounts payable cost of sales balance sheets",
    r"receivable|\bdso\b": "accounts receivable net net sales balance sheets",
    r"fixed asset turnover|\bpp&?e\b|property,? plant": "property plant and equipment net net sales balance sheets",
    r"debt|leverage|interest coverage": "long-term debt short-term borrowings current portion of long-term debt interest expense balance sheets",
    r"depreciation|amortization|\bd&a\b": "depreciation and amortization statements of cash flows",
    r"share repurchase|buyback|treasury stock": "purchases of treasury stock repurchases of common stock financing activities",
    r"effective tax rate|income tax": "provision for income taxes income before income taxes effective tax rate",
    r"restructuring": "restructuring charges severance impairment",
}

_COMPILED = [(re.compile(k), v) for k, v in GLOSSARY.items()]


def expand(query: str) -> str:
    q = query.lower()
    extra = [v for pat, v in _COMPILED if pat.search(q)]
    return query if not extra else query + " " + " ".join(extra)
