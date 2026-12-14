"""Build an unanswerable control set by shifting the fiscal year.

Take each metric question that names a fiscal year and move every year
forward so the asked-for period is at least two years after the filing's
period. A FY2018 10-K cannot report actual FY2021 capex, so the right
response is to abstain. The retrieved pages still look highly relevant
(same company, same line item, nearby years), which is exactly the
situation where models make up a number.
"""
from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

from .data import Question

_FY_LONG = re.compile(r"(?<!\d)(20\d{2})(?!\d)")
_FY_SHORT = re.compile(r"\b(FY\s*'?)(\d{2})(?!\d)", re.I)


def shift_years(text: str, delta: int) -> str:
    text = _FY_LONG.sub(lambda m: str(int(m.group(1)) + delta), text)
    return _FY_SHORT.sub(lambda m: f"{m.group(1)}{(int(m.group(2)) + delta) % 100:02d}", text)


def build(questions: list[Question], doc_info_path: str | Path) -> list[Question]:
    period = {json.loads(l)["doc_name"]: int(json.loads(l)["doc_period"])
              for l in Path(doc_info_path).read_text().splitlines()}
    out = []
    for q in questions:
        if q.question_type != "metrics-generated":
            continue
        years = [int(y) for y in _FY_LONG.findall(q.question)]
        if not years:
            continue
        p = period[q.doc_name]
        delta = (p + 2) - min(years)  # earliest asked year lands two years past the filing
        delta = max(delta, 2)
        out.append(replace(q, qid=q.qid + "_shifted", question=shift_years(q.question, delta),
                           answer="(not answerable from this filing)", evidence_pages=[], answerable=False))
    return out
