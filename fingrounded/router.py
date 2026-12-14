"""Route a question to the filing it is about before searching pages.

In the shared setting every filing is searchable, and plain lexical search
often lands on the right line item in the wrong company or year. Financial
questions almost always name the company and the period, so we resolve
those first from filing metadata, then search pages inside the chosen filing.

Scoring per candidate filing:
  * company name must appear in the question (aliases from metadata)
  * +2 if the filing's period equals a year mentioned in the question
  * +1 if the filing's period is the latest year mentioned or one before a
    mentioned future year (a FY2022 10-K discusses FY2023 guidance)
  * +2 if the document type matches cues ("10-Q", "quarter", "8-K", "earnings")
  * ties broken by the filing's best BM25 page score for the question
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

_YEAR = re.compile(r"(?:(?<!\d)|(?<=q[1-4]))(20\d{2})(?!\d)|\bfy\s*'?(\d{2})(?!\d)", re.I)


def years_in(text: str) -> list[int]:
    ys = []
    for full, short in _YEAR.findall(text):
        ys.append(int(full) if full else 2000 + int(short))
    return ys


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9& ]+", " ", s.lower()).strip()


# Common short names analysts use that are not derivable from the legal name.
SHORT_NAMES = {"johnson & johnson": {"jnj", "j&j"}}


def aliases(company: str) -> set[str]:
    c = _norm(company)
    out = {c, c.replace(" ", "")} | SHORT_NAMES.get(c, set())
    first = c.split()[0]
    if len(first) >= 3 and first not in {"american", "general"}:
        out.add(first)
    out.add(c.replace(" corporation", "").replace(" health", "").replace(" resorts", ""))
    return {a for a in out if a}


def type_cues(q: str) -> set[str]:
    ql = q.lower()
    cues = set()
    if re.search(r"10-?q|quarter|(?<![a-z])q[1-4](?![a-z])", ql):
        cues |= {"10q", "earnings"}  # both are quarterly documents
    if re.search(r"8-?k|press release|dated", ql):
        cues.add("8k")
    if "earnings" in ql and "per share" not in ql:
        cues.add("earnings")
    return cues


class FilingRouter:
    def __init__(self, doc_info_path: str | Path, doc_names: list[str]):
        info = {}
        for line in Path(doc_info_path).read_text().splitlines():
            r = json.loads(line)
            if r["doc_name"] in doc_names:
                info[r["doc_name"]] = r
        self.info = info
        self.alias = {d: aliases(r["company"]) for d, r in info.items()}

    def candidates(self, question: str) -> list[str]:
        qn = " " + _norm(question) + " "
        qn_compact = qn.replace(" ", "")
        hits = [d for d, al in self.alias.items()
                if any(f" {a} " in qn or (len(a) > 6 and a in qn_compact) for a in al)]
        return hits or list(self.info)

    def route(self, question: str, page_scores: np.ndarray, doc_of: np.ndarray) -> str:
        ys = years_in(question)
        cues = type_cues(question)
        best, best_key = None, None
        for d in self.candidates(question):
            r = self.info[d]
            period, dtype = int(r["doc_period"]), r["doc_type"].lower()
            s = 0.0
            if ys:
                if period in ys:
                    s += 2
                if period == max(ys) or period == max(ys) - 1:
                    s += 1
            if cues and dtype in cues:
                s += 2
            elif not cues and dtype == "10k":
                s += 0.5
            lex = float(page_scores[doc_of == d].max())
            key = (s, lex)
            if best_key is None or key > best_key:
                best, best_key = d, key
        return best
