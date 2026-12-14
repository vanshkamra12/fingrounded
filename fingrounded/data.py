"""Loading FinanceBench questions and parsing 10-K PDFs into page records."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Question:
    qid: str
    company: str
    doc_name: str
    question: str
    answer: str
    question_type: str
    evidence_pages: list[int] = field(default_factory=list)  # 0-based page numbers
    answerable: bool = True


@dataclass
class Page:
    doc_name: str
    page: int  # 0-based
    text: str

    @property
    def pid(self) -> str:
        return f"{self.doc_name}#{self.page}"


def load_questions(path: str | Path) -> list[Question]:
    out = []
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        pages = sorted({e["evidence_page_num"] for e in r["evidence"] if e["doc_name"] == r["doc_name"]})
        out.append(
            Question(
                qid=r["financebench_id"],
                company=r["company"],
                doc_name=r["doc_name"],
                question=r["question"],
                answer=r["answer"],
                question_type=r["question_type"],
                evidence_pages=pages,
            )
        )
    return out


def parse_pdfs(pdf_dir: str | Path, doc_names: list[str], out_path: str | Path) -> int:
    """Extract text from every page of each filing and write pages.jsonl."""
    import pymupdf

    n = 0
    with open(out_path, "w") as f:
        for name in doc_names:
            doc = pymupdf.open(Path(pdf_dir) / f"{name}.pdf")
            for i, pg in enumerate(doc):
                f.write(json.dumps({"doc_name": name, "page": i, "text": pg.get_text()}) + "\n")
                n += 1
    return n


def load_pages(path: str | Path) -> list[Page]:
    return [Page(**json.loads(l)) for l in Path(path).read_text().splitlines()]


def company_split(questions: list[Question], seed: str = "fingrounded") -> tuple[set[str], set[str]]:
    """Deterministic 50/50 split of companies into dev and test.

    Splitting by company (not by question) stops a tuned method from seeing
    the same filing in both halves.
    """
    companies = sorted({q.company for q in questions})
    keyed = sorted(companies, key=lambda c: hashlib.sha1(f"{seed}:{c}".encode()).hexdigest())
    half = len(keyed) // 2
    return set(keyed[:half]), set(keyed[half:])
