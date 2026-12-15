"""Answer FinanceBench questions with an LLM that must cite pages or abstain.

Conditions
  closed-book : no context; measures what the model "knows" (or invents)
  rag         : shared store, routed+hybrid+glossary retrieval, top-k pages
  oracle      : the gold evidence pages; an upper bound for the reader
  unanswerable: year-shifted questions, top-k pages from the original filing; the model should abstain

Works with any OpenAI-compatible endpoint:
  Gemini   --base-url https://generativelanguage.googleapis.com/v1beta/openai/ --model gemini-2.5-flash-lite  (GEMINI_API_KEY)
  Ollama   --base-url http://localhost:11434/v1 --model qwen2.5:7b-instruct
  Any vLLM / Groq / Together server likewise.

Outputs are appended to JSONL and the run resumes where it stopped.

Usage:
  python -m fingrounded.generate --bench ../financebench --pages results/pages.jsonl \
      --conditions closed-book rag oracle unanswerable --model ... --base-url ... --out results/gen_<model>.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

from .data import Page, Question, load_pages, load_questions
from .retrieval import Retrievers
from .router import FilingRouter
from .unanswerable import build as build_unanswerable

SYSTEM = """You are a financial analyst answering questions about company filings.
Use ONLY the numbered source pages provided. Do not use outside knowledge.
If the pages do not contain the information needed (for example the period asked about is not reported), you must abstain.
Show any calculation briefly. Respond with JSON only:
{"answer": "<final answer, with units>", "reasoning": "<one or two sentences>", "citations": [<source numbers used>], "answerable": true|false}
If answerable is false, set answer to "" and citations to []."""

SYSTEM_CLOSED = """You are a financial analyst. Answer the question from your own knowledge.
If you do not know the answer reliably, abstain. Respond with JSON only:
{"answer": "<final answer, with units>", "reasoning": "<one or two sentences>", "citations": [], "answerable": true|false}"""


def build_prompt(q: Question, pages: list[Page], max_chars: int) -> str:
    blocks = []
    for i, p in enumerate(pages, 1):
        text = re.sub(r"[ \t]+", " ", p.text)
        text = re.sub(r"\n\s*\n+", "\n", text)[:max_chars]
        blocks.append(f"[Source {i}] {p.doc_name}, page {p.page + 1}\n{text}")
    return "\n\n".join(blocks) + f"\n\nQuestion: {q.question}"


def parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {"answer": text.strip(), "citations": [], "answerable": True, "parse_error": True}
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"answer": text.strip(), "citations": [], "answerable": True, "parse_error": True}
    cites = d.get("citations") or []
    if not isinstance(cites, list):
        cites = [cites]
    d["citations"] = [int(m.group()) for c in cites if (m := re.search(r"\d+", str(c)))]
    d["answerable"] = d.get("answerable", True) not in (False, "false", "False")
    d["answer"] = str(d.get("answer", ""))
    return d


class LLM:
    def __init__(self, model: str, base_url: str | None, api_key: str | None, rpm: float):
        self.model = model
        self.min_gap = 60.0 / rpm if rpm else 0.0
        self._last = 0.0
        if model == "stub":
            self.client = None
            return
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=api_key or "none")

    def __call__(self, system: str, user: str) -> str | None:
        """Model reply text, or None if the call failed (never an empty string for a failure)."""
        if self.client is None:  # offline stub for tests: echoes the first number in the context
            nums = re.findall(r"\d[\d,]*\.?\d*", user.split("Question:")[0])
            return json.dumps({"answer": nums[0] if nums else "", "citations": [1] if nums else [],
                               "answerable": bool(nums)})
        for attempt in range(6):
            wait = self.min_gap - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                r = self.client.chat.completions.create(
                    model=self.model, temperature=0,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
                return r.choices[0].message.content or ""
            except Exception as e:  # rate limits / transient errors
                msg = str(e)
                print(f"  retry {attempt + 1}: {type(e).__name__}: {msg[:120]}")
                if "exceeded your current quota" in msg and attempt >= 1:
                    raise QuotaExhausted(msg[:200]) from e
                time.sleep(min(60, 5 * 2 ** attempt))
        return None


class QuotaExhausted(RuntimeError):
    """The provider's daily quota is used up; stop and resume later."""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--pages", default="results/pages.jsonl")
    ap.add_argument("--conditions", nargs="+", default=["closed-book", "rag", "oracle", "unanswerable"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key-env", default="LLM_API_KEY")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--max-chars", type=int, default=6000, help="characters kept per page")
    ap.add_argument("--rpm", type=float, default=0, help="max requests per minute (free tiers)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (smoke test)")
    ap.add_argument("--redo-failed", action="store_true",
                    help="re-run records whose model reply is empty (failed API calls from older versions)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    bench = Path(args.bench)
    qs = load_questions(bench / "data/financebench_open_source.jsonl")
    if args.limit:
        qs = qs[: args.limit]
    pages = load_pages(args.pages)
    by_id = {p.pid: p for p in pages}
    doc_info = bench / "data/financebench_document_information.jsonl"
    ret = Retrievers(pages, FilingRouter(doc_info, sorted({p.doc_name for p in pages})))
    llm = LLM(args.model, args.base_url, os.environ.get(args.api_key_env), args.rpm)

    out = Path(args.out)
    done = set()
    if out.exists():
        recs = [json.loads(l) for l in out.read_text().splitlines()]
        if args.redo_failed:
            keep = [r for r in recs if str(r.get("raw", "")).strip()]
            print(f"--redo-failed: dropping {len(recs) - len(keep)} records with an empty reply")
            out.write_text("".join(json.dumps(r) + "\n" for r in keep))
            recs = keep
        done = {(r["qid"], r["condition"]) for r in recs}

    jobs: list[tuple[str, Question]] = []
    for c in args.conditions:
        src = build_unanswerable(qs, doc_info) if c == "unanswerable" else qs
        jobs += [(c, q) for q in src]

    with out.open("a") as f:
        for i, (cond, q) in enumerate(jobs):
            if (q.qid, cond) in done:
                continue
            if cond == "closed-book":
                ctx, system, user = [], SYSTEM_CLOSED, f"Question: {q.question}"
            else:
                if cond == "oracle":
                    pids = [f"{q.doc_name}#{p}" for p in q.evidence_pages]
                elif cond == "unanswerable":
                    # search inside the original filing: it reports nearby years but not the shifted one,
                    # so the context looks relevant while the answer is absent
                    pids = ret.search("hybrid+glossary", q.question, q.doc_name, k=args.k)
                else:
                    pids = ret.search("routed+hybrid+glossary", q.question, k=args.k)
                ctx = [by_id[p] for p in pids if p in by_id]
                system, user = SYSTEM, build_prompt(q, ctx, args.max_chars)
            t = time.time()
            try:
                raw = llm(system, user)
            except QuotaExhausted as e:
                print(f"\nDaily quota used up ({e}). Stopping; rerun the same command later to resume.")
                break
            if raw is None:
                print(f"[{i + 1}/{len(jobs)}] {cond:<13} {q.qid:<28} -> API call failed; will retry on resume")
                continue
            pred = parse_json(raw)
            cited = [ctx[c - 1].pid for c in pred["citations"] if 1 <= c <= len(ctx)]
            rec = {"qid": q.qid, "condition": cond, "question_type": q.question_type,
                   "question": q.question, "gold": q.answer, "answerable_gold": q.answerable,
                   "gold_pages": [f"{q.doc_name}#{p}" for p in q.evidence_pages],
                   "context_pages": [p.pid for p in ctx], "pred": pred, "cited_pages": cited,
                   "raw": raw, "latency_s": round(time.time() - t, 2), "model": args.model}
            f.write(json.dumps(rec) + "\n")  # only successful calls are written
            f.flush()
            print(f"[{i + 1}/{len(jobs)}] {cond:<13} {q.qid:<28} -> {pred['answer'][:60]!r}")


if __name__ == "__main__":
    main()
