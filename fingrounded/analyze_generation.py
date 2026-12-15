"""Break down a generation run: accuracy CIs, why the model abstains, and what it gets wrong.

Usage:
  python -m fingrounded.analyze_generation results/runs/gen_<model>.jsonl --bench ../financebench
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .data import load_questions
from .metrics import bootstrap_ci, cluster_paired_bootstrap
from .score import gold_decimals, numeric_gold, numeric_match

JUDGMENT = re.compile(r"useful|relevant|healthy|improving|consistent|capital.intensive|high growth", re.I)


def abstained(r: dict) -> bool:
    p = r["pred"]
    return (not p.get("answerable", True)) or not p.get("answer", "").strip()


def correct(r: dict) -> float:
    g = numeric_gold(r["gold"])
    return float(not abstained(r) and numeric_match(g, r["pred"]["answer"], gold_decimals=gold_decimals(r["gold"])))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--bench", required=True)
    args = ap.parse_args()

    recs = [json.loads(l) for l in Path(args.run).read_text().splitlines()]
    recs = [r for r in recs if str(r.get("raw", "")).strip()]
    qs = {q.qid: q for q in load_questions(Path(args.bench) / "data/financebench_open_source.jsonl")}
    by = {c: {r["qid"]: r for r in recs if r["condition"] == c} for c in ("closed-book", "rag", "oracle", "unanswerable")}
    num = [q for q in qs if numeric_gold(qs[q].answer) is not None and all(q in by[c] for c in ("closed-book", "rag", "oracle"))]
    comp = [qs[q].company for q in num]
    out = {"model": recs[0]["model"], "n_numeric": len(num)}
    lines = [f"## Generation analysis: {out['model']}", ""]

    acc = {c: np.array([correct(by[c][q]) for q in num]) for c in ("closed-book", "rag", "oracle")}
    lines += ["| condition | numeric accuracy | 95% CI |", "|---|---|---|"]
    for c, a in acc.items():
        lo, hi = bootstrap_ci(a)
        out[f"numeric_acc_{c}"] = [float(a.mean()), lo, hi]
        lines.append(f"| {c} | {a.mean():.1%} | {lo:.1%}–{hi:.1%} |")
    lines += ["", "Paired differences, resampling whole companies:", ""]
    for a, b in (("rag", "closed-book"), ("oracle", "rag")):
        d, lo, hi, p = cluster_paired_bootstrap(acc[a], acc[b], comp)
        out[f"diff_{a}_vs_{b}"] = [d, lo, hi]
        lines.append(f"- {a} − {b}: {d:+.1%} (CI {lo:+.1%} to {hi:+.1%})")

    cb = [by["closed-book"][q] for q in num]
    answered = [r for r in cb if not abstained(r)]
    wrong = sum(1 - correct(r) for r in answered)
    out["closed_book_answered"] = len(answered)
    out["closed_book_wrong_when_answered"] = wrong
    lines += ["", f"Closed-book answered {len(answered)} of {len(cb)} numeric questions; "
              f"{int(wrong)} of those answers were wrong.", ""]

    rag = list(by["rag"].values())
    ab = [r for r in rag if abstained(r)]
    with_ev = [r for r in ab if set(r["context_pages"]) & set(r["gold_pages"])]
    out["rag_abstain"] = len(ab)
    out["rag_abstain_with_evidence"] = len(with_ev)
    lines.append(f"RAG abstained on {len(ab)} of {len(rag)} answerable questions: {len(ab) - len(with_ev)} times the "
                 f"retrieved pages lacked the evidence, {len(with_ev)} times the evidence was there.")

    orc = [r for r in by["oracle"].values() if abstained(r)]
    judg = [r for r in orc if JUDGMENT.search(r["question"])]
    out["oracle_abstain"] = len(orc)
    out["oracle_abstain_judgment"] = len(judg)
    lines.append(f"Given the gold pages, it still abstained {len(orc)} times; {len(judg)} were judgment questions "
                 f"(\"is X a useful metric\", \"is liquidity healthy\").")

    un = list(by["unanswerable"].values())
    out["unanswerable_abstain"] = sum(abstained(r) for r in un)
    lines.append(f"Year-shifted unanswerable questions: abstained on {out['unanswerable_abstain']} of {len(un)}.")

    ow = [by["oracle"][q] for q in num if not correct(by["oracle"][q]) and not abstained(by["oracle"][q])]
    lines += ["", "Numeric answers still wrong with the gold pages:", "", "| id | gold | model |", "|---|---|---|"]
    lines += [f"| {r['qid']} | {r['gold'][:20]} | {r['pred']['answer'][:40]} |" for r in ow]

    md = "\n".join(lines) + "\n"
    print(md)
    Path(args.run).with_suffix(".analysis.md").write_text(md)
    Path(args.run).with_suffix(".analysis.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
