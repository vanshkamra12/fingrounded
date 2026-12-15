"""Score generation runs.

Correctness
  numeric questions (gold answer is a single number): deterministic match within
  1% relative error, allowing for %/fraction and thousands/millions/billions
  unit differences. This is the headline metric because it needs no judge.
  other questions: optional LLM judge (--judge-model), reported separately.

Grounding
  citation hit       : the model cited at least one gold evidence page
  citation precision : share of cited pages that are gold evidence pages

Abstention
  unanswerable abstain rate : abstained on year-shifted questions (higher is better)
  false abstain rate        : abstained on real questions (lower is better)

Usage:
  python -m fingrounded.score results/gen_<model>.jsonl [--judge-model ... --base-url ...]
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path

_NUM = re.compile(r"\(?-?\$?\s*\d[\d,]*\.?\d*\)?\s*%?")


def numbers(text: str) -> list[tuple[float, bool]]:
    out = []
    for m in _NUM.finditer(text):
        s = m.group().strip()
        neg = s.startswith("(") and s.endswith(")") or "-" in s
        pct = s.endswith("%")
        digits = re.sub(r"[^\d.]", "", s)
        if not digits or digits == ".":
            continue
        try:
            v = float(digits.rstrip("."))
        except ValueError:
            continue
        out.append((-v if neg else v, pct))
    return out


def numeric_gold(gold: str) -> float | None:
    """The gold value if the gold answer is essentially one number, else None."""
    g = gold.strip()
    stripped = re.sub(r"(?i)\b(usd|million|millions|billion|billions|thousand|times|x|days|percent)\b", "", g)
    stripped = re.sub(r"[\s$%,()\-.]", "", stripped)
    if not stripped.isdigit() or len(g) > 40:
        return None
    nums = numbers(g)
    return nums[0][0] if len(nums) == 1 else None


def numeric_match(gold: float, pred: str, tol: float = 0.01, gold_decimals: int | None = None) -> bool:
    """True if any number in pred matches gold within 1% relative error, or equals gold
    once rounded to the gold answer's own precision (FinanceBench rounds some answers,
    e.g. an ROA of 1.46% is stored as 0.01)."""
    for v, _ in numbers(pred):
        for scale in (1, 100, 0.01, 1000, 0.001):
            c = abs(v) * scale  # sign is often stated in words ("decreased 0.3%")
            if gold == 0:
                if c < 1e-9:
                    return True
            elif abs(c - abs(gold)) / abs(gold) <= tol:
                return True
            if gold_decimals is not None and round(c, gold_decimals) == round(abs(gold), gold_decimals):
                return True
    return False


def gold_decimals(gold: str) -> int | None:
    m = re.search(r"\d[\d,]*(?:\.(\d+))?", gold)
    if not m:
        return None
    return len(m.group(1)) if m.group(1) else 0


JUDGE = """Reference answer: {gold}
Candidate answer: {pred}
Question: {question}

Does the candidate reach the same conclusion and key figures as the reference (small rounding differences are fine)?
Respond with JSON only: {{"correct": true|false}}"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key-env", default="LLM_API_KEY")
    ap.add_argument("--rpm", type=float, default=0)
    args = ap.parse_args()

    judge = None
    if args.judge_model:
        from .generate import LLM
        judge = LLM(args.judge_model, args.base_url, os.environ.get(args.api_key_env), args.rpm)

    for run in args.runs:
        recs = [json.loads(l) for l in Path(run).read_text().splitlines()]
        cache_path = Path(run).with_suffix(".judge.json")
        cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        failed = [r for r in recs if not str(r.get("raw", "")).strip()]
        recs = [r for r in recs if str(r.get("raw", "")).strip()]
        if failed:
            print(f"{len(failed)} records have an empty model reply (failed API calls); excluded. "
                  f"Rerun fingrounded.generate with --redo-failed to fill them.")
        by = defaultdict(lambda: defaultdict(list))
        for r in recs:
            c, p = r["condition"], r["pred"]
            m = by[c]
            abstained = not p.get("answerable", True) or not p.get("answer", "").strip()
            m["parse_error"].append(float(bool(p.get("parse_error"))))
            if not r["answerable_gold"]:
                m["abstain_on_unanswerable"].append(float(abstained))
                continue
            m["false_abstain"].append(float(abstained))
            g = numeric_gold(r["gold"])
            if g is not None:
                m["numeric_acc"].append(float(not abstained and numeric_match(g, p["answer"], gold_decimals=gold_decimals(r["gold"]))))
            if judge is not None and not abstained:
                key = f"{r['condition']}|{r['qid']}"
                if key not in cache:
                    try:
                        out = judge("You grade answers to financial questions.",
                                    JUDGE.format(gold=r["gold"], pred=p["answer"] + " " + str(p.get("reasoning", "")),
                                                 question=r["question"]))
                    except Exception as e:  # quota exhausted: leave the rest ungraded
                        print(f"judge stopped: {str(e)[:120]}")
                        judge = None
                        out = None
                    if out and re.search(r'"correct"\s*:\s*(true|false)', out, re.I):
                        cache[key] = bool(re.search(r'"correct"\s*:\s*true', out, re.I))
                        cache_path.write_text(json.dumps(cache))
                if key in cache:
                    m["judge_acc_answered"].append(float(cache[key]))
                    m["judge_acc_all"].append(float(cache[key]))
            elif args.judge_model:
                m["judge_acc_all"].append(0.0)  # an abstention on an answerable question counts as not correct
            if r["gold_pages"] and r["condition"] != "closed-book" and not abstained:
                cited = set(r["cited_pages"])
                gold = set(r["gold_pages"])
                m["citation_hit"].append(float(bool(cited & gold)))
                if cited:
                    m["citation_precision"].append(len(cited & gold) / len(cited))
                m["context_has_evidence"].append(float(bool(set(r["context_pages"]) & gold)))

        cols = ["numeric_acc", "judge_acc_all", "judge_acc_answered", "citation_hit", "citation_precision", "context_has_evidence",
                "false_abstain", "abstain_on_unanswerable", "parse_error"]
        model = recs[0]["model"] if recs else "?"
        lines = [f"### {model}", "", "| condition | " + " | ".join(cols) + " |",
                 "|---|" + "---|" * len(cols)]
        summary = {}
        for cond in ("closed-book", "rag", "oracle", "unanswerable"):
            if cond not in by:
                continue
            row = {k: (sum(v) / len(v), len(v)) for k, v in by[cond].items() if v}
            summary[cond] = {k: {"mean": a, "n": n} for k, (a, n) in row.items()}
            cells = [f"{row[k][0]:.1%} (n={row[k][1]})" if k in row else "–" for k in cols]
            lines.append(f"| {cond} | " + " | ".join(cells) + " |")
        md = "\n".join(lines)
        print(md)
        Path(run).with_suffix(".summary.md").write_text(md + "\n")
        Path(run).with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
