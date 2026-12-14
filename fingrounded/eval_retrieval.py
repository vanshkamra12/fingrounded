"""Compare page retrievers on FinanceBench.

Two settings, following the FinanceBench paper's naming:
  single-doc : search only the filing the question is about
  shared     : search all filings at once (the system must also find the right company/year)

Usage:
  python -m fingrounded.eval_retrieval --bench path/to/financebench --out results/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import company_split, load_pages, load_questions, parse_pdfs
from .metrics import bootstrap_ci, cluster_paired_bootstrap, doc_hit_at_k, full_recall_at_k, hit_at_k, paired_bootstrap, reciprocal_rank
from .retrieval import Retrievers
from .router import FilingRouter

KS = (1, 3, 5, 10)


def evaluate(ret: Retrievers, questions, method: str, scope: str) -> dict[str, np.ndarray]:
    m = {f"hit@{k}": [] for k in KS} | {"full@5": [], "mrr": [], "doc_hit@5": []}
    for q in questions:
        gold = {f"{q.doc_name}#{p}" for p in q.evidence_pages}
        ranked = ret.search(method, q.question, q.doc_name if scope == "single-doc" else None, k=100)
        for k in KS:
            m[f"hit@{k}"].append(hit_at_k(ranked, gold, k))
        m["full@5"].append(full_recall_at_k(ranked, gold, 5))
        m["mrr"].append(reciprocal_rank(ranked, gold))
        m["doc_hit@5"].append(doc_hit_at_k(ranked, q.doc_name, 5))
    return {k: np.array(v) for k, v in m.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, help="clone of github.com/patronus-ai/financebench")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    bench, out = Path(args.bench), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    qs = load_questions(bench / "data/financebench_open_source.jsonl")
    pages_path = out / "pages.jsonl"
    if not pages_path.exists():
        n = parse_pdfs(bench / "pdfs", sorted({q.doc_name for q in qs}), pages_path)
        print(f"parsed {n} pages")
    pages = load_pages(pages_path)
    router = FilingRouter(bench / "data/financebench_document_information.jsonl", sorted({p.doc_name for p in pages}))
    ret = Retrievers(pages, router)
    dev_c, test_c = company_split(qs)
    splits = {
        "all": qs,
        "dev": [q for q in qs if q.company in dev_c],
        "test": [q for q in qs if q.company in test_c],
    }
    print(f"{len(pages)} pages, {len({p.doc_name for p in pages})} filings, "
          f"{len(qs)} questions (dev {len(splits['dev'])}, test {len(splits['test'])})")

    report: dict = {"n_pages": len(pages), "n_questions": len(qs),
                    "split_sizes": {k: len(v) for k, v in splits.items()}, "results": {}}
    per_q: dict = {}
    routed = np.array([ret.route(q.question) == q.doc_name for q in qs])
    report["routing_accuracy"] = {s: float(routed[np.array([q in sq for q in qs])].mean()) for s, sq in splits.items()}
    print("filing routing accuracy:", {k: round(v, 3) for k, v in report["routing_accuracy"].items()})
    for scope in ("single-doc", "shared"):
        methods = Retrievers.METHODS + (Retrievers.SHARED_ONLY if scope == "shared" else [])
        for method in methods:
            res = evaluate(ret, qs, method, scope)
            per_q[(scope, method)] = res
            for split, sq in splits.items():
                mask = np.array([q in sq for q in qs])
                row = {k: float(v[mask].mean()) for k, v in res.items()}
                row["hit@5_ci95"] = bootstrap_ci(res["hit@5"][mask])
                report["results"].setdefault(scope, {}).setdefault(method, {})[split] = row

    # Is the best method's gain over plain BM25 real? Paired bootstrap on held-out companies.
    test_mask = np.array([q.company in test_c for q in qs])
    report["significance_test_split"] = {}
    for scope in ("single-doc", "shared"):
        for method in Retrievers.METHODS[1:] + (Retrievers.SHARED_ONLY if scope == "shared" else []):
            d, lo, hi, p = paired_bootstrap(per_q[(scope, method)]["hit@5"][test_mask],
                                            per_q[(scope, "bm25")]["hit@5"][test_mask])
            groups = [q.company for q in qs if q.company in test_c]
            _, clo, chi, cp = cluster_paired_bootstrap(per_q[(scope, method)]["hit@5"][test_mask],
                                                       per_q[(scope, "bm25")]["hit@5"][test_mask], groups)
            report["significance_test_split"][f"{scope}:{method}-vs-bm25:hit@5"] = {
                "diff": d, "ci95": [lo, hi], "p_not_better": p,
                "company_cluster_ci95": [clo, chi], "company_cluster_p_not_better": cp}

    # Breakdown by question type for single-doc, all questions
    report["by_type_single_doc_hit@5"] = {}
    for method in Retrievers.METHODS:
        res = per_q[("single-doc", method)]["hit@5"]
        report["by_type_single_doc_hit@5"][method] = {
            t: float(res[np.array([q.question_type == t for q in qs])].mean())
            for t in sorted({q.question_type for q in qs})}

    (out / "retrieval_results.json").write_text(json.dumps(report, indent=2))
    print_table(report)


def print_table(report: dict) -> None:
    for scope, methods in report["results"].items():
        print(f"\n== {scope} ==")
        print(f"{'method':<24}{'split':<6}{'hit@1':>7}{'hit@3':>7}{'hit@5':>7}{'hit@10':>8}{'MRR':>7}{'doc@5':>7}   hit@5 95% CI")
        for method, splits in methods.items():
            for split in ("all", "test"):
                r = splits[split]
                lo, hi = r["hit@5_ci95"]
                print(f"{method:<24}{split:<6}{r['hit@1']:>7.3f}{r['hit@3']:>7.3f}{r['hit@5']:>7.3f}"
                      f"{r['hit@10']:>8.3f}{r['mrr']:>7.3f}{r['doc_hit@5']:>7.3f}   [{lo:.3f}, {hi:.3f}]")
    print("\npaired bootstrap on held-out companies (hit@5 vs bm25):")
    for k, v in report["significance_test_split"].items():
        print(f"  {k:<45} diff {v['diff']:+.3f}  question CI [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"
              f"  company-cluster CI [{v['company_cluster_ci95'][0]:+.3f}, {v['company_cluster_ci95'][1]:+.3f}]"
              f"  p={v['company_cluster_p_not_better']:.3f}")


if __name__ == "__main__":
    main()
