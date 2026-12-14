"""Retrieval metrics and bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np


def hit_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    return float(any(p in gold for p in ranked[:k]))


def full_recall_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    """1 only if every evidence page is in the top k (multi-page questions)."""
    return float(gold.issubset(ranked[:k]))


def reciprocal_rank(ranked: list[str], gold: set[str]) -> float:
    for i, p in enumerate(ranked):
        if p in gold:
            return 1.0 / (i + 1)
    return 0.0


def doc_hit_at_k(ranked: list[str], doc_name: str, k: int) -> float:
    return float(any(p.split("#")[0] == doc_name for p in ranked[:k]))


def bootstrap_ci(x: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, float, float, float]:
    """Mean difference a-b, its 95% CI, and the share of resamples where a <= b."""
    rng = np.random.default_rng(seed)
    d = a - b
    idx = rng.integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), float((means <= 0).mean())


def cluster_paired_bootstrap(a: np.ndarray, b: np.ndarray, groups: list[str], n: int = 10_000,
                             seed: int = 0) -> tuple[float, float, float, float]:
    """Paired bootstrap that resamples whole companies, not single questions.

    Questions about the same filing are correlated (same layout, same vocabulary),
    so resampling questions independently understates the variance.
    """
    rng = np.random.default_rng(seed)
    d = a - b
    uniq = sorted(set(groups))
    g_idx = [np.array([i for i, g in enumerate(groups) if g == u]) for u in uniq]
    sums = np.array([d[ix].sum() for ix in g_idx])
    counts = np.array([len(ix) for ix in g_idx])
    pick = rng.integers(0, len(uniq), size=(n, len(uniq)))
    means = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), float((means <= 0).mean())
