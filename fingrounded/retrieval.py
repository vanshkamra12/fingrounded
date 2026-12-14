"""Page retrievers over 10-K filings.

All retrievers return a ranked list of page ids ("DOC#page"). BM25 is
implemented directly on a sparse matrix so the scoring is explicit and fast
(about 14k pages; one query is a single sparse dot product).
"""
from __future__ import annotations

import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer

from .data import Page
from .glossary import expand

_TOKEN = re.compile(r"[a-z]+|\d+(?:\.\d+)?")


def tokenize(text: str) -> list[str]:
    text = text.lower().replace(",", "")
    return [t for t in _TOKEN.findall(text) if t not in ENGLISH_STOP_WORDS and len(t) > 1]


class BM25:
    def __init__(self, pages: list[Page], k1: float = 1.5, b: float = 0.75):
        self.ids = [p.pid for p in pages]
        self.cv = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
        tf = self.cv.fit_transform([p.text for p in pages]).tocsr().astype(np.float32)
        n_docs = tf.shape[0]
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.asarray(tf.sum(axis=1)).ravel()
        norm = k1 * (1 - b + b * dl / dl.mean())
        # BM25 weight per (doc, term): idf * tf*(k1+1) / (tf + norm_doc)
        rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
        data = tf.data * (k1 + 1) / (tf.data + norm[rows]) * idf[tf.indices]
        self.W = sparse.csr_matrix((data, tf.indices, tf.indptr), shape=tf.shape)

    def scores(self, query: str) -> np.ndarray:
        q = self.cv.transform([query])
        q.data[:] = 1.0  # each distinct query term counts once
        return np.asarray((self.W @ q.T).todense()).ravel()


class TfIdf:
    def __init__(self, pages: list[Page]):
        self.ids = [p.pid for p in pages]
        self.vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                                   sublinear_tf=True, ngram_range=(1, 2), min_df=2)
        self.M = self.vec.fit_transform([p.text for p in pages])

    def scores(self, query: str) -> np.ndarray:
        return np.asarray((self.M @ self.vec.transform([query]).T).todense()).ravel()


def rank(scores: np.ndarray, ids: list[str], allowed: np.ndarray | None, k: int) -> list[str]:
    s = scores.copy()
    if allowed is not None:
        s[~allowed] = -np.inf
    top = np.argpartition(-s, min(k, len(s) - 1))[:k]
    top = top[np.argsort(-s[top])]
    return [ids[i] for i in top if np.isfinite(s[i])]


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal rank fusion."""
    score: dict[str, float] = {}
    for r in rankings:
        for i, pid in enumerate(r):
            score[pid] = score.get(pid, 0.0) + 1.0 / (k + i + 1)
    return sorted(score, key=score.get, reverse=True)


class Retrievers:
    """Builds both indexes once and exposes each named method."""

    METHODS = ["bm25", "tfidf", "bm25+glossary", "tfidf+glossary", "hybrid+glossary"]
    SHARED_ONLY = ["routed+hybrid+glossary"]

    def __init__(self, pages: list[Page], router=None):
        self.pages = pages
        self.ids = [p.pid for p in pages]
        self.doc_of = np.array([p.doc_name for p in pages])
        self.bm25 = BM25(pages)
        self.tfidf = TfIdf(pages)
        self.router = router

    def route(self, query: str) -> str:
        return self.router.route(query, self.bm25.scores(query), self.doc_of)

    def search(self, method: str, query: str, doc_name: str | None = None, k: int = 20) -> list[str]:
        if method == "routed+hybrid+glossary":
            # shared setting: pick the filing from the question, then search inside it
            return self.search("hybrid+glossary", query, doc_name or self.route(query), k)
        allowed = (self.doc_of == doc_name) if doc_name else None
        depth = max(k, 100)
        if method == "bm25":
            return rank(self.bm25.scores(query), self.ids, allowed, k)
        if method == "tfidf":
            return rank(self.tfidf.scores(query), self.ids, allowed, k)
        eq = expand(query)
        if method == "bm25+glossary":
            return rank(self.bm25.scores(eq), self.ids, allowed, k)
        if method == "tfidf+glossary":
            return rank(self.tfidf.scores(eq), self.ids, allowed, k)
        if method == "hybrid+glossary":
            a = rank(self.bm25.scores(eq), self.ids, allowed, depth)
            b = rank(self.tfidf.scores(eq), self.ids, allowed, depth)
            return rrf([a, b])[:k]
        raise ValueError(method)
