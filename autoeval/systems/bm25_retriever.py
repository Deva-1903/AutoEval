from __future__ import annotations

import math
from collections import Counter

import numpy as np

from autoeval.systems.base import Retriever
from autoeval.targets.corpus import tokenize


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, docs: list[dict], k1: float = 1.5, b: float = 0.75):
        self.doc_ids = [doc["doc_id"] for doc in docs]
        self.k1 = k1
        self.b = b
        self.doc_tokens: list[list[str]] = [tokenize(f"{doc['title']} {doc['text']}") for doc in docs]
        self.doc_tf: list[Counter[str]] = [Counter(tokens) for tokens in self.doc_tokens]
        self.doc_len = np.array([len(tokens) for tokens in self.doc_tokens], dtype=float)
        self.avg_doc_len = float(self.doc_len.mean()) if len(self.doc_len) else 1.0

        df: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            df.update(set(tokens))
        n_docs = len(self.doc_tokens)
        self.idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()
        }

    def _score_doc(self, q_tokens: list[str], doc_idx: int) -> float:
        tf = self.doc_tf[doc_idx]
        d_len = self.doc_len[doc_idx]
        score = 0.0
        for term in q_tokens:
            f = tf.get(term, 0)
            if f == 0:
                continue
            idf = self.idf.get(term, 0.0)
            denom = f + self.k1 * (1.0 - self.b + self.b * (d_len / self.avg_doc_len))
            score += idf * ((f * (self.k1 + 1.0)) / denom)
        return score

    def retrieve(self, query: str, k: int) -> list[str]:
        q_tokens = tokenize(query)
        if not q_tokens:
            return self.doc_ids[:k]
        scores = [self._score_doc(q_tokens, idx) for idx in range(len(self.doc_ids))]
        order = np.argsort(-np.array(scores), kind="mergesort")
        return [self.doc_ids[idx] for idx in order[:k]]
