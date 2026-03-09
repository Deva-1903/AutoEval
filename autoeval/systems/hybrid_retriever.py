from __future__ import annotations

import difflib
import math
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from autoeval.config import SYNONYMS
from autoeval.systems.base import Retriever
from autoeval.targets.corpus import tokenize


class HybridRetriever(Retriever):
    name = "hybrid"

    def __init__(self, docs: list[dict], k1: float = 1.4, b: float = 0.75):
        self.doc_ids = [doc["doc_id"] for doc in docs]
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(f"{doc['title']} {doc['text']}") for doc in docs]
        self.doc_tf = [Counter(tokens) for tokens in self.doc_tokens]
        self.doc_len = np.array([len(tokens) for tokens in self.doc_tokens], dtype=float)
        self.avg_doc_len = float(self.doc_len.mean()) if len(self.doc_len) else 1.0

        df: Counter[str] = Counter()
        vocab = set()
        for tokens in self.doc_tokens:
            vocab.update(tokens)
            df.update(set(tokens))
        self.vocab = sorted(vocab)

        n_docs = len(self.doc_tokens)
        self.idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()
        }

        corpus = [f"{doc['title']} {doc['text']}" for doc in docs]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        self.doc_matrix = self.vectorizer.fit_transform(corpus)

        # Reverse map to allow query-side expansion.
        reverse: dict[str, str] = {}
        for canonical, variants in SYNONYMS.items():
            reverse[canonical] = canonical
            for v in variants:
                reverse[v] = canonical
        self.synonym_reverse = reverse

    def _normalize_tokens(self, query: str) -> list[str]:
        base = tokenize(query)
        out: list[str] = []
        for tok in base:
            tok = tok.replace("-", "")
            canonical = self.synonym_reverse.get(tok)
            if canonical is not None:
                out.append(canonical)
                out.extend([v for v in SYNONYMS.get(canonical, [])[:2]])
                continue

            if tok not in self.vocab and len(tok) >= 5:
                close = difflib.get_close_matches(tok, self.vocab, n=1, cutoff=0.82)
                if close:
                    out.append(close[0])
                    continue
            out.append(tok)
        return out

    def _bm25_scores(self, q_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(len(self.doc_ids), dtype=float)
        for idx, tf in enumerate(self.doc_tf):
            d_len = self.doc_len[idx]
            total = 0.0
            for term in q_tokens:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = f + self.k1 * (1.0 - self.b + self.b * (d_len / self.avg_doc_len))
                total += idf * ((f * (self.k1 + 1.0)) / denom)
            scores[idx] = total
        return scores

    def retrieve(self, query: str, k: int) -> list[str]:
        q_tokens = self._normalize_tokens(query)
        expanded_query = " ".join(q_tokens)

        bm25_scores = self._bm25_scores(q_tokens)
        tfidf_scores = (self.doc_matrix @ self.vectorizer.transform([expanded_query]).T).toarray().ravel()

        # Extra light phrase/bigram overlap bonus.
        phrase_bonus = np.zeros(len(self.doc_ids), dtype=float)
        bigrams = [f"{a}_{b}" for a, b in zip(q_tokens, q_tokens[1:])]
        if bigrams:
            for idx, tokens in enumerate(self.doc_tokens):
                token_set = set(tokens)
                bonus = 0.0
                for bg in bigrams:
                    left, right = bg.split("_", 1)
                    if left in token_set and right in token_set:
                        bonus += 0.2
                phrase_bonus[idx] = bonus

        combined = 0.6 * bm25_scores + 0.35 * tfidf_scores + 0.05 * phrase_bonus
        order = np.argsort(-combined, kind="mergesort")
        return [self.doc_ids[idx] for idx in order[:k]]
