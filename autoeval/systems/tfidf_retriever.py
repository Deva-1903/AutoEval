from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from autoeval.systems.base import Retriever


class TFIDFRetriever(Retriever):
    name = "tfidf"

    def __init__(self, docs: list[dict]):
        self.doc_ids = [doc["doc_id"] for doc in docs]
        corpus = [f"{doc['title']} {doc['text']}" for doc in docs]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        self.doc_matrix = self.vectorizer.fit_transform(corpus)

    def retrieve(self, query: str, k: int) -> list[str]:
        q = self.vectorizer.transform([query])
        scores = (self.doc_matrix @ q.T).toarray().ravel()
        order = np.argsort(-scores, kind="mergesort")
        return [self.doc_ids[idx] for idx in order[:k]]
