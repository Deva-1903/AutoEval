from __future__ import annotations

from collections import Counter

from autoeval.systems.base import Retriever
from autoeval.targets.corpus import tokenize


class KeywordRetriever(Retriever):
    name = "keyword"

    def __init__(self, docs: list[dict]):
        self.doc_ids: list[str] = []
        self.doc_token_counts: list[Counter[str]] = []
        for doc in docs:
            self.doc_ids.append(doc["doc_id"])
            tokens = tokenize(f"{doc['title']} {doc['text']}")
            self.doc_token_counts.append(Counter(tokens))

    def retrieve(self, query: str, k: int) -> list[str]:
        q_tokens = tokenize(query)
        if not q_tokens:
            return self.doc_ids[:k]

        scored: list[tuple[float, str]] = []
        for doc_id, counts in zip(self.doc_ids, self.doc_token_counts):
            score = sum(min(1, counts.get(tok, 0)) for tok in q_tokens)
            scored.append((float(score), doc_id))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [doc_id for _, doc_id in scored[:k]]
