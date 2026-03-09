from __future__ import annotations

import hashlib
import random

from autoeval.systems.base import Retriever


class RandomRetriever(Retriever):
    name = "random"

    def __init__(self, doc_ids: list[str], seed: int):
        self.doc_ids = list(doc_ids)
        self.seed = seed

    def _query_seed(self, query: str) -> int:
        digest = hashlib.sha256(f"{self.seed}::{query}".encode("utf-8")).hexdigest()
        return int(digest[:16], 16)

    def retrieve(self, query: str, k: int) -> list[str]:
        rng = random.Random(self._query_seed(query))
        if k >= len(self.doc_ids):
            ids = self.doc_ids[:]
            rng.shuffle(ids)
            return ids
        return rng.sample(self.doc_ids, k)
