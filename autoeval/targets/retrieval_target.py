from __future__ import annotations

from typing import Any

from autoeval.config import DEFAULT_K
from autoeval.evals.judge import evaluate_ranking
from autoeval.evals.schema import validate_items
from autoeval.targets.base import Target
from autoeval.targets.corpus import Corpus


class RetrievalTarget(Target):
    name = "retrieval"

    def __init__(self, corpus: Corpus, systems: dict[str, Any], k: int = DEFAULT_K):
        self.corpus = corpus
        self.systems = systems
        self.k = k

    def validate_items(self, items: list[dict[str, Any]]) -> list[str]:
        issues = validate_items(items, set(self.corpus.doc_ids))
        return [f"#{iss.index}: {iss.message}" for iss in issues]

    def evaluate(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for system_name, system in self.systems.items():
            ndcgs: list[float] = []
            recalls: list[float] = []
            for item in items:
                pred = system.retrieve(item["query"], self.k)
                metrics = evaluate_ranking(pred, item["relevant_doc_ids"], self.k)
                ndcgs.append(metrics["ndcg"])
                recalls.append(metrics["recall"])
            output[system_name] = {
                "mean_ndcg": (sum(ndcgs) / len(ndcgs)) if ndcgs else 0.0,
                "mean_recall": (sum(recalls) / len(recalls)) if recalls else 0.0,
                "count": len(items),
            }
        return output
