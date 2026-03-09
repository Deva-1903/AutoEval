from __future__ import annotations

from autoeval.systems.base import Retriever
from autoeval.systems.bm25_retriever import BM25Retriever
from autoeval.systems.hybrid_retriever import HybridRetriever
from autoeval.systems.keyword_retriever import KeywordRetriever
from autoeval.systems.random_retriever import RandomRetriever
from autoeval.systems.tfidf_retriever import TFIDFRetriever
from autoeval.targets.corpus import Corpus


def build_systems(corpus: Corpus, seed: int) -> dict[str, Retriever]:
    docs = corpus.docs
    return {
        "hybrid": HybridRetriever(docs),
        "bm25": BM25Retriever(docs),
        "tfidf": TFIDFRetriever(docs),
        "keyword": KeywordRetriever(docs),
        "random": RandomRetriever(corpus.doc_ids, seed=seed),
    }


__all__ = ["build_systems"]
