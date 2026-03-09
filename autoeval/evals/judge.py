from __future__ import annotations

import math


def recall_at_k(pred_doc_ids: list[str], relevant_doc_ids: list[str], k: int) -> float:
    if not relevant_doc_ids:
        return 0.0
    pred = pred_doc_ids[:k]
    hits = sum(1 for doc_id in relevant_doc_ids if doc_id in pred)
    return hits / float(len(relevant_doc_ids))


def precision_at_k(pred_doc_ids: list[str], relevant_doc_ids: list[str], k: int) -> float:
    pred = pred_doc_ids[:k]
    if not pred:
        return 0.0
    rel = set(relevant_doc_ids)
    hits = sum(1 for doc_id in pred if doc_id in rel)
    return hits / float(len(pred))


def _dcg(pred_doc_ids: list[str], relevant_doc_ids: set[str], k: int) -> float:
    score = 0.0
    for rank, doc_id in enumerate(pred_doc_ids[:k], start=1):
        if doc_id in relevant_doc_ids:
            score += 1.0 / math.log2(rank + 1.0)
    return score


def ndcg_at_k(pred_doc_ids: list[str], relevant_doc_ids: list[str], k: int) -> float:
    rel = set(relevant_doc_ids)
    if not rel:
        return 0.0
    dcg = _dcg(pred_doc_ids, rel, k)
    ideal_list = list(rel)
    idcg = _dcg(ideal_list, rel, min(k, len(ideal_list)))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def evaluate_ranking(pred_doc_ids: list[str], relevant_doc_ids: list[str], k: int) -> dict[str, float]:
    return {
        "recall": recall_at_k(pred_doc_ids, relevant_doc_ids, k),
        "precision": precision_at_k(pred_doc_ids, relevant_doc_ids, k),
        "ndcg": ndcg_at_k(pred_doc_ids, relevant_doc_ids, k),
    }
