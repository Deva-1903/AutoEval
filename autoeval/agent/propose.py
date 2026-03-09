from __future__ import annotations

import random
from dataclasses import dataclass

from autoeval.config import BATCH_ADD, CANDIDATES_PER_ITER, DEFAULT_K, MAX_REMOVE, TARGET_EDITABLE_SIZE
from autoeval.evals.generators import generate_candidates
from autoeval.evals.judge import ndcg_at_k
from autoeval.evals.redundancy import max_similarity
from autoeval.evals.schema import normalize_item, validate_item
from autoeval.targets.corpus import EntityRecord


@dataclass
class Proposal:
    updated_items: list[dict]
    added_items: list[dict]
    removed_items: list[dict]
    rejected_count: int


def _item_utility(item: dict, systems: dict[str, object], k: int = DEFAULT_K) -> float:
    good = []
    bad = []
    for name, system in systems.items():
        preds = system.retrieve(item["query"], k)
        score = ndcg_at_k(preds, item["relevant_doc_ids"], k)
        if name == "hybrid":
            good.append(score)
        elif name in {"random", "keyword"}:
            bad.append(score)
    if not good or not bad:
        return 0.0
    return (sum(good) / len(good)) - (sum(bad) / len(bad))


def propose_suite_update(
    editable_items: list[dict],
    corpus_doc_ids: set[str],
    corpus_records: list[EntityRecord],
    systems: dict[str, object],
    rng: random.Random,
    candidate_count: int = CANDIDATES_PER_ITER,
    batch_add: int = BATCH_ADD,
    max_remove: int = MAX_REMOVE,
    target_size: int = TARGET_EDITABLE_SIZE,
) -> Proposal:
    normalized = [normalize_item(item) for item in editable_items]
    existing_queries = [item["query"] for item in normalized]

    raw_candidates = generate_candidates(normalized, records=corpus_records, rng=rng, count=candidate_count)

    valid: list[dict] = []
    rejected = 0
    for candidate in raw_candidates:
        candidate = normalize_item(candidate)
        errors = validate_item(candidate, corpus_doc_ids)
        if errors:
            rejected += 1
            continue
        sim = max_similarity(candidate["query"], existing_queries + [item["query"] for item in valid])
        if sim > 0.85:
            rejected += 1
            continue
        valid.append(candidate)

    if not valid:
        return Proposal(updated_items=normalized, added_items=[], removed_items=[], rejected_count=rejected)

    scored_candidates = []
    for idx, item in enumerate(valid):
        utility = _item_utility(item, systems)
        similarity = max_similarity(item["query"], existing_queries)
        combined = utility - (0.8 * similarity)
        scored_candidates.append((combined, idx, item))
    scored_candidates.sort(key=lambda x: (-x[0], x[1]))
    selected = [item for _, _, item in scored_candidates[:batch_add]]

    updated = normalized + selected
    remove_count = max(0, len(updated) - target_size)
    remove_count = min(remove_count, max_remove)

    removed_items: list[dict] = []
    if remove_count > 0:
        scored_existing = []
        for idx, item in enumerate(normalized):
            utility = _item_utility(item, systems)
            others = existing_queries[:idx] + existing_queries[idx + 1 :]
            similarity = max_similarity(item["query"], others) if others else 0.0
            combined = utility - (0.8 * similarity)
            scored_existing.append((combined, idx, item))
        scored_existing.sort(key=lambda x: (x[0], x[1]))
        to_remove = {idx for _, idx, _ in scored_existing[:remove_count]}
        removed_items = [item for _, idx, item in scored_existing[:remove_count]]
        kept = [item for idx, item in enumerate(normalized) if idx not in to_remove]
        updated = kept + selected

    return Proposal(
        updated_items=updated,
        added_items=selected,
        removed_items=removed_items,
        rejected_count=rejected,
    )
