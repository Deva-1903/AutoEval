from __future__ import annotations

from typing import Mapping

from autoeval.config import (
    BAD_SYSTEMS,
    COST_COEF,
    DP_EDITABLE_WEIGHT,
    DP_HOLDOUT_WEIGHT,
    FLAKINESS_COEF,
    GOOD_SYSTEMS,
    REDUNDANCY_COEF,
)


def pairwise_auc(good_scores: list[float], bad_scores: list[float]) -> float:
    if not good_scores or not bad_scores:
        return 0.0
    total = 0.0
    count = 0
    for g in good_scores:
        for b in bad_scores:
            if g > b:
                total += 1.0
            elif g == b:
                total += 0.5
            count += 1
    return total / float(count)


def discriminative_power(per_system_score: Mapping[str, float]) -> float:
    good = [per_system_score.get(name, 0.0) for name in GOOD_SYSTEMS]
    bad = [per_system_score.get(name, 0.0) for name in BAD_SYSTEMS]
    return pairwise_auc(good, bad)


def estimate_cost_seconds(total_items: int, num_systems: int, k: int) -> float:
    # Deterministic runtime proxy used for repeatable fitness.
    return (total_items * num_systems * max(1, k)) / 5000.0


def compute_fitness(
    dp_editable: float,
    dp_holdout: float,
    cost_seconds: float,
    redundancy: float,
    flakiness: float,
) -> dict[str, float]:
    dp_total = DP_EDITABLE_WEIGHT * dp_editable + DP_HOLDOUT_WEIGHT * dp_holdout
    fitness = dp_total - COST_COEF * cost_seconds - REDUNDANCY_COEF * redundancy - FLAKINESS_COEF * flakiness
    return {
        "dp_editable": dp_editable,
        "dp_holdout": dp_holdout,
        "dp_total": dp_total,
        "cost_seconds": cost_seconds,
        "redundancy": redundancy,
        "flakiness": flakiness,
        "fitness": fitness,
    }
