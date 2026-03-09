from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from autoeval.config import DEFAULT_K, DEFAULT_SEED, OUT_DIR
from autoeval.evals.redundancy import suite_redundancy
from autoeval.evals.suite import EvalSuite, load_suite
from autoeval.fitness import compute_fitness, discriminative_power, estimate_cost_seconds
from autoeval.systems import build_systems
from autoeval.targets.corpus import load_corpus
from autoeval.targets.retrieval_target import RetrievalTarget
from autoeval.utils import ensure_dir, set_global_seed, timestamp_utc


def _mean_ndcg(metrics: dict[str, dict[str, float]]) -> dict[str, float]:
    return {name: vals["mean_ndcg"] for name, vals in metrics.items()}


def evaluate_suite(
    suite: EvalSuite,
    seed: int = DEFAULT_SEED,
    k: int = DEFAULT_K,
    systems: dict[str, Any] | None = None,
    corpus: Any | None = None,
) -> dict[str, Any]:
    set_global_seed(seed)

    corpus_obj = corpus or load_corpus()
    systems_obj = systems or build_systems(corpus_obj, seed=seed)
    target = RetrievalTarget(corpus_obj, systems_obj, k=k)

    editable_issues = target.validate_items(suite.editable)
    holdout_issues = target.validate_items(suite.holdout)

    editable_metrics = target.evaluate(suite.editable)
    holdout_metrics = target.evaluate(suite.holdout)

    editable_scores = _mean_ndcg(editable_metrics)
    holdout_scores = _mean_ndcg(holdout_metrics)

    dp_editable = discriminative_power(editable_scores)
    dp_holdout = discriminative_power(holdout_scores)

    redundancy = suite_redundancy(suite.editable)
    total_items = len(suite.editable) + len(suite.holdout)
    cost_seconds = estimate_cost_seconds(total_items=total_items, num_systems=len(systems_obj), k=k)
    flakiness = (len(editable_issues) + len(holdout_issues)) / float(max(1, total_items))

    fit = compute_fitness(
        dp_editable=dp_editable,
        dp_holdout=dp_holdout,
        cost_seconds=cost_seconds,
        redundancy=redundancy,
        flakiness=flakiness,
    )

    return {
        "timestamp": timestamp_utc(),
        "seed": seed,
        "k": k,
        "suite_sizes": {"editable": len(suite.editable), "holdout": len(suite.holdout)},
        "metrics": {
            "editable": editable_metrics,
            "holdout": holdout_metrics,
            "editable_scores": editable_scores,
            "holdout_scores": holdout_scores,
        },
        "validation": {
            "editable_issues": editable_issues,
            "holdout_issues": holdout_issues,
        },
        "fitness": fit,
    }


def run_eval_cli(suite_name: str, seed: int, k: int, out_path: Path) -> dict[str, Any]:
    if suite_name != "editable":
        raise ValueError("MVP only supports --suite editable")

    suite = load_suite()
    result = evaluate_suite(suite=suite, seed=seed, k=k)

    ensure_dir(out_path.parent)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)

    editable_scores = result["metrics"]["editable_scores"]
    print("Per-system mean nDCG@10 (editable):")
    for name in sorted(editable_scores):
        print(f"  {name:8s} {editable_scores[name]:.4f}")

    fit = result["fitness"]
    print(f"DP_editable: {fit['dp_editable']:.4f}")
    print(f"DP_holdout : {fit['dp_holdout']:.4f}")
    print(f"DP_total   : {fit['dp_total']:.4f}")
    print(
        "Penalties  : "
        f"cost={fit['cost_seconds']:.4f}, redundancy={fit['redundancy']:.4f}, flakiness={fit['flakiness']:.4f}"
    )
    print(f"Final fitness: {fit['fitness']:.4f}")
    print(f"Report written: {out_path}")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run retrieval eval suite and fitness scoring")
    parser.add_argument("--suite", default="editable", choices=["editable"])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--out", type=Path, default=OUT_DIR / "report.json")
    args = parser.parse_args()

    run_eval_cli(suite_name=args.suite, seed=args.seed, k=args.k, out_path=args.out)


if __name__ == "__main__":
    main()
