from autoeval.config import DEFAULT_SEED
from autoeval.evals.suite import load_suite
from autoeval.run_eval import evaluate_suite


def test_determinism_same_seed_same_scores():
    suite = load_suite()

    one = evaluate_suite(suite=suite, seed=DEFAULT_SEED)
    two = evaluate_suite(suite=suite, seed=DEFAULT_SEED)

    assert one["fitness"] == two["fitness"]
    assert one["metrics"]["editable_scores"] == two["metrics"]["editable_scores"]
    assert one["metrics"]["holdout_scores"] == two["metrics"]["holdout_scores"]
