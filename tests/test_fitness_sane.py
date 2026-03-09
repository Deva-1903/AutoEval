from autoeval.evals.suite import load_suite
from autoeval.run_eval import evaluate_suite


def test_fitness_ordering_sane():
    suite = load_suite()
    report = evaluate_suite(suite=suite)
    scores = report["metrics"]["editable_scores"]

    ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    assert ordered[0][0] == "hybrid"
    assert ordered[-1][0] == "random"

    assert scores["bm25"] >= scores["keyword"]
    assert scores["tfidf"] >= scores["keyword"]
