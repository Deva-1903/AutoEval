from autoeval.evals.suite import load_suite, validate_suite
from autoeval.targets.corpus import load_corpus


def test_schema_validation_clean():
    suite = load_suite()
    corpus = load_corpus()

    issues = validate_suite(suite, set(corpus.doc_ids))
    assert issues["editable"] == []
    assert issues["holdout"] == []
