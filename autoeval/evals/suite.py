from __future__ import annotations

from dataclasses import dataclass

from autoeval.config import HOLDOUT_EVAL_PATH, SEED_EVAL_PATH
from autoeval.evals.schema import normalize_item, validate_items
from autoeval.utils import read_jsonl


@dataclass
class EvalSuite:
    editable: list[dict]
    holdout: list[dict]


def load_editable_items() -> list[dict]:
    return [normalize_item(row) for row in read_jsonl(SEED_EVAL_PATH)]


def load_holdout_items() -> list[dict]:
    return [normalize_item(row) for row in read_jsonl(HOLDOUT_EVAL_PATH)]


def load_suite() -> EvalSuite:
    return EvalSuite(editable=load_editable_items(), holdout=load_holdout_items())


def validate_suite(suite: EvalSuite, corpus_doc_ids: set[str]) -> dict[str, list[str]]:
    editable_issues = validate_items(suite.editable, corpus_doc_ids)
    holdout_issues = validate_items(suite.holdout, corpus_doc_ids)
    return {
        "editable": [f"#{iss.index}: {iss.message}" for iss in editable_issues],
        "holdout": [f"#{iss.index}: {iss.message}" for iss in holdout_issues],
    }
