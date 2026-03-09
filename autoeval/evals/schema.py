from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from autoeval.config import STOPWORDS

TOKEN_RE = re.compile(r"[a-z0-9]+")
DOC_ID_RE = re.compile(r"\bd\d{4}\b", re.IGNORECASE)


@dataclass
class ValidationIssue:
    index: int
    message: str


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def normalize_item(raw: dict[str, Any]) -> dict[str, Any]:
    item = {
        "query": str(raw.get("query", "")).strip(),
        "relevant_doc_ids": list(raw.get("relevant_doc_ids", [])),
        "tags": list(raw.get("tags", [])),
    }
    return item


def validate_item(item: dict[str, Any], corpus_doc_ids: set[str]) -> list[str]:
    issues: list[str] = []
    query = str(item.get("query", "")).strip()
    rel_ids = item.get("relevant_doc_ids", [])
    tags = set(item.get("tags", []))

    if len(query) < 6 or len(query) > 180:
        issues.append("query length must be between 6 and 180 chars")

    if not isinstance(rel_ids, list) or not rel_ids:
        issues.append("relevant_doc_ids must be a non-empty list")
    else:
        missing = [doc_id for doc_id in rel_ids if doc_id not in corpus_doc_ids]
        if missing:
            issues.append(f"relevant_doc_ids missing in corpus: {missing[:3]}")

    if DOC_ID_RE.search(query):
        issues.append("query contains literal doc_id leak")

    tokens = tokenize(query)
    non_stop = [tok for tok in tokens if tok not in STOPWORDS]
    if len(non_stop) < 2:
        issues.append("query must include at least 2 non-stopword tokens")

    # Guardrail: reject bare single-entity prompts unless explicitly tagged.
    compact_tokens = [tok for tok in non_stop if len(tok) > 2]
    if "entity_lookup" not in tags and len(compact_tokens) <= 2 and len(tokens) <= 4:
        issues.append("query is too close to a single-entity lookup without entity_lookup tag")

    return issues


def validate_items(items: list[dict[str, Any]], corpus_doc_ids: set[str]) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    for idx, raw in enumerate(items):
        item = normalize_item(raw)
        errors = validate_item(item, corpus_doc_ids)
        for err in errors:
            issues.append(ValidationIssue(index=idx, message=err))
    return issues
