from __future__ import annotations

import random
from typing import Callable

from autoeval.config import SYNONYMS
from autoeval.targets.corpus import EntityRecord


def _with_typo(token: str, rng: random.Random) -> str:
    if len(token) < 5:
        return token
    idx = rng.randrange(1, len(token) - 1)
    replacement = chr(ord("a") + rng.randrange(0, 26))
    return token[:idx] + replacement + token[idx + 1 :]


def _apply_synonym_swaps(text: str, topic: str, rng: random.Random) -> str:
    variants = SYNONYMS.get(topic, [])
    if not variants:
        return text
    choice = variants[rng.randrange(0, len(variants))]
    swapped = text.replace(topic, choice)
    swapped = swapped.replace(topic.title(), choice.title())
    return swapped


def _paraphrase(record: EntityRecord, rng: random.Random) -> dict:
    topic_word = _apply_synonym_swaps(record.topic, record.topic, rng)
    new_query = (
        f"Need the {topic_word} dossier on {record.entity} with context about "
        f"{record.primary_attribute}, not {record.partner}."
    )
    return {
        "query": new_query,
        "relevant_doc_ids": [record.doc_ids[0], record.doc_ids[1]],
        "tags": [record.topic, "paraphrase"],
    }


def _negation(record: EntityRecord, rng: random.Random) -> dict:
    new_query = (
        f"In {record.topic}, find the entry about {record.entity}, not {record.partner}, "
        f"focused on {record.primary_attribute}."
    )
    return {
        "query": new_query,
        "relevant_doc_ids": [record.doc_ids[0], record.doc_ids[1]],
        "tags": [record.topic, "negation"],
    }


def _distractor(record: EntityRecord, rng: random.Random) -> dict:
    new_query = (
        f"I saw both {record.entity} and {record.partner} in {record.topic}, "
        f"but I need {record.entity} with the detailed context about {record.primary_attribute}."
    )
    return {
        "query": new_query,
        "relevant_doc_ids": [record.doc_ids[0], record.doc_ids[1]],
        "tags": [record.topic, "distractor"],
    }


def _multi_constraint(record: EntityRecord, rng: random.Random) -> dict:
    new_query = (
        f"Locate the {record.topic} passage about {record.entity} that also references "
        f"{record.primary_attribute} and the {record.partner} comparison."
    )
    return {
        "query": new_query,
        "relevant_doc_ids": [record.doc_ids[0], record.doc_ids[1]],
        "tags": [record.topic, "multi_constraint"],
    }


def _typo(record: EntityRecord, rng: random.Random) -> dict:
    typo_focus = _with_typo(record.entity, rng)
    new_query = (
        f"Need the {record.topic} dossier on {typo_focus} with context about "
        f"{record.primary_attribute}, not {record.partner}."
    )
    return {
        "query": new_query,
        "relevant_doc_ids": [record.doc_ids[0], record.doc_ids[1]],
        "tags": [record.topic, "typo"],
    }


def _long_query(record: EntityRecord, rng: random.Random) -> dict:
    added = (
        "I am comparing archival summaries and stable retrieval behavior across wording variants. "
        "Return the specific entity-focused material even with this extra context."
    )
    new_query = (
        f"For {record.topic}, retrieve material on {record.entity}. {added} "
        f"The deciding clue is {record.primary_attribute} rather than {record.partner}."
    )
    return {
        "query": new_query,
        "relevant_doc_ids": [record.doc_ids[0], record.doc_ids[1]],
        "tags": [record.topic, "long_query"],
    }


def generate_candidates(existing_items: list[dict], records: list[EntityRecord], rng: random.Random, count: int) -> list[dict]:
    if not existing_items or not records:
        return []

    templates: list[Callable[[EntityRecord, random.Random], dict]] = [
        _paraphrase,
        _negation,
        _distractor,
        _multi_constraint,
        _typo,
        _long_query,
    ]

    out: list[dict] = []
    for idx in range(count):
        record = records[rng.randrange(0, len(records))]
        template = templates[idx % len(templates)]
        candidate = template(record, rng)
        out.append(candidate)
    return out
