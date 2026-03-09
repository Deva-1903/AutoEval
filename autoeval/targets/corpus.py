from __future__ import annotations

import re
from dataclasses import dataclass

from autoeval.config import CORPUS_PATH
from autoeval.utils import read_jsonl

TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass
class Corpus:
    docs: list[dict]
    doc_ids: list[str]
    by_id: dict[str, dict]
    texts: list[str]


@dataclass(frozen=True)
class EntityRecord:
    entity: str
    topic: str
    primary_attribute: str
    secondary_attribute: str
    partner: str
    doc_ids: tuple[str, str, str]


def normalize_doc(raw: dict) -> dict:
    return {
        "doc_id": str(raw["doc_id"]),
        "title": str(raw["title"]),
        "text": str(raw["text"]),
        "tags": list(raw.get("tags", [])),
    }


def load_corpus() -> Corpus:
    docs = [normalize_doc(row) for row in read_jsonl(CORPUS_PATH)]
    by_id = {doc["doc_id"]: doc for doc in docs}
    texts = [f"{doc['title']} {doc['text']}" for doc in docs]
    doc_ids = [doc["doc_id"] for doc in docs]
    return Corpus(docs=docs, doc_ids=doc_ids, by_id=by_id, texts=texts)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def extract_entity_records(corpus: Corpus) -> list[EntityRecord]:
    records: list[EntityRecord] = []
    docs = corpus.docs

    for idx in range(0, len(docs), 3):
        trio = docs[idx : idx + 3]
        if len(trio) != 3:
            continue

        title_match = re.search(r"dossier on ([A-Za-z0-9]+) v1$", trio[0]["title"], re.IGNORECASE)
        if title_match is None:
            continue

        entity = title_match.group(1)
        topic = trio[0]["tags"][0]

        primary_match = re.search(r"centered on ([a-z -]+)\.", trio[0]["text"])
        partner_match = re.search(r"with ([A-Za-z0-9]+) when discussing", trio[0]["text"])
        secondary_match = re.search(r"describe ([a-z -]+) and", trio[1]["text"])

        if primary_match is None or partner_match is None or secondary_match is None:
            continue

        records.append(
            EntityRecord(
                entity=entity,
                topic=topic,
                primary_attribute=primary_match.group(1).strip(),
                secondary_attribute=secondary_match.group(1).strip(),
                partner=partner_match.group(1).strip(),
                doc_ids=(trio[0]["doc_id"], trio[1]["doc_id"], trio[2]["doc_id"]),
            )
        )

    return records
