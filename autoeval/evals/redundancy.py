from __future__ import annotations

import re

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_query(text: str) -> set[str]:
    return set(TOKEN_RE.findall(text.lower()))


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / float(len(union))


def max_similarity(query: str, existing_queries: list[str]) -> float:
    tokens = tokenize_query(query)
    best = 0.0
    for other in existing_queries:
        sim = jaccard(tokens, tokenize_query(other))
        if sim > best:
            best = sim
    return best


def redundancy_score(new_queries: list[str], existing_queries: list[str]) -> float:
    if not new_queries:
        return 0.0
    vals = [max_similarity(query, existing_queries) for query in new_queries]
    return sum(vals) / float(len(vals))


def suite_redundancy(items: list[dict[str, object]]) -> float:
    if len(items) < 2:
        return 0.0
    queries = [str(item["query"]) for item in items]
    sims: list[float] = []
    for i, query in enumerate(queries):
        others = queries[:i] + queries[i + 1 :]
        if not others:
            continue
        sims.append(max_similarity(query, others))
    if not sims:
        return 0.0
    sims.sort(reverse=True)
    focus = max(1, int(0.2 * len(sims)))
    head = sims[:focus]
    return sum(head) / float(len(head))
