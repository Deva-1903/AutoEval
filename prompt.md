# AutoEval Agent Prompt

Goal: evolve the editable retrieval eval suite so that it better separates known-good retrievers from known-bad retrievers, while preserving validity and generalization.

Rules:

- Optimize fitness, not raw suite size.
- Keep holdout read-only.
- Reject invalid, ambiguous, or answer-leaking eval items.
- Prefer candidates that increase hybrid-vs-bad separation.
- Avoid near-duplicate queries and repetitive tag distributions.
- Commit only accepted improvements with a report card.
