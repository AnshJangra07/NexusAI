"""Deterministic retrieval metrics. No LLM needed."""


def unique_ids(ids: list[str]) -> list[str]:
    """Several chunks can come from one document; keep first-seen order."""
    return list(dict.fromkeys(ids))


def recall_at_k(expected: set[str], ranked: list[str], k: int) -> float:
    return len(expected & set(ranked[:k])) / len(expected)


def hit_at_k(expected: set[str], ranked: list[str], k: int) -> float:
    return float(bool(expected & set(ranked[:k])))


def reciprocal_rank(expected: set[str], ranked: list[str], k: int = 10) -> float:
    for position, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in expected:
            return 1 / position
    return 0.0
