"""Maximal Marginal Relevance (MMR) diversity re-ranking.

Plain top-k retrieval often returns near-duplicate chunks: overlapping
windows of the same paragraph all score highly and crowd out chunks that
cover a different aspect of the question. MMR re-ranks a wider candidate
pool greedily, at each step picking the chunk that maximises

    lambda * relevance - (1 - lambda) * max similarity to already-picked

so ``lambda=1`` is pure relevance (the original order) and ``lambda=0``
is pure diversity after the first pick (the most relevant chunk is
always picked first, whatever lambda is).

Relevance is the candidate's retrieval ``score`` normalised by the best
score in the pool, which puts vector cosine scores and hybrid /
multi-query RRF scores on the same 0-1 scale as the similarity term.
Similarity between chunks is term-frequency cosine over the shared
tokenizer (:func:`app.hybrid.tokenize`), so it works fully offline —
no embeddings needed.
"""

import math
from collections import Counter
from typing import Dict, List, Sequence

from .hybrid import tokenize


def _tf_counter(text: str) -> Counter:
    return Counter(tokenize(text or ""))


def text_cosine(text_a: str, text_b: str) -> float:
    """Term-frequency cosine similarity of two texts, in [0, 1].

    Uses the hybrid tokenizer (stopwords dropped, light stemming), so
    texts differing only in stopwords or pluralisation count as
    identical. Empty / stopword-only texts have no direction and score
    0.0 against everything, including each other.
    """
    return _counter_cosine(_tf_counter(text_a), _tf_counter(text_b))


def _counter_cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(count * b.get(tok, 0) for tok, count in a.items())
    if dot == 0:
        return 0.0
    norm_a = math.sqrt(sum(c * c for c in a.values()))
    norm_b = math.sqrt(sum(c * c for c in b.values()))
    return dot / (norm_a * norm_b)


def validate_mmr_lambda(mmr_lambda) -> float:
    """Return ``mmr_lambda`` as a float, rejecting values outside [0, 1]."""
    try:
        value = float(mmr_lambda)
    except (TypeError, ValueError):
        raise ValueError("mmr_lambda must be a number between 0 and 1.")
    # NaN fails both comparisons below, so check it explicitly.
    if math.isnan(value) or not 0.0 <= value <= 1.0:
        raise ValueError("mmr_lambda must be between 0 and 1.")
    return value


def mmr_rerank(
    candidates: Sequence[Dict], top_k: int, mmr_lambda: float
) -> List[Dict]:
    """Greedily re-rank ``candidates`` by MMR, keeping at most ``top_k``.

    Each candidate is a hit dict with at least ``text`` and ``score``
    (its retrieval relevance, higher is better). The returned hits are
    copies in MMR pick order, each annotated with ``mmr_score`` — the
    objective value at the step it was picked (for the first pick, its
    normalised relevance). The original ``score`` is left untouched.
    Ties break by original pool order, so the result is deterministic.
    """
    lam = validate_mmr_lambda(mmr_lambda)
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    pool = list(candidates)
    if not pool:
        return []

    best = max(float(c.get("score") or 0.0) for c in pool)
    relevance = [
        (float(c.get("score") or 0.0) / best) if best > 0 else 0.0
        for c in pool
    ]
    counters = [_tf_counter(c.get("text", "")) for c in pool]

    remaining = list(range(len(pool)))
    picked: List[int] = []
    picked_scores: List[float] = []
    while remaining and len(picked) < top_k:
        best_idx = None
        best_value = None
        for idx in remaining:
            if picked:
                redundancy = max(
                    _counter_cosine(counters[idx], counters[p]) for p in picked
                )
                value = lam * relevance[idx] - (1.0 - lam) * redundancy
            else:
                value = relevance[idx]
            if best_value is None or value > best_value:
                best_idx, best_value = idx, value
        picked.append(best_idx)
        picked_scores.append(best_value)
        remaining.remove(best_idx)

    out = []
    for idx, value in zip(picked, picked_scores):
        hit = dict(pool[idx])
        hit["mmr_score"] = round(value, 6)
        out.append(hit)
    return out
