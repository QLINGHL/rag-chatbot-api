"""Minimum-score threshold for retrieval hits.

Plain top-k retrieval always returns ``top_k`` chunks, however weak the
match: ask a tenant about something its documents never mention and the
least-irrelevant chunks still ground the answer. A ``min_score``
threshold drops every hit whose final retrieval ``score`` is below it,
so weak matches never enter the prompt — and when *every* hit is below
the threshold the caller can say so, instead of answering from noise.

The threshold is judged on the hit's final ``score``, and that score's
scale depends on the retrieval path, so one number does not fit all:

* **Vector-only** hits carry the Qdrant cosine similarity, in
  [-1, 1]. A threshold like 0.3-0.7 is the useful range.
* **Hybrid** hits carry the Reciprocal Rank Fusion score of the vector
  and BM25 rankings (K=60): each ranking contributes at most
  ``1 / 61``, so even a chunk ranked first by both sides scores only
  about 0.033. A threshold like 0.01-0.03 is the useful range; 0.5
  blocks everything.
* **Multi-query** hits likewise carry an RRF score over the per-variant
  rankings — same order of magnitude as hybrid (each variant
  contributes at most ``1 / 61``), not a cosine.

``min_score=None`` (the default) disables the threshold and behaviour
is exactly as before.
"""

import math
from typing import Dict, List, Sequence, Tuple


def validate_min_score(min_score) -> float:
    """Return ``min_score`` as a float, rejecting values outside [-1, 1].

    The bounds cover every score a hit can carry: cosine similarity
    lives in [-1, 1] and RRF scores in (0, 1), so a threshold outside
    [-1, 1] can only be a mistake (above 1 blocks everything, below -1
    blocks nothing). Booleans are rejected even though ``bool`` is an
    ``int`` subclass — ``min_score=True`` is never meant as 1.0.
    """
    if isinstance(min_score, bool):
        raise ValueError("min_score must be a number between -1 and 1.")
    try:
        value = float(min_score)
    except (TypeError, ValueError):
        raise ValueError("min_score must be a number between -1 and 1.")
    # NaN fails both comparisons below, so check it explicitly; the
    # range check also rejects +/-infinity.
    if math.isnan(value) or not -1.0 <= value <= 1.0:
        raise ValueError("min_score must be between -1 and 1.")
    return value


def filter_by_min_score(
    hits: Sequence[Dict], min_score: float
) -> Tuple[List[Dict], int]:
    """Split ``hits`` into (kept, dropped_count) at the threshold.

    A hit is kept when its final ``score`` is at least ``min_score``
    (the boundary itself passes); a missing score counts as 0.0.
    Order is preserved — this is a gate, not a re-ranking.
    """
    threshold = validate_min_score(min_score)
    kept = [
        hit for hit in hits if float(hit.get("score") or 0.0) >= threshold
    ]
    return kept, len(hits) - len(kept)
