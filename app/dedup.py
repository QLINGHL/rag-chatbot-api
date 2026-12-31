"""Near-duplicate chunk suppression at ingestion time.

Re-uploading a document — or uploading a revised edition whose boilerplate
paragraphs barely changed — otherwise stores the same passage several
times. Retrieval then spends its top-k on copies of one chunk (MMR can
demote them at query time, see :mod:`app.mmr`), and every copy is embedded
and stored again. This module lets ingestion skip a new chunk that is
already represented in the tenant's collection:

* **Exact duplicates** are caught by a SHA-256 hash of the normalised
  chunk text (case-folded, whitespace collapsed), so the same paragraph
  re-uploaded with different line breaks or capitalisation still matches.
* **Near-duplicates** are caught by term-frequency cosine over the shared
  tokenizer (:func:`app.hybrid.tokenize`) — the same similarity MMR uses
  for redundancy — so a paragraph with a few words edited is skipped when
  its similarity to an existing chunk reaches the threshold (default
  0.9).

Comparison is always *within one tenant*: the caller passes the tenant's
own existing chunks, and chunks kept from the current upload join the
reference set as they are accepted, so duplicates inside a single upload
are suppressed too. A chunk that shares no content token with any
existing chunk cannot reach a positive threshold, so candidates are
pruned through a token inverted index instead of comparing every pair —
ingesting into a large collection stays proportional to the overlap, not
to the collection size squared.
"""

import hashlib
import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Sequence

from .mmr import _counter_cosine, _tf_counter

# A chunk is a near-duplicate when its TF-cosine to the closest existing
# chunk reaches this. 0.9 keeps genuinely revised paragraphs (a changed
# number in a long chunk still scores above it — lower the threshold only
# with that in mind) while letting new material through.
DEFAULT_DEDUP_THRESHOLD = 0.9

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Case-fold and collapse whitespace, for exact-duplicate hashing."""
    return _WHITESPACE_RE.sub(" ", (text or "").casefold()).strip()


def chunk_hash(text: str) -> str:
    """SHA-256 of the normalised chunk text (hex digest)."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def validate_dedup_threshold(threshold) -> float:
    """Return ``threshold`` as a float, rejecting values outside (0, 1].

    Zero is rejected rather than meaning "skip everything": cosine is
    never negative here, so a 0 threshold would suppress every chunk
    after the first, which is never what an upload wants. Booleans are
    rejected too — ``True`` is not a similarity threshold.
    """
    if isinstance(threshold, bool):
        raise ValueError("dedup_threshold must be a number in (0, 1].")
    try:
        value = float(threshold)
    except (TypeError, ValueError):
        raise ValueError("dedup_threshold must be a number in (0, 1].")
    if math.isnan(value) or math.isinf(value) or not 0.0 < value <= 1.0:
        raise ValueError("dedup_threshold must be in (0, 1].")
    return value


class DedupIndex:
    """Reference set of already-stored chunks to test new chunks against.

    Seeded with the tenant's existing chunks (``{"text", "source",
    "chunk_index"}`` dicts, optionally carrying a stored ``chunk_hash``
    from ingestion — chunks indexed before hashes were recorded get one
    computed from their text). :meth:`add` grows the set with chunks kept
    from the current upload, so intra-upload duplicates are caught.
    """

    def __init__(self, existing: Sequence[Dict] = ()):
        self._chunks: List[Dict] = []
        self._counters: List[Counter] = []
        self._by_hash: Dict[str, int] = {}
        self._by_token: Dict[str, List[int]] = defaultdict(list)
        for chunk in existing:
            self.add(chunk)

    def __len__(self) -> int:
        return len(self._chunks)

    def add(self, chunk: Dict) -> None:
        """Add a kept chunk to the reference set."""
        idx = len(self._chunks)
        text = chunk.get("text", "")
        digest = chunk.get("chunk_hash") or chunk_hash(text)
        self._chunks.append(
            {
                "text": text,
                "source": chunk.get("source"),
                "chunk_index": chunk.get("chunk_index"),
                "chunk_hash": digest,
            }
        )
        counter = _tf_counter(text)
        self._counters.append(counter)
        # First chunk with a given hash stays the reported match.
        self._by_hash.setdefault(digest, idx)
        for token in counter:
            self._by_token[token].append(idx)

    def find_duplicate(self, text: str, threshold: float) -> Dict | None:
        """Closest existing chunk to ``text`` if it counts as a duplicate.

        Returns ``{"source", "chunk_index", "similarity", "exact"}`` for
        the best match at or above ``threshold`` — an exact-hash match
        reports ``similarity`` 1.0 and ``exact`` True — or ``None`` when
        nothing reaches the threshold (genuinely new content).
        """
        threshold = validate_dedup_threshold(threshold)
        exact_idx = self._by_hash.get(chunk_hash(text))
        if exact_idx is not None:
            match = self._chunks[exact_idx]
            return {
                "source": match["source"],
                "chunk_index": match["chunk_index"],
                "similarity": 1.0,
                "exact": True,
            }
        counter = _tf_counter(text)
        if not counter:
            # No content tokens (empty / stopword-only): cosine is 0
            # against everything, and the hash check above already ran.
            return None
        candidates = set()
        for token in counter:
            candidates.update(self._by_token.get(token, ()))
        best_idx = None
        best_similarity = 0.0
        for idx in sorted(candidates):
            similarity = _counter_cosine(counter, self._counters[idx])
            if similarity > best_similarity:
                best_idx, best_similarity = idx, similarity
        if best_idx is None or best_similarity < threshold:
            return None
        match = self._chunks[best_idx]
        return {
            "source": match["source"],
            "chunk_index": match["chunk_index"],
            "similarity": round(best_similarity, 6),
            "exact": False,
        }


def partition_chunks(
    new_chunks: Sequence[Dict],
    existing: Sequence[Dict],
    threshold: float = DEFAULT_DEDUP_THRESHOLD,
) -> tuple:
    """Split ``new_chunks`` into (kept, skipped) against ``existing``.

    Each new chunk is a ``{"text", "source", "chunk_index"}`` dict.
    Kept chunks join the reference set immediately, so a paragraph
    repeated inside one upload is stored once. Each skipped entry is
    ``{"chunk_index", "matched_source", "matched_chunk_index",
    "similarity", "exact"}`` — which new chunk was dropped and the
    existing chunk it duplicates.
    """
    threshold = validate_dedup_threshold(threshold)
    index = DedupIndex(existing)
    kept: List[Dict] = []
    skipped: List[Dict] = []
    for chunk in new_chunks:
        duplicate = index.find_duplicate(chunk.get("text", ""), threshold)
        if duplicate is None:
            kept.append(chunk)
            index.add(chunk)
        else:
            skipped.append(
                {
                    "chunk_index": chunk.get("chunk_index"),
                    "matched_source": duplicate["source"],
                    "matched_chunk_index": duplicate["chunk_index"],
                    "similarity": duplicate["similarity"],
                    "exact": duplicate["exact"],
                }
            )
    return kept, skipped
