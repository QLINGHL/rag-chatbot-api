"""Answer citation verification: is each sentence grounded in the chunks?

Retrieval controls (``min_score``, the document filter, MMR) decide what
may ground an answer; they cannot tell whether the answer that came
back actually stayed inside those chunks. An LLM can still invent a
detail, and even a faithful-looking answer can quietly change a number.
``verify_citations`` checks the finished answer sentence by sentence
against the retrieved chunks, fully offline:

* the answer is split into sentences (decimals like ``3.5`` and
  abbreviations like ``e.g.`` do not split, CJK terminators do);
* each sentence's content tokens (the shared hybrid tokenizer:
  stopwords dropped, light stemming, CJK single characters) are
  compared with every chunk — ``overlap`` is the share of the
  sentence's tokens that appear in the best-matching chunk;
* a sentence is ``supported`` when that overlap reaches the threshold
  (default 0.5) **and** every number in the sentence appears somewhere
  in the retrieved chunks. The number guard catches the classic
  hallucination shape "refund within 90 days" against a chunk that
  says 30: word overlap alone would call it supported;
* ``[1]``-style citation markers the prompt asks for are ignored by
  the check (they are not numbers in the claim), and the offline
  extractive answer's preamble ("Based on the uploaded documents...")
  is not treated as a claim — the quoted passage after it is checked
  like any other answer, so LLM and extractive answers go through
  exactly the same path.

This is a lexical check, not a proof: a heavily paraphrased true
sentence can score below the threshold and be flagged ``unsupported``
for a human to review, and a sentence that reuses the chunk's words to
say the opposite can pass. What it reliably catches is sentences whose
vocabulary — or numbers — never appear in the retrieved text at all.
"""

import math
import re
from typing import Dict, List, Sequence

from .hybrid import tokenize

DEFAULT_THRESHOLD = 0.5

# The offline extractive fallback's framing line (see
# ``app.main.generate_answer``); framing is not a factual claim.
EXTRACTIVE_PREAMBLE = (
    "Based on the uploaded documents, the most relevant passage is:"
)

_CITATION_MARKER_RE = re.compile(r"\[\d+\]")
_NUMBER_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
_ABBREV_RE = re.compile(
    r"\b(?:e\.g|i\.e|mr|mrs|ms|dr|st|vs|etc|approx)\.", re.IGNORECASE
)
_DECIMAL_RE = re.compile(r"(\d)\.(\d)")
_SENTENCE_RE = re.compile(r"[^.!?。！？]+(?:[.!?。！？]+[\"'”’)\]]*)?")
_LINE_PREFIX_RE = re.compile(r"^(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+)")
_HAS_CONTENT_RE = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]")


def split_sentences(text: str) -> List[str]:
    """Split ``text`` into sentences, one claim-sized piece at a time.

    Lines are split first (headings and bullet items are their own
    pieces, list markers stripped), then each line on sentence
    terminators (``. ! ?`` and the CJK ``。！？``). Decimals
    (``3.5 days``) and common abbreviations (``e.g.``, ``Dr.``) do not
    end a sentence. Pieces with no letter, digit or CJK character are
    dropped.
    """
    if not text or not text.strip():
        return []
    sentences: List[str] = []
    for line in text.splitlines():
        line = _LINE_PREFIX_RE.sub("", line.strip())
        if not line:
            continue
        # Protect dots that are not sentence ends, split, restore.
        protected = _DECIMAL_RE.sub(
            lambda m: m.group(1) + "\x00" + m.group(2), line
        )
        protected = _ABBREV_RE.sub(
            lambda m: m.group(0).replace(".", "\x00"), protected
        )
        for piece in _SENTENCE_RE.findall(protected):
            piece = piece.replace("\x00", ".").strip()
            if piece and _HAS_CONTENT_RE.search(piece):
                sentences.append(piece)
    return sentences


def _numbers(text: str) -> set:
    """Numbers in ``text`` as normalised strings (``1,000`` == ``1000``,
    ``30.0`` == ``30``), citation markers excluded by the caller."""
    out = set()
    for raw in _NUMBER_RE.findall(text):
        value = raw.replace(",", "")
        if "." in value:
            value = value.rstrip("0").rstrip(".")
        out.add(value.lstrip("0") or "0")
    return out


def _validate_threshold(threshold) -> float:
    if isinstance(threshold, bool):
        raise ValueError("threshold must be a number between 0 and 1.")
    try:
        value = float(threshold)
    except (TypeError, ValueError):
        raise ValueError("threshold must be a number between 0 and 1.")
    if math.isnan(value) or not 0.0 <= value <= 1.0:
        raise ValueError("threshold must be between 0 and 1.")
    return value


def verify_citations(
    answer: str,
    contexts: Sequence[Dict],
    threshold: float = DEFAULT_THRESHOLD,
) -> Dict:
    """Check every sentence of ``answer`` against the retrieved chunks.

    ``contexts`` are hit dicts with ``text`` / ``source`` /
    ``chunk_index`` (exactly what ``RagStore.search`` returns).
    Returns ``{"citations": [...], "supported_count": n,
    "unsupported_count": m}`` where each citation is::

        {"sentence": str, "status": "supported" | "unsupported",
         "supported": bool, "overlap": float,
         "source": filename | None, "chunk_index": int | None,
         "missing_numbers": [str]}

    ``source`` / ``chunk_index`` name the best-matching chunk, or are
    ``None`` when no chunk shares a single content token with the
    sentence (nothing to attribute it to). Sentences with no content
    tokens at all (pure stopwords) carry no checkable claim and are
    skipped. With no contexts, every checkable sentence is
    unsupported.
    """
    limit = _validate_threshold(threshold)
    text = (answer or "").lstrip()
    if text.startswith(EXTRACTIVE_PREAMBLE):
        text = text[len(EXTRACTIVE_PREAMBLE):]

    chunk_tokens = [set(tokenize(c.get("text") or "")) for c in contexts]
    context_numbers: set = set()
    for chunk in contexts:
        context_numbers |= _numbers(
            _CITATION_MARKER_RE.sub("", chunk.get("text") or "")
        )

    citations: List[Dict] = []
    for sentence in split_sentences(text):
        claim = _CITATION_MARKER_RE.sub("", sentence)
        tokens = set(tokenize(claim))
        if not tokens:
            continue
        best_idx = None
        best_overlap = 0.0
        for idx, known in enumerate(chunk_tokens):
            overlap = len(tokens & known) / len(tokens)
            if best_idx is None or overlap > best_overlap:
                best_idx, best_overlap = idx, overlap
        missing_numbers = sorted(_numbers(claim) - context_numbers)
        supported = (
            best_idx is not None
            and best_overlap > 0.0
            and best_overlap >= limit
            and not missing_numbers
        )
        attributed = best_idx is not None and best_overlap > 0.0
        citations.append(
            {
                "sentence": sentence,
                "status": "supported" if supported else "unsupported",
                "supported": supported,
                "overlap": round(best_overlap, 6),
                "source": contexts[best_idx].get("source")
                if attributed
                else None,
                "chunk_index": contexts[best_idx].get("chunk_index")
                if attributed
                else None,
                "missing_numbers": missing_numbers,
            }
        )
    unsupported = sum(1 for c in citations if not c["supported"])
    return {
        "citations": citations,
        "supported_count": len(citations) - unsupported,
        "unsupported_count": unsupported,
    }
