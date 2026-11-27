"""Multi-query retrieval: expand one question into several variants,
retrieve each variant, and fuse the rankings with RRF.

The idea is the classic multi-query RAG trick: a question phrased one way
can miss the chunk that answers it, while a rephrasing of the same question
ranks that chunk first. Fusing the per-variant rankings (same RRF scheme
as hybrid retrieval, K=60) surfaces chunks that any single phrasing
would have missed.

Variant generation has two tiers:

* With an LLM configured (``OPENAI_API_KEY`` set), the chat model is asked
  for alternative phrasings of the question — real rewordings, which is
  where multi-query retrieval earns its keep.
* Without one, the expansion is deterministic and offline: the original
  question plus a keyword-only variant (stopwords dropped, light stemming
  — the same tokenizer hybrid retrieval uses). The keyword form retrieves
  differently from the full question under both vector search (the hashing
  embedder is bag-of-words, so dropped stopwords change the vector) and
  BM25, so it is a genuine second ranking, not a duplicate.
"""

import re

import httpx

from .hybrid import tokenize

DEFAULT_NUM_VARIANTS = 3

# Matches a leading list marker ("1. ", "2) ", "- ", "• ") on a model reply.
_LEADING_MARKER_RE = re.compile(r"^\s*(?:\d+[.)]|[-•*])\s*")


def expand_query(question: str, num_variants: int = DEFAULT_NUM_VARIANTS,
                 llm_expand=None) -> list:
    """Expand ``question`` into up to ``num_variants`` distinct queries.

    The original question is always first. ``llm_expand``, when given, is
    a callable ``(question, count) -> list[str]`` returning alternative
    phrasings; its output fills the next slots. Any slots still open are
    filled by the offline keyword variant (content words only). Duplicates
    (case-insensitive) and blank candidates are dropped, so the result can
    be shorter than ``num_variants`` — e.g. a stopword-only question has
    no keyword variant, and a question the LLM rephrases identically
    yields no extra variant. An LLM failure never breaks retrieval: the
    exception is swallowed and the offline variant is used instead.
    """
    if num_variants < 1:
        raise ValueError("num_variants must be at least 1.")
    question = (question or "").strip()
    if not question:
        raise ValueError("question must not be empty.")
    variants = [question]

    def _add(candidate):
        candidate = (candidate or "").strip()
        if not candidate:
            return
        if candidate.lower() in {v.lower() for v in variants}:
            return
        variants.append(candidate)

    if llm_expand is not None and num_variants > 1:
        try:
            for candidate in llm_expand(question, num_variants - 1):
                _add(candidate)
        except Exception:
            pass  # LLM expansion is best-effort; offline fallback below.
    if len(variants) < num_variants:
        _add(" ".join(tokenize(question)))
    return variants[:num_variants]


def llm_rephrasings(question: str, count: int, settings) -> list:
    """Ask the chat model for ``count`` alternative phrasings of ``question``.

    Returns a (possibly empty) list of phrasings, one per line of the
    model's reply with list markers and quotes stripped. Any failure —
    no API key, HTTP error, malformed reply — returns ``[]`` so the
    caller can fall back to offline expansion.
    """
    if count < 1 or not settings.openai_api_key:
        return []
    try:
        resp = httpx.post(
            f"{settings.openai_base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {settings.openai_api_key}"},
            json={
                "model": settings.chat_model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You rewrite a search question into alternative "
                            "phrasings that mean the same thing. Reply with "
                            "one phrasing per line, no numbering, no extra text."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Give {count} different ways to ask this "
                            f"question, each on its own line:\n{question}"
                        ),
                    },
                ],
                "temperature": 0.7,
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
    except Exception:
        return []
    out = []
    for line in content.splitlines():
        line = _LEADING_MARKER_RE.sub("", line).strip().strip("\"'")
        if line:
            out.append(line)
    return out[:count]
