"""Minimum-score threshold tests: ``app.threshold`` units, the store
paths (vector / hybrid / multi-query, combined with MMR and the
document filter) and the ``/chat`` endpoint.

Hits whose final ``score`` is below ``min_score`` are dropped before
they can ground an answer. The score's scale depends on the path —
cosine similarity ([-1, 1]) for vector-only, an RRF score (max about
0.033) for hybrid / multi-query — and the threshold is judged on that
final score either way. ``min_score=None`` (the default) must leave
behaviour exactly as before, and "everything retrieved was below the
threshold" must be distinguishable from "nothing was retrieved".
"""

import tempfile

import pytest

from app.embeddings import HashingEmbedder
from app.main import generate_answer
from app.rag import RagStore
from app.threshold import filter_by_min_score, validate_min_score
from tests.conftest import SAMPLE_TXT

REFUND_QUESTION = "How many days do customers have to request a refund?"

# Seeded corpus: a/b match "alpha bravo" (cosine ~0.707), c/d do not
# share a token with it (cosine 0.0).
DOCS = [
    ("a.txt", "alpha bravo charlie delta"),
    ("b.txt", "alpha bravo charlie echo"),
    ("c.txt", "foxtrot golf hotel india"),
    ("d.txt", "juliett kilo lima mike"),
]


def _seeded_store():
    store = RagStore(
        embedder=HashingEmbedder(),
        qdrant_path=tempfile.mkdtemp(prefix="rag-minscore-"),
    )
    for name, text in DOCS:
        store.add_document("t1", name, text, chunk_size=600, overlap=0)
    return store


# -------------------------------------------------------------------- units --

def test_validate_min_score_bounds():
    assert validate_min_score(-1) == -1.0
    assert validate_min_score(0) == 0.0
    assert validate_min_score(1) == 1.0
    assert validate_min_score(0.3) == 0.3
    for bad in (-1.1, 1.1, float("nan"), float("inf"), "high", None, True):
        with pytest.raises(ValueError):
            validate_min_score(bad)


def test_filter_keeps_boundary_and_preserves_order():
    hits = [
        {"text": "a", "score": 0.9},
        {"text": "b", "score": 0.5},
        {"text": "c", "score": 0.49},
        {"text": "d", "score": -0.2},
    ]
    kept, dropped = filter_by_min_score(hits, 0.5)
    assert [h["text"] for h in kept] == ["a", "b"]  # boundary passes
    assert dropped == 2


def test_filter_missing_score_counts_as_zero():
    kept, dropped = filter_by_min_score([{"text": "a"}, {"text": "b", "score": None}], 0.1)
    assert kept == []
    assert dropped == 2
    kept, dropped = filter_by_min_score([{"text": "a"}], 0.0)
    assert len(kept) == 1
    assert dropped == 0


# -------------------------------------------------------------------- store --

def test_store_min_score_off_by_default_is_unchanged():
    store = _seeded_store()
    plain = store.search("t1", "alpha bravo", top_k=4)
    detailed = store.search_detailed("t1", "alpha bravo", top_k=4)
    assert detailed["hits"] == plain
    assert detailed["retrieved"] == 4
    assert detailed["dropped_below_min_score"] == 0
    assert detailed["min_score"] is None


def test_store_min_score_drops_weak_vector_hits():
    store = _seeded_store()
    detailed = store.search_detailed("t1", "alpha bravo", top_k=4, min_score=0.5)
    assert {h["source"] for h in detailed["hits"]} == {"a.txt", "b.txt"}
    assert all(h["score"] >= 0.5 for h in detailed["hits"])
    assert detailed["retrieved"] == 4
    assert detailed["dropped_below_min_score"] == 2
    # search() applies the same gate, just without the statistics.
    hits = store.search("t1", "alpha bravo", top_k=4, min_score=0.5)
    assert hits == detailed["hits"]


def test_store_min_score_can_drop_everything():
    store = _seeded_store()
    detailed = store.search_detailed("t1", "alpha bravo", top_k=4, min_score=0.99)
    assert detailed["hits"] == []
    assert detailed["retrieved"] == 4
    assert detailed["dropped_below_min_score"] == 4


def test_store_min_score_empty_tenant_retrieves_nothing():
    # The distinction the API reports: retrieved == 0 (nothing there)
    # vs dropped > 0 (there, but below the threshold).
    store = _seeded_store()
    detailed = store.search_detailed("t-empty", "alpha", top_k=2, min_score=0.5)
    assert detailed["hits"] == []
    assert detailed["retrieved"] == 0
    assert detailed["dropped_below_min_score"] == 0


def test_store_min_score_hybrid_uses_rrf_scale():
    store = _seeded_store()
    # RRF scores: a/b ~0.032, c/d ~0.016 — 0.02 keeps only the matches.
    detailed = store.search_detailed(
        "t1", "alpha bravo", top_k=4, hybrid=True, min_score=0.02
    )
    assert {h["source"] for h in detailed["hits"]} == {"a.txt", "b.txt"}
    assert all(h["score"] >= 0.02 for h in detailed["hits"])
    assert detailed["dropped_below_min_score"] == 2
    # A cosine-style threshold blocks the whole hybrid path: the best
    # possible RRF score here is about 0.033.
    blocked = store.search_detailed(
        "t1", "alpha bravo", top_k=4, hybrid=True, min_score=0.5
    )
    assert blocked["hits"] == []
    assert blocked["dropped_below_min_score"] == blocked["retrieved"] > 0


def test_store_min_score_multi_query_path():
    store = _seeded_store()
    plain = store.search("t1", "alpha bravo", top_k=4, multi_query=True)
    scores = sorted((h["score"] for h in plain), reverse=True)
    threshold = (scores[1] + scores[2]) / 2  # between 2nd and 3rd hit
    detailed = store.search_detailed(
        "t1", "alpha bravo", top_k=4, multi_query=True, min_score=threshold
    )
    assert len(detailed["hits"]) == 2
    assert all(h["score"] >= threshold for h in detailed["hits"])
    assert all("matched_queries" in h for h in detailed["hits"])
    assert detailed["dropped_below_min_score"] == 2


def test_store_min_score_applies_before_mmr_so_it_backfills():
    store = _seeded_store()
    # Pure diversity: MMR picks a match, then a disjoint chunk.
    diverse = store.search("t1", "alpha bravo", top_k=2, mmr_lambda=0.0)
    assert diverse[1]["score"] == 0.0
    # With the threshold on the candidate pool, the disjoint chunks are
    # gone before MMR picks, so the second slot backfills with the
    # other above-threshold match instead of returning one hit.
    detailed = store.search_detailed(
        "t1", "alpha bravo", top_k=2, mmr_lambda=0.0, min_score=0.5
    )
    assert {h["source"] for h in detailed["hits"]} == {"a.txt", "b.txt"}
    assert all(h["score"] >= 0.5 and "mmr_score" in h for h in detailed["hits"])
    assert detailed["retrieved"] == 4  # MMR widened the pool to 2*top_k
    assert detailed["dropped_below_min_score"] == 2


def test_store_min_score_combines_with_document_filter():
    store = _seeded_store()
    # Restricted to a non-matching document: retrieved, then dropped.
    detailed = store.search_detailed(
        "t1", "alpha bravo", top_k=2, documents=["c.txt"], min_score=0.5
    )
    assert detailed["hits"] == []
    assert detailed["retrieved"] == 1
    assert detailed["dropped_below_min_score"] == 1
    # Restricted to a name that was never uploaded: nothing retrieved.
    missing = store.search_detailed(
        "t1", "alpha bravo", top_k=2, documents=["missing.txt"], min_score=0.5
    )
    assert missing["hits"] == []
    assert missing["retrieved"] == 0
    assert missing["dropped_below_min_score"] == 0


def test_store_min_score_rejects_out_of_range():
    store = _seeded_store()
    for bad in (1.5, -1.5, float("nan")):
        with pytest.raises(ValueError):
            store.search("t1", "alpha", top_k=2, min_score=bad)


def test_generate_answer_distinguishes_below_threshold():
    answer, mode = generate_answer(
        "q", [], min_score=0.5, dropped_below_min_score=3
    )
    assert mode == "no-context"
    assert "below the min_score threshold" in answer
    answer, mode = generate_answer("q", [])
    assert mode == "no-context"
    assert "don't have any documents" in answer


# ---------------------------------------------------------------------- api --

def _upload_handbook(client, tenant, upload_file):
    resp = upload_file(tenant, SAMPLE_TXT, "northwind_handbook.txt", "text/plain")
    assert resp.status_code == 200, resp.text


def test_chat_min_score_echoed_and_weak_sources_dropped(
    client, new_tenant, upload_file
):
    tenant = new_tenant()
    _upload_handbook(client, tenant, upload_file)
    plain = client.post(
        f"/tenants/{tenant}/chat", json={"question": REFUND_QUESTION, "top_k": 4}
    ).json()
    scores = [s["score"] for s in plain["sources"]]
    assert len(scores) >= 2
    threshold = (scores[0] + scores[-1]) / 2

    body = client.post(
        f"/tenants/{tenant}/chat",
        json={"question": REFUND_QUESTION, "top_k": 4, "min_score": threshold},
    ).json()
    assert body["min_score"] == threshold
    assert body["sources"]
    assert all(s["score"] >= threshold for s in body["sources"])
    assert len(body["sources"]) < len(plain["sources"])
    assert body["dropped_below_min_score"] == len(plain["sources"]) - len(
        body["sources"]
    )
    assert body["no_context_reason"] is None
    assert body["mode"] != "no-context"
    assert "30 days" in body["sources"][0]["text"]


def test_chat_min_score_blocking_everything_is_no_context_with_reason(
    client, new_tenant, upload_file
):
    tenant = new_tenant()
    _upload_handbook(client, tenant, upload_file)
    body = client.post(
        f"/tenants/{tenant}/chat",
        json={"question": REFUND_QUESTION, "min_score": 0.99},
    ).json()
    assert body["mode"] == "no-context"
    assert body["no_context_reason"] == "below_min_score"
    assert body["sources"] == []
    assert body["dropped_below_min_score"] > 0
    assert body["min_score"] == 0.99
    assert "below the min_score threshold" in body["answer"]


def test_chat_no_documents_is_no_matches_not_below_threshold(
    client, new_tenant
):
    tenant = new_tenant()
    body = client.post(
        f"/tenants/{tenant}/chat",
        json={"question": REFUND_QUESTION, "min_score": 0.5},
    ).json()
    assert body["mode"] == "no-context"
    assert body["no_context_reason"] == "no_matches"
    assert body["dropped_below_min_score"] == 0
    assert body["sources"] == []


def test_chat_without_min_score_is_unchanged(client, new_tenant, upload_file):
    tenant = new_tenant()
    _upload_handbook(client, tenant, upload_file)
    body = client.post(
        f"/tenants/{tenant}/chat", json={"question": REFUND_QUESTION}
    ).json()
    assert body["min_score"] is None
    assert body["dropped_below_min_score"] == 0
    assert body["no_context_reason"] is None
    assert body["retrieval"] == "vector"
    assert body["sources"]


def test_chat_min_score_hybrid_rrf_scale(client, new_tenant, upload_file):
    tenant = new_tenant()
    _upload_handbook(client, tenant, upload_file)
    # Cosine-style threshold on the hybrid (RRF) path blocks everything.
    blocked = client.post(
        f"/tenants/{tenant}/chat",
        json={"question": REFUND_QUESTION, "hybrid": True, "min_score": 0.5},
    ).json()
    assert blocked["mode"] == "no-context"
    assert blocked["no_context_reason"] == "below_min_score"
    assert blocked["retrieval"] == "hybrid"
    # An RRF-scale threshold keeps the strong hits.
    kept = client.post(
        f"/tenants/{tenant}/chat",
        json={"question": REFUND_QUESTION, "hybrid": True, "min_score": 0.01},
    ).json()
    assert kept["sources"]
    assert all(s["score"] >= 0.01 for s in kept["sources"])
    assert kept["no_context_reason"] is None


def test_chat_min_score_combines_with_mmr(client, new_tenant, upload_file):
    tenant = new_tenant()
    _upload_handbook(client, tenant, upload_file)
    body = client.post(
        f"/tenants/{tenant}/chat",
        json={"question": REFUND_QUESTION, "mmr_lambda": 0.5, "min_score": 0.1},
    ).json()
    assert body["retrieval"] == "vector+mmr"
    assert body["min_score"] == 0.1
    assert body["sources"]
    assert all(
        s["score"] >= 0.1 and "mmr_score" in s for s in body["sources"]
    )


def test_chat_min_score_out_of_range_is_422(client, new_tenant):
    tenant = new_tenant()
    for bad in (1.5, -1.5):
        resp = client.post(
            f"/tenants/{tenant}/chat",
            json={"question": REFUND_QUESTION, "min_score": bad},
        )
        assert resp.status_code == 422
