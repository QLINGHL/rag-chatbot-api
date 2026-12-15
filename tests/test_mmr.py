"""MMR diversity re-ranking tests: ``app.mmr`` units, the store paths
(vector / hybrid / multi-query) and the ``/chat`` endpoint.

MMR picks the final top-k greedily from a ``2 * top_k`` candidate pool:
``lambda * relevance - (1 - lambda) * max TF-cosine to already-picked``.
``mmr_lambda=None`` (the default) must leave behaviour exactly as before.
"""

import tempfile

import pytest

from app.embeddings import HashingEmbedder
from app.mmr import mmr_rerank, text_cosine, validate_mmr_lambda
from app.rag import RagStore
from tests.conftest import SAMPLE_TXT

REFUND_QUESTION = "How many days do customers have to request a refund?"

# Two near-duplicates and one diverse chunk, relevance-ordered.
POOL = [
    {"text": "refund policy customers request refund thirty days", "score": 0.90},
    {"text": "refund policy customers request refund thirty days purchase", "score": 0.88},
    {"text": "shipping delivery tracking parcel arrives warehouse", "score": 0.70},
    {"text": "warranty repair replacement defective product coverage", "score": 0.60},
]


def _make_store():
    return RagStore(
        embedder=HashingEmbedder(),
        qdrant_path=tempfile.mkdtemp(prefix="rag-mmr-"),
    )


def _seeded_store():
    store = _make_store()
    store.add_document(
        "t1", "a.txt", "alpha bravo charlie delta", chunk_size=600, overlap=0
    )
    store.add_document(
        "t1", "b.txt", "alpha bravo charlie echo", chunk_size=600, overlap=0
    )
    store.add_document(
        "t1", "c.txt", "foxtrot golf hotel india", chunk_size=600, overlap=0
    )
    store.add_document(
        "t1", "d.txt", "juliett kilo lima mike", chunk_size=600, overlap=0
    )
    return store


# -------------------------------------------------------------------- units --

def test_text_cosine_identical_and_disjoint():
    assert text_cosine("alpha bravo", "alpha bravo") == pytest.approx(1.0)
    assert text_cosine("alpha bravo", "charlie delta") == 0.0


def test_text_cosine_ignores_stopwords_and_plurals():
    assert text_cosine("the refunds", "refund") == pytest.approx(1.0)
    assert text_cosine("", "alpha") == 0.0
    assert text_cosine("the a an", "the a an") == 0.0


def test_validate_mmr_lambda_bounds():
    assert validate_mmr_lambda(0) == 0.0
    assert validate_mmr_lambda(1) == 1.0
    assert validate_mmr_lambda(0.5) == 0.5
    for bad in (-0.1, 1.1, float("nan"), "high", None):
        with pytest.raises(ValueError):
            validate_mmr_lambda(bad)


def test_mmr_lambda_one_is_pure_relevance_order():
    hits = mmr_rerank(POOL, top_k=3, mmr_lambda=1.0)
    assert [h["text"] for h in hits] == [c["text"] for c in POOL[:3]]


def test_mmr_diversity_demotes_near_duplicate():
    # Plain top-2 is the near-duplicate pair; MMR at lambda=0.5 keeps the
    # top hit but promotes the diverse shipping chunk over the duplicate.
    hits = mmr_rerank(POOL, top_k=2, mmr_lambda=0.5)
    assert hits[0]["text"] == POOL[0]["text"]
    assert hits[1]["text"] == POOL[2]["text"]
    # Diversity is quantifiable: the picked pair is far less similar.
    assert text_cosine(hits[0]["text"], hits[1]["text"]) < text_cosine(
        POOL[0]["text"], POOL[1]["text"]
    )


def test_mmr_lambda_zero_picks_most_diverse_after_top_hit():
    hits = mmr_rerank(POOL, top_k=3, mmr_lambda=0.0)
    assert hits[0]["text"] == POOL[0]["text"]  # top hit always first
    assert POOL[1]["text"] not in [h["text"] for h in hits]


def test_mmr_annotates_score_without_mutating_pool():
    hits = mmr_rerank(POOL, top_k=2, mmr_lambda=0.5)
    assert all("mmr_score" in h for h in hits)
    assert hits[0]["mmr_score"] == pytest.approx(1.0)  # normalised relevance
    assert hits[0]["score"] == POOL[0]["score"]  # original score untouched
    assert all("mmr_score" not in c for c in POOL)


def test_mmr_empty_pool_and_bad_top_k():
    assert mmr_rerank([], top_k=3, mmr_lambda=0.5) == []
    with pytest.raises(ValueError):
        mmr_rerank(POOL, top_k=0, mmr_lambda=0.5)
    with pytest.raises(ValueError):
        mmr_rerank(POOL, top_k=2, mmr_lambda=2.0)


def test_mmr_top_k_larger_than_pool_returns_whole_pool():
    hits = mmr_rerank(POOL, top_k=10, mmr_lambda=0.5)
    assert len(hits) == len(POOL)
    assert {h["text"] for h in hits} == {c["text"] for c in POOL}


# -------------------------------------------------------------------- store --

def test_store_mmr_off_by_default_has_no_mmr_score():
    store = _seeded_store()
    hits = store.search("t1", "alpha bravo", top_k=2)
    assert len(hits) == 2
    assert all("mmr_score" not in h for h in hits)


def test_store_mmr_vector_path_keeps_top_hit_and_annotates():
    store = _seeded_store()
    plain = store.search("t1", "alpha bravo", top_k=2)
    hits = store.search("t1", "alpha bravo", top_k=2, mmr_lambda=0.5)
    assert len(hits) == 2
    assert hits[0]["text"] == plain[0]["text"]
    assert all("mmr_score" in h for h in hits)


def test_store_mmr_lambda_one_matches_plain_order():
    store = _seeded_store()
    plain = store.search("t1", "alpha bravo", top_k=3)
    hits = store.search("t1", "alpha bravo", top_k=3, mmr_lambda=1.0)
    assert [h["text"] for h in hits] == [h["text"] for h in plain]


def test_store_mmr_hybrid_and_multi_query_paths():
    store = _seeded_store()
    hits = store.search(
        "t1", "alpha bravo", top_k=2, hybrid=True, mmr_lambda=0.5
    )
    assert len(hits) == 2
    assert all("mmr_score" in h and "vector_score" in h for h in hits)

    hits = store.search(
        "t1",
        "alpha bravo",
        top_k=2,
        hybrid=True,
        multi_query=True,
        mmr_lambda=0.5,
    )
    assert len(hits) == 2
    assert all("mmr_score" in h and "matched_queries" in h for h in hits)


def test_store_mmr_rejects_out_of_range_lambda():
    store = _seeded_store()
    with pytest.raises(ValueError):
        store.search("t1", "alpha", top_k=2, mmr_lambda=1.5)


def test_store_mmr_combines_with_document_filter():
    store = _seeded_store()
    hits = store.search(
        "t1", "alpha", top_k=2, documents=["a.txt", "c.txt"], mmr_lambda=0.5
    )
    assert hits
    assert all(h["source"] in {"a.txt", "c.txt"} for h in hits)


# ---------------------------------------------------------------------- api --

def test_chat_mmr_lambda_echoed_and_labelled(client, new_tenant, upload_file):
    tenant = new_tenant()
    resp = upload_file(tenant, SAMPLE_TXT, "northwind_handbook.txt", "text/plain")
    assert resp.status_code == 200, resp.text

    body = client.post(
        f"/tenants/{tenant}/chat",
        json={"question": REFUND_QUESTION, "mmr_lambda": 0.5},
    ).json()
    assert body["mmr_lambda"] == 0.5
    assert body["retrieval"] == "vector+mmr"
    assert body["sources"]
    assert all("mmr_score" in s for s in body["sources"])
    assert "30 days" in body["sources"][0]["text"]


def test_chat_mmr_combines_with_hybrid(client, new_tenant, upload_file):
    tenant = new_tenant()
    resp = upload_file(tenant, SAMPLE_TXT, "northwind_handbook.txt", "text/plain")
    assert resp.status_code == 200, resp.text

    body = client.post(
        f"/tenants/{tenant}/chat",
        json={"question": REFUND_QUESTION, "hybrid": True, "mmr_lambda": 0.7},
    ).json()
    assert body["retrieval"] == "hybrid+mmr"
    assert all("mmr_score" in s for s in body["sources"])


def test_chat_without_mmr_is_unchanged(client, new_tenant, upload_file):
    tenant = new_tenant()
    resp = upload_file(tenant, SAMPLE_TXT, "northwind_handbook.txt", "text/plain")
    assert resp.status_code == 200, resp.text

    body = client.post(
        f"/tenants/{tenant}/chat", json={"question": REFUND_QUESTION}
    ).json()
    assert body["mmr_lambda"] is None
    assert body["retrieval"] == "vector"
    assert all("mmr_score" not in s for s in body["sources"])


def test_chat_mmr_lambda_out_of_range_is_422(client, new_tenant):
    tenant = new_tenant()
    resp = client.post(
        f"/tenants/{tenant}/chat",
        json={"question": REFUND_QUESTION, "mmr_lambda": 1.5},
    )
    assert resp.status_code == 422
