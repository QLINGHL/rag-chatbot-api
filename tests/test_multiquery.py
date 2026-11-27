"""Multi-query retrieval tests: query expansion (unit level), RRF fusion
over N rankings (unit level), and the ``multi_query`` switch on the store
and the chat endpoint (integration level).

The rescue behaviour — a chunk the original question ranks second being
lifted to #1 by its rephrasings — is asserted deterministically at the
store level with a stub expander, so it does not depend on the LLM.
"""

import tempfile

import pytest

from app.config import Settings
from app.embeddings import HashingEmbedder
from app.hybrid import rrf_fuse_many
from app.multiquery import expand_query, llm_rephrasings
from app.rag import RagStore
from tests.conftest import SAMPLE_TXT

REFUND_QUESTION = "How many days do customers have to request a refund?"


# ------------------------------------------------------------ expand_query --

def test_expand_query_offline_adds_keyword_variant():
    assert expand_query(REFUND_QUESTION) == [
        REFUND_QUESTION,
        "day customer request refund",
    ]


def test_expand_query_stopword_only_question_has_no_keyword_variant():
    assert expand_query("what is it?") == ["what is it?"]


def test_expand_query_rejects_empty_question_and_bad_count():
    with pytest.raises(ValueError):
        expand_query("   ")
    with pytest.raises(ValueError):
        expand_query("refund", num_variants=0)


def test_expand_query_num_variants_one_never_calls_llm():
    def _boom(question, count):
        raise AssertionError("LLM expander must not be called for 1 variant")

    assert expand_query("refund", num_variants=1, llm_expand=_boom) == ["refund"]


def test_expand_query_uses_llm_variants_and_caps_at_num_variants():
    variants = expand_query(
        "refund policy",
        num_variants=2,
        llm_expand=lambda q, n: ["refund rules", "money back"],
    )
    assert variants == ["refund policy", "refund rules"]


def test_expand_query_drops_duplicate_llm_variants():
    assert expand_query(
        "refund", llm_expand=lambda q, n: ["refund", "Refund"]
    ) == ["refund"]


def test_expand_query_keyword_variant_fills_slots_the_llm_left_open():
    assert expand_query(
        "How do I get a refund?",
        llm_expand=lambda q, n: ["refund rules"],
    ) == ["How do I get a refund?", "refund rules", "get refund"]


def test_expand_query_llm_failure_falls_back_to_offline():
    def _boom(question, count):
        raise RuntimeError("model unavailable")

    assert expand_query("How do I get a refund?", llm_expand=_boom) == [
        "How do I get a refund?",
        "get refund",
    ]


# --------------------------------------------------------- llm_rephrasings --

class _FakeResponse:
    def __init__(self, content=None, fail=False):
        self._content = content
        self._fail = fail

    def raise_for_status(self):
        if self._fail:
            raise RuntimeError("500 from model API")

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


def _settings_with_key():
    return Settings(openai_api_key="sk-test", chat_model="gpt-test")


def test_llm_rephrasings_parses_numbered_lines(monkeypatch):
    monkeypatch.setattr(
        "app.multiquery.httpx.post",
        lambda *a, **k: _FakeResponse(
            "1. What is the refund deadline?\n"
            "- How long do I have to ask for a refund?\n"
            "What is the time limit for refunds?"
        ),
    )
    assert llm_rephrasings(REFUND_QUESTION, 3, _settings_with_key()) == [
        "What is the refund deadline?",
        "How long do I have to ask for a refund?",
        "What is the time limit for refunds?",
    ]


def test_llm_rephrasings_returns_empty_without_key_or_on_http_error(monkeypatch):
    assert llm_rephrasings(REFUND_QUESTION, 2, Settings()) == []
    monkeypatch.setattr(
        "app.multiquery.httpx.post",
        lambda *a, **k: _FakeResponse(fail=True),
    )
    assert llm_rephrasings(REFUND_QUESTION, 2, _settings_with_key()) == []


# ------------------------------------------------------------ rrf_fuse_many --

def test_rrf_fuse_many_chunk_ranked_by_two_variants_wins():
    fused = rrf_fuse_many([["a", "b", "c"], ["c", "b"], ["c"]], top_k=3)
    assert [entry["id"] for entry in fused] == ["c", "b", "a"]


def test_rrf_fuse_many_ties_break_by_first_appearance():
    fused = rrf_fuse_many([["a", "b"], ["b", "a"]], top_k=2)
    assert [entry["id"] for entry in fused] == ["a", "b"]


def test_rrf_fuse_many_respects_top_k_rejects_bad_top_k_and_empty():
    assert len(rrf_fuse_many([["a", "b"]], top_k=1)) == 1
    assert rrf_fuse_many([], top_k=3) == []
    with pytest.raises(ValueError):
        rrf_fuse_many([["a"]], top_k=0)


# -------------------------------------------------------------------- store --

def _make_store():
    return RagStore(
        embedder=HashingEmbedder(), qdrant_path=tempfile.mkdtemp(prefix="rag-mq-")
    )


def _two_doc_store():
    store = _make_store()
    store.add_document(
        "t1", "a.txt", "alpha bravo charlie", chunk_size=600, overlap=0
    )
    store.add_document(
        "t1", "b.txt", "delta echo foxtrot", chunk_size=600, overlap=0
    )
    return store


def _stub_expander(question, count):
    # Two rephrasings that both favour the "delta" chunk.
    return ["delta", "delta echo"]


def test_store_multi_query_rescues_chunk_the_original_ranked_second():
    store = _two_doc_store()
    single = store.search("t1", "alpha", top_k=1)
    assert len(single) == 1
    assert "alpha bravo charlie" in single[0]["text"]

    multi = store.search(
        "t1", "alpha", top_k=1, multi_query=True, query_expander=_stub_expander
    )
    assert len(multi) == 1
    assert "delta echo foxtrot" in multi[0]["text"]
    assert multi[0]["matched_queries"] == 3


def test_store_multi_query_top_k_returns_both_chunks():
    store = _two_doc_store()
    hits = store.search(
        "t1", "alpha", top_k=2, multi_query=True, query_expander=_stub_expander
    )
    assert {h["text"] for h in hits} == {"alpha bravo charlie", "delta echo foxtrot"}
    assert all("matched_queries" in h for h in hits)


def test_store_multi_query_hybrid_reports_both_scores():
    store = _two_doc_store()
    hits = store.search(
        "t1", "alpha", top_k=1, hybrid=True,
        multi_query=True, query_expander=_stub_expander,
    )
    assert len(hits) == 1
    assert "delta echo foxtrot" in hits[0]["text"]
    assert hits[0]["vector_score"] is not None
    assert hits[0]["bm25_score"] is not None
    assert hits[0]["bm25_score"] > 0


def test_store_multi_query_on_empty_tenant_returns_nothing():
    store = _make_store()
    assert store.search("t-empty", "refund", top_k=2, multi_query=True) == []


def test_store_single_query_path_unchanged_by_multi_query_code():
    store = _two_doc_store()
    hits = store.search("t1", "alpha", top_k=1)
    assert set(hits[0]) == {"text", "source", "chunk_index", "score"}


# ---------------------------------------------------------------------- api --

def test_chat_multi_query_flag_and_retrieval_field(client, new_tenant, upload_file):
    tenant = new_tenant()
    resp = upload_file(tenant, SAMPLE_TXT, "northwind_handbook.txt", "text/plain")
    assert resp.status_code == 200, resp.text

    chat = client.post(
        f"/tenants/{tenant}/chat",
        json={"question": REFUND_QUESTION, "multi_query": True},
    )
    assert chat.status_code == 200, chat.text
    body = chat.json()
    assert body["retrieval"] == "multi-query"
    assert body["sources"], "expected at least one retrieved chunk"
    top = body["sources"][0]
    # Multi-query must not break the known-good case: the refund chunk
    # stays #1, and hits report how many variants matched them.
    assert "30 days" in top["text"]
    assert top["matched_queries"] >= 1


def test_chat_hybrid_and_multi_query_combine(client, new_tenant, upload_file):
    tenant = new_tenant()
    assert upload_file(
        tenant, SAMPLE_TXT, "northwind_handbook.txt", "text/plain"
    ).status_code == 200

    body = client.post(
        f"/tenants/{tenant}/chat",
        json={"question": REFUND_QUESTION, "hybrid": True, "multi_query": True},
    ).json()
    assert body["retrieval"] == "hybrid+multi-query"
    top = body["sources"][0]
    assert "30 days" in top["text"]
    assert "vector_score" in top and "bm25_score" in top
    assert "matched_queries" in top


def test_chat_multi_query_explicit_false_stays_vector(
    client, new_tenant, upload_file
):
    tenant = new_tenant()
    assert upload_file(
        tenant, SAMPLE_TXT, "northwind_handbook.txt", "text/plain"
    ).status_code == 200

    body = client.post(
        f"/tenants/{tenant}/chat",
        json={"question": REFUND_QUESTION, "multi_query": False},
    ).json()
    assert body["retrieval"] == "vector"
    assert "matched_queries" not in body["sources"][0]


def test_chat_multi_query_on_empty_tenant_returns_nothing(client, new_tenant):
    tenant = new_tenant()
    chat = client.post(
        f"/tenants/{tenant}/chat",
        json={"question": REFUND_QUESTION, "multi_query": True},
    )
    assert chat.status_code == 200
    assert chat.json()["sources"] == []
    assert chat.json()["retrieval"] == "multi-query"
    assert chat.json()["mode"] == "no-context"


def test_health_reports_multi_query_default(client):
    body = client.get("/health").json()
    assert body["multi_query_retrieval"] is False
