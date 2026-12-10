"""Per-document retrieval filter tests: ``documents`` on the store and on
the ``/chat`` endpoint.

The filter restricts retrieval to chunks whose ``source`` payload is one
of the given uploaded filenames — the same predicate
``delete_document`` uses. It must apply identically to the vector-only,
hybrid and multi-query paths: a chunk from an excluded document can
neither rank nor be fused in (the hybrid BM25 corpus is scrolled with
the same filter).
"""

import tempfile

from app.embeddings import HashingEmbedder
from app.rag import RagStore, source_filter
from tests.conftest import SAMPLE_TXT

REFUND_QUESTION = "How many days do customers have to request a refund?"
BATTERY_QUESTION = "How long does the Aurora X200 battery last?"
AURORA_TEXT = (
    "Aurora X200 battery\n"
    "The Aurora X200 battery lasts 40 hours on a single charge."
)


def _make_store():
    return RagStore(
        embedder=HashingEmbedder(),
        qdrant_path=tempfile.mkdtemp(prefix="rag-docfilter-"),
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


# ------------------------------------------------------------ source_filter --

def test_source_filter_none_or_empty_means_no_restriction():
    assert source_filter(None) is None
    assert source_filter([]) is None
    assert source_filter(["", "  "]) is None


def test_source_filter_deduplicates_names():
    flt = source_filter(["b.txt", "a.txt", "b.txt"])
    assert flt is not None
    assert flt.must[0].match.any == ["a.txt", "b.txt"]


# -------------------------------------------------------------------- store --

def test_store_document_filter_restricts_vector_search():
    store = _two_doc_store()
    hits = store.search("t1", "alpha", top_k=5, documents=["a.txt"])
    assert len(hits) == 1
    assert hits[0]["source"] == "a.txt"
    assert "alpha bravo charlie" in hits[0]["text"]

    hits = store.search("t1", "alpha", top_k=5, documents=["b.txt"])
    assert len(hits) == 1
    assert hits[0]["source"] == "b.txt"
    assert "delta echo foxtrot" in hits[0]["text"]


def test_store_document_filter_accepts_several_documents():
    store = _two_doc_store()
    hits = store.search("t1", "alpha", top_k=5, documents=["a.txt", "b.txt"])
    assert {h["source"] for h in hits} == {"a.txt", "b.txt"}


def test_store_document_filter_unknown_document_returns_nothing():
    store = _two_doc_store()
    assert store.search("t1", "alpha", top_k=5, documents=["missing.txt"]) == []


def test_store_document_filter_empty_list_is_unrestricted():
    store = _two_doc_store()
    hits = store.search("t1", "alpha", top_k=5, documents=[])
    assert {h["source"] for h in hits} == {"a.txt", "b.txt"}


def test_store_document_filter_hybrid_never_scores_excluded_chunks():
    store = _two_doc_store()
    # "delta" only appears in b.txt, so a hybrid search for "alpha delta"
    # restricted to a.txt must surface only the alpha chunk — even though
    # BM25 over the full corpus would rank the delta chunk first — and
    # that chunk must carry both scores (it matches "alpha" on both sides).
    hits = store.search(
        "t1", "alpha delta", top_k=5, hybrid=True, documents=["a.txt"]
    )
    assert len(hits) == 1
    assert hits[0]["source"] == "a.txt"
    assert hits[0]["vector_score"] is not None
    assert hits[0]["bm25_score"] is not None
    assert hits[0]["bm25_score"] > 0


def test_store_document_filter_multi_query_applies_to_every_variant():
    store = _two_doc_store()

    def _stub_expander(question, count):
        # Both rephrasings favour the "delta" chunk.
        return ["delta", "delta echo"]

    # Without a filter the rephrasings rescue the delta chunk...
    unfiltered = store.search(
        "t1", "alpha", top_k=1, multi_query=True, query_expander=_stub_expander
    )
    assert "delta echo foxtrot" in unfiltered[0]["text"]
    # ...but restricted to a.txt, no variant may pull it back in.
    filtered = store.search(
        "t1",
        "alpha",
        top_k=1,
        multi_query=True,
        query_expander=_stub_expander,
        documents=["a.txt"],
    )
    assert len(filtered) == 1
    assert "alpha bravo charlie" in filtered[0]["text"]
    assert filtered[0]["matched_queries"] >= 1


# ---------------------------------------------------------------------- api --

def _upload_two_docs(client, tenant, upload_file, tmp_path):
    aurora = tmp_path / "aurora_notes.txt"
    aurora.write_text(AURORA_TEXT)
    resp = upload_file(tenant, SAMPLE_TXT, "northwind_handbook.txt", "text/plain")
    assert resp.status_code == 200, resp.text
    resp = upload_file(tenant, str(aurora), "aurora_notes.txt", "text/plain")
    assert resp.status_code == 200, resp.text


def test_chat_documents_filter_restricts_sources_and_answer(
    client, new_tenant, upload_file, tmp_path
):
    tenant = new_tenant()
    _upload_two_docs(client, tenant, upload_file, tmp_path)

    body = client.post(
        f"/tenants/{tenant}/chat",
        json={
            "question": REFUND_QUESTION,
            "documents": ["northwind_handbook.txt"],
        },
    ).json()
    assert body["documents"] == ["northwind_handbook.txt"]
    assert body["sources"]
    assert all(s["source"] == "northwind_handbook.txt" for s in body["sources"])
    assert "30 days" in body["answer"]

    body = client.post(
        f"/tenants/{tenant}/chat",
        json={
            "question": BATTERY_QUESTION,
            "documents": ["aurora_notes.txt"],
        },
    ).json()
    assert body["sources"]
    assert all(s["source"] == "aurora_notes.txt" for s in body["sources"])
    assert "40 hours" in body["answer"]


def test_chat_documents_filter_excludes_the_answering_document(
    client, new_tenant, upload_file, tmp_path
):
    tenant = new_tenant()
    _upload_two_docs(client, tenant, upload_file, tmp_path)

    # The refund answer lives in the handbook; restricted to the Aurora
    # notes the same question must not leak it.
    body = client.post(
        f"/tenants/{tenant}/chat",
        json={
            "question": REFUND_QUESTION,
            "documents": ["aurora_notes.txt"],
        },
    ).json()
    assert all(s["source"] == "aurora_notes.txt" for s in body["sources"])
    assert "30 days" not in body["answer"]


def test_chat_documents_filter_unknown_document_returns_no_context(
    client, new_tenant, upload_file, tmp_path
):
    tenant = new_tenant()
    _upload_two_docs(client, tenant, upload_file, tmp_path)

    body = client.post(
        f"/tenants/{tenant}/chat",
        json={"question": REFUND_QUESTION, "documents": ["missing.txt"]},
    ).json()
    assert body["sources"] == []
    assert body["mode"] == "no-context"


def test_chat_documents_filter_combines_with_hybrid_and_multi_query(
    client, new_tenant, upload_file, tmp_path
):
    tenant = new_tenant()
    _upload_two_docs(client, tenant, upload_file, tmp_path)

    body = client.post(
        f"/tenants/{tenant}/chat",
        json={
            "question": REFUND_QUESTION,
            "hybrid": True,
            "multi_query": True,
            "documents": ["northwind_handbook.txt"],
        },
    ).json()
    assert body["retrieval"] == "hybrid+multi-query"
    assert body["sources"]
    assert all(s["source"] == "northwind_handbook.txt" for s in body["sources"])
    top = body["sources"][0]
    assert "30 days" in top["text"]
    assert "vector_score" in top and "bm25_score" in top
    assert "matched_queries" in top


def test_chat_documents_empty_list_is_unrestricted_and_echoes_none(
    client, new_tenant, upload_file, tmp_path
):
    tenant = new_tenant()
    _upload_two_docs(client, tenant, upload_file, tmp_path)

    body = client.post(
        f"/tenants/{tenant}/chat",
        json={"question": BATTERY_QUESTION, "documents": []},
    ).json()
    assert body["documents"] is None
    assert body["sources"]
    # Unrestricted: the Aurora chunk answers the battery question.
    assert "40 hours" in body["answer"]


def test_chat_documents_echoes_normalized_filter(
    client, new_tenant, upload_file, tmp_path
):
    tenant = new_tenant()
    _upload_two_docs(client, tenant, upload_file, tmp_path)

    body = client.post(
        f"/tenants/{tenant}/chat",
        json={
            "question": REFUND_QUESTION,
            "documents": [
                "northwind_handbook.txt",
                " northwind_handbook.txt ",
                "",
            ],
        },
    ).json()
    assert body["documents"] == ["northwind_handbook.txt"]
    assert all(s["source"] == "northwind_handbook.txt" for s in body["sources"])


def test_chat_without_documents_field_is_unchanged(
    client, new_tenant, upload_file, tmp_path
):
    tenant = new_tenant()
    _upload_two_docs(client, tenant, upload_file, tmp_path)

    body = client.post(
        f"/tenants/{tenant}/chat", json={"question": REFUND_QUESTION}
    ).json()
    assert body["documents"] is None
    assert body["sources"]
    assert "30 days" in body["sources"][0]["text"]
