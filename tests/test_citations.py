"""Answer citation verification tests: ``app.citations`` units and the
``/chat`` endpoint.

``verify_citations`` checks the finished answer sentence by sentence
against the retrieved chunks (offline token overlap + a guard that
every number in the answer appears in the chunks), so an invented
sentence — or a quietly changed number — is flagged ``unsupported``
with its best-matching source chunk. It is off by default and applies
to LLM and extractive-fallback answers alike (the endpoint runs it on
whatever ``generate_answer`` returned; the unit tests feed it
LLM-style answer text directly, since the suite runs without a key).
"""

import pytest

from app.citations import split_sentences, verify_citations
from tests.conftest import SAMPLE_TXT

REFUND_QUESTION = "How many days do customers have to request a refund?"

CONTEXTS = [
    {
        "text": (
            "Customers may request a full refund within 30 days of "
            "purchase. Refunds are issued to the original payment "
            "method within 5 business days."
        ),
        "source": "handbook.txt",
        "chunk_index": 0,
    },
    {
        "text": "Standard shipping takes 3 to 5 business days within Europe.",
        "source": "handbook.txt",
        "chunk_index": 2,
    },
]


# -------------------------------------------------------------------- units --

def test_split_sentences_basic_and_lines():
    assert split_sentences("One claim. Another claim! A question?") == [
        "One claim.",
        "Another claim!",
        "A question?",
    ]
    # Headings / bullets are their own pieces, markers stripped.
    assert split_sentences("Refunds\n- Full refund within 30 days.\n") == [
        "Refunds",
        "Full refund within 30 days.",
    ]
    assert split_sentences("") == []
    assert split_sentences("  \n ") == []


def test_split_sentences_decimals_abbreviations_and_cjk():
    assert split_sentences(
        "It costs 3.5 euros, e.g. for Dr. Smith. Shipping is free."
    ) == ["It costs 3.5 euros, e.g. for Dr. Smith.", "Shipping is free."]
    assert split_sentences("退款期限是30天。支持团队周一上班！") == [
        "退款期限是30天。",
        "支持团队周一上班！",
    ]


def test_supported_sentence_names_its_chunk():
    report = verify_citations(
        "Customers may request a full refund within 30 days of purchase.",
        CONTEXTS,
    )
    assert report["supported_count"] == 1
    assert report["unsupported_count"] == 0
    (citation,) = report["citations"]
    assert citation["status"] == "supported"
    assert citation["supported"] is True
    assert citation["overlap"] == 1.0
    assert citation["source"] == "handbook.txt"
    assert citation["chunk_index"] == 0
    assert citation["missing_numbers"] == []


def test_best_matching_chunk_wins():
    report = verify_citations(
        "Standard shipping within Europe takes a few business days.",
        CONTEXTS,
    )
    (citation,) = report["citations"]
    assert citation["supported"] is True
    assert citation["chunk_index"] == 2


def test_invented_sentence_is_unsupported_with_no_source():
    report = verify_citations(
        "Customers may request a full refund within 30 days. "
        "The company also offers free lifetime insurance on every order.",
        CONTEXTS,
    )
    assert report["supported_count"] == 1
    assert report["unsupported_count"] == 1
    invented = report["citations"][1]
    assert invented["status"] == "unsupported"
    assert invented["overlap"] == 0.0
    # Nothing shares a token, so there is no chunk to attribute it to.
    assert invented["source"] is None
    assert invented["chunk_index"] is None


def test_changed_number_is_unsupported_despite_word_overlap():
    # Word overlap alone would pass this (0.8); the number guard is
    # what catches the quietly changed 30 -> 90.
    report = verify_citations(
        "Refunds are issued within 90 days.", CONTEXTS
    )
    (citation,) = report["citations"]
    assert citation["overlap"] >= 0.5
    assert citation["supported"] is False
    assert citation["missing_numbers"] == ["90"]
    assert citation["source"] == "handbook.txt"
    assert citation["chunk_index"] == 0


def test_number_formats_normalise():
    contexts = [
        {"text": "Orders over 1,000 euros ship free within 30.0 days.",
         "source": "a.txt", "chunk_index": 0}
    ]
    report = verify_citations(
        "Orders over 1000 euros ship free within 30 days.", contexts
    )
    assert report["citations"][0]["supported"] is True
    assert report["citations"][0]["missing_numbers"] == []


def test_citation_markers_are_not_numbers():
    # The prompt asks the LLM to cite like [1]; the marker must not
    # trip the number guard (there is no "1" in the chunk).
    report = verify_citations(
        "Customers may request a full refund within 30 days [1].",
        CONTEXTS,
    )
    (citation,) = report["citations"]
    assert citation["supported"] is True
    assert citation["missing_numbers"] == []
    assert citation["sentence"].endswith("[1].")


def test_no_contexts_means_everything_unsupported():
    report = verify_citations(
        "Refunds take 30 days. Shipping is free.", []
    )
    assert report["supported_count"] == 0
    assert report["unsupported_count"] == 2
    assert all(c["source"] is None for c in report["citations"])
    assert report["citations"][0]["missing_numbers"] == ["30"]


def test_extractive_preamble_is_not_a_claim():
    answer = (
        "Based on the uploaded documents, the most relevant passage "
        "is:\n\n" + CONTEXTS[0]["text"]
    )
    report = verify_citations(answer, CONTEXTS)
    assert report["unsupported_count"] == 0
    assert report["supported_count"] == 2
    assert all(
        "most relevant passage" not in c["sentence"]
        for c in report["citations"]
    )


def test_uncheckable_sentences_are_skipped():
    # Pure stopwords carry no claim; an empty answer checks clean.
    report = verify_citations("It is what it is.", CONTEXTS)
    assert report["citations"] == []
    assert report["unsupported_count"] == 0
    assert verify_citations("", CONTEXTS)["citations"] == []


def test_threshold_is_configurable_and_validated():
    answer = "Refunds go back to the original payment method quickly."
    assert verify_citations(answer, CONTEXTS)["citations"][0]["supported"]
    strict = verify_citations(answer, CONTEXTS, threshold=0.99)
    assert strict["citations"][0]["supported"] is False
    for bad in (-0.1, 1.1, float("nan"), "high", None, True):
        with pytest.raises(ValueError):
            verify_citations(answer, CONTEXTS, threshold=bad)


def test_cjk_sentence_supported_and_invented_flagged():
    contexts = [
        {"text": "退款期限是购买后30天。支持团队周一至周五上班。",
         "source": "手册.txt", "chunk_index": 1}
    ]
    report = verify_citations(
        "退款期限是购买后30天。公司还提供终身免费保险。", contexts
    )
    assert report["citations"][0]["supported"] is True
    assert report["citations"][0]["source"] == "手册.txt"
    assert report["citations"][1]["supported"] is False
    assert report["unsupported_count"] == 1


# ---------------------------------------------------------------------- api --

def _upload_handbook(client, tenant, upload_file):
    resp = upload_file(tenant, SAMPLE_TXT, "northwind_handbook.txt", "text/plain")
    assert resp.status_code == 200, resp.text


def test_chat_verify_citations_on_extractive_answer(
    client, new_tenant, upload_file
):
    tenant = new_tenant()
    _upload_handbook(client, tenant, upload_file)
    body = client.post(
        f"/tenants/{tenant}/chat",
        json={"question": REFUND_QUESTION, "verify_citations": True},
    ).json()
    assert body["mode"] == "extractive-fallback"
    assert body["verify_citations"] is True
    assert body["citations"]
    # The extractive answer quotes the top chunk, so every checked
    # sentence is supported by it.
    assert body["unsupported_count"] == 0
    assert all(c["supported"] for c in body["citations"])
    assert all(
        c["source"] == "northwind_handbook.txt" for c in body["citations"]
    )
    assert any("30 days" in c["sentence"] for c in body["citations"])


def test_chat_verify_citations_off_by_default_is_unchanged(
    client, new_tenant, upload_file
):
    tenant = new_tenant()
    _upload_handbook(client, tenant, upload_file)
    plain = client.post(
        f"/tenants/{tenant}/chat", json={"question": REFUND_QUESTION}
    ).json()
    assert plain["verify_citations"] is False
    assert plain["citations"] is None
    assert plain["unsupported_count"] is None
    checked = client.post(
        f"/tenants/{tenant}/chat",
        json={"question": REFUND_QUESTION, "verify_citations": True},
    ).json()
    # Turning the check on changes nothing about the answer itself.
    assert checked["answer"] == plain["answer"]
    assert checked["sources"] == plain["sources"]
    assert checked["mode"] == plain["mode"]


def test_chat_verify_citations_no_documents(
    client, new_tenant
):
    tenant = new_tenant()
    body = client.post(
        f"/tenants/{tenant}/chat",
        json={"question": REFUND_QUESTION, "verify_citations": True},
    ).json()
    assert body["mode"] == "no-context"
    assert body["citations"]
    assert body["unsupported_count"] == len(body["citations"])
    assert all(c["source"] is None for c in body["citations"])


def test_chat_verify_citations_combines_with_hybrid_and_min_score(
    client, new_tenant, upload_file
):
    tenant = new_tenant()
    _upload_handbook(client, tenant, upload_file)
    body = client.post(
        f"/tenants/{tenant}/chat",
        json={
            "question": REFUND_QUESTION,
            "hybrid": True,
            "min_score": 0.01,
            "verify_citations": True,
        },
    ).json()
    assert body["retrieval"] == "hybrid"
    assert body["sources"]
    assert body["citations"]
    assert body["unsupported_count"] == 0
