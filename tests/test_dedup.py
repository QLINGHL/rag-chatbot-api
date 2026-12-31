"""Ingestion near-duplicate suppression tests.

Unit tests cover app.dedup directly (exact hash, TF-cosine threshold,
intra-upload duplicates); API tests upload through POST /documents and
check stored/skipped counts, the duplicates report, tenant isolation
and the off-by-default behaviour.
"""

import math

import pytest

from app.dedup import (
    DedupIndex,
    chunk_hash,
    normalize_text,
    partition_chunks,
    validate_dedup_threshold,
)

REFUND = (
    "Refunds and returns policy for customers. Customers may request a "
    "full refund within thirty days of purchase when the product arrives "
    "damaged or defective. The support team reviews every refund request "
    "carefully and replies within two business days with instructions "
    "for returning the item to the warehouse."
)
# Three words edited: TF-cosine to REFUND is ~0.94.
REFUND_NEAR = (
    REFUND.replace("damaged", "broken")
    .replace("defective", "faulty")
    .replace("carefully", "promptly")
)
# Second half replaced: TF-cosine to REFUND is ~0.66.
REFUND_HALF = (
    "Refunds and returns policy for customers. Customers may request a "
    "full refund within thirty days of purchase when the product arrives "
    "damaged or defective. Shipping charges for international orders "
    "depend on weight and destination country and are calculated at "
    "checkout before payment."
)
# Disjoint vocabulary: cosine 0 to REFUND.
PROJECTOR = (
    "The aurora projector battery lasts forty hours on a single charge "
    "and recharges through a usb cable. Brightness reaches eight hundred "
    "lumens in cinema mode while the fan stays quiet during films."
)


def _chunk(text, source="doc.txt", index=0):
    return {"text": text, "source": source, "chunk_index": index}


def _upload(client, tenant, text, filename="doc.txt", **params):
    return client.post(
        f"/tenants/{tenant}/documents",
        files={"file": (filename, text.encode(), "text/plain")},
        params=params,
    )


# --- unit: hashing / validation -------------------------------------------


def test_normalize_and_hash_ignore_case_and_whitespace():
    assert normalize_text("  Refund\n\n  POLICY\t") == "refund policy"
    assert chunk_hash("Refund policy") == chunk_hash(" refund\npolicy ")
    assert chunk_hash("Refund policy") != chunk_hash("Refund policies")


@pytest.mark.parametrize(
    "bad", [0, 0.0, -0.1, 1.1, math.nan, math.inf, True, "high", None]
)
def test_validate_dedup_threshold_rejects_out_of_range(bad):
    with pytest.raises(ValueError):
        validate_dedup_threshold(bad)


@pytest.mark.parametrize("good", [1, 1.0, 0.9, 0.5, "0.75"])
def test_validate_dedup_threshold_accepts_in_range(good):
    assert validate_dedup_threshold(good) == float(good)


# --- unit: partition -------------------------------------------------------


def test_exact_duplicate_skipped_even_without_stored_hash():
    kept, skipped = partition_chunks(
        [_chunk(REFUND, source="copy.txt")],
        [_chunk(REFUND, source="original.txt", index=2)],
    )
    assert kept == []
    assert skipped == [
        {
            "chunk_index": 0,
            "matched_source": "original.txt",
            "matched_chunk_index": 2,
            "similarity": 1.0,
            "exact": True,
        }
    ]


def test_near_duplicate_with_few_words_edited_skipped():
    kept, skipped = partition_chunks(
        [_chunk(REFUND_NEAR, source="revised.txt")],
        [_chunk(REFUND, source="original.txt")],
    )
    assert kept == []
    assert skipped[0]["exact"] is False
    assert skipped[0]["matched_source"] == "original.txt"
    assert 0.9 <= skipped[0]["similarity"] < 1.0


def test_genuinely_new_content_is_kept():
    kept, skipped = partition_chunks(
        [_chunk(PROJECTOR)], [_chunk(REFUND)]
    )
    assert [c["text"] for c in kept] == [PROJECTOR]
    assert skipped == []


def test_duplicate_inside_one_upload_stored_once():
    kept, skipped = partition_chunks(
        [_chunk(REFUND, index=0), _chunk(REFUND_NEAR, index=1)], []
    )
    assert [c["chunk_index"] for c in kept] == [0]
    assert skipped[0]["chunk_index"] == 1
    assert skipped[0]["matched_chunk_index"] == 0


def test_threshold_one_keeps_near_duplicate_but_not_exact():
    kept, skipped = partition_chunks(
        [_chunk(REFUND_NEAR, index=0), _chunk(REFUND, index=1)],
        [_chunk(REFUND)],
        threshold=1.0,
    )
    assert [c["chunk_index"] for c in kept] == [0]
    assert [s["chunk_index"] for s in skipped] == [1]
    assert skipped[0]["exact"] is True


def test_lower_threshold_catches_heavier_edit():
    kept, _ = partition_chunks(
        [_chunk(REFUND_HALF)], [_chunk(REFUND)], threshold=0.9
    )
    assert len(kept) == 1  # ~0.66 cosine passes the default threshold
    kept, skipped = partition_chunks(
        [_chunk(REFUND_HALF)], [_chunk(REFUND)], threshold=0.6
    )
    assert kept == []
    assert skipped[0]["similarity"] == pytest.approx(0.66, abs=0.01)


def test_stored_hash_is_used_for_exact_match():
    index = DedupIndex(
        [{**_chunk(REFUND), "chunk_hash": chunk_hash(REFUND)}]
    )
    match = index.find_duplicate(REFUND.upper(), 0.9)
    assert match["exact"] is True
    assert match["similarity"] == 1.0


# --- API -------------------------------------------------------------------


def test_dedupe_off_by_default_reupload_stores_again(client, new_tenant):
    tenant = new_tenant()
    first = _upload(client, tenant, REFUND).json()
    second = _upload(client, tenant, REFUND, filename="again.txt").json()
    assert first["chunks_stored"] == 1
    assert second["chunks_stored"] == 1
    assert second["chunks_skipped_duplicates"] == 0
    assert second["duplicates"] == []
    assert second["dedupe"] is False
    assert second["dedup_threshold"] is None
    assert second["total_chunks"] == 2


def test_dedupe_reupload_skips_exact_duplicate(client, new_tenant):
    tenant = new_tenant()
    _upload(client, tenant, REFUND)
    resp = _upload(
        client, tenant, REFUND, filename="again.txt", dedupe="true"
    ).json()
    assert resp["chunks_stored"] == 0
    assert resp["chunks_skipped_duplicates"] == 1
    assert resp["duplicates"][0]["matched_source"] == "doc.txt"
    assert resp["duplicates"][0]["exact"] is True
    assert resp["dedupe"] is True
    assert resp["dedup_threshold"] == 0.9
    assert resp["total_chunks"] == 1


def test_dedupe_skips_near_duplicate_but_keeps_new_paragraph(
    client, new_tenant
):
    tenant = new_tenant()
    _upload(client, tenant, REFUND)
    # Two paragraphs, chunk_size forces one chunk per paragraph.
    resp = _upload(
        client,
        tenant,
        REFUND_NEAR + "\n\n" + PROJECTOR,
        filename="revised.txt",
        dedupe="true",
        chunk_size=400,
        chunk_overlap=0,
    ).json()
    assert resp["chunks_stored"] == 1
    assert resp["chunks_skipped_duplicates"] == 1
    assert resp["duplicates"][0]["chunk_index"] == 0
    assert resp["duplicates"][0]["matched_source"] == "doc.txt"
    assert resp["duplicates"][0]["exact"] is False
    assert resp["total_chunks"] == 2


def test_dedupe_is_per_tenant_not_across_tenants(client, new_tenant):
    tenant_a, tenant_b = new_tenant(), new_tenant()
    _upload(client, tenant_a, REFUND)
    resp = _upload(client, tenant_b, REFUND, dedupe="true").json()
    assert resp["chunks_stored"] == 1
    assert resp["chunks_skipped_duplicates"] == 0
    assert resp["total_chunks"] == 1


def test_dedupe_threshold_query_param(client, new_tenant):
    tenant = new_tenant()
    _upload(client, tenant, REFUND)
    # ~0.94 cosine: kept at a 0.99 threshold, skipped at 0.9.
    kept = _upload(
        client,
        tenant,
        REFUND_NEAR,
        filename="near.txt",
        dedupe="true",
        dedup_threshold=0.99,
    ).json()
    assert kept["chunks_stored"] == 1
    assert kept["dedup_threshold"] == 0.99


@pytest.mark.parametrize("bad", [0, -0.5, 1.5])
def test_dedupe_threshold_out_of_range_rejected(client, new_tenant, bad):
    resp = _upload(
        client, new_tenant(), REFUND, dedupe="true", dedup_threshold=bad
    )
    assert resp.status_code == 422


def test_health_reports_dedupe_settings(client):
    body = client.get("/health").json()
    assert body["dedupe_on_ingest"] is False
    assert body["dedup_threshold"] == 0.9
