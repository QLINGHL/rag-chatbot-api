"""Retrieval layer: chunking + a multi-tenant Qdrant store.

Multi-tenancy model: every tenant gets its own Qdrant collection named
``tenant_<tenant_id>``. That gives hard isolation between tenants (no payload
filtering mistakes can leak documents across tenants) and makes per-tenant
deletion a single drop-collection call.

By default Qdrant runs in local embedded mode (path-based storage), so no
server or Docker is required to run the demo. If ``QDRANT_URL`` is set,
the store connects to a Qdrant server instead (see docker-compose.yml).
"""

import re
import uuid
from typing import Dict, List

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams,
)

from .hybrid import bm25_scores, rrf_fuse, rrf_fuse_many, tokenize
from .mmr import mmr_rerank, validate_mmr_lambda
from .multiquery import DEFAULT_NUM_VARIANTS, expand_query

_TENANT_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def validate_tenant_id(tenant_id: str) -> str:
    if not _TENANT_RE.match(tenant_id):
        raise ValueError(
            "tenant_id must be 1-64 chars of letters, digits, '-' or '_'"
        )
    return tenant_id


def collection_name(tenant_id: str) -> str:
    return f"tenant_{tenant_id.lower()}"


def source_filter(documents) -> Filter | None:
    """Qdrant payload filter restricting hits to the given document names.

    Returns ``None`` when ``documents`` is empty/``None`` (no restriction).
    Names are deduplicated and stripped of surrounding whitespace;
    the filter matches the ``source`` payload that
    :meth:`RagStore.add_document` writes per chunk — the same predicate
    :meth:`RagStore.delete_document` uses.
    """
    names = sorted({d.strip() for d in (documents or []) if d and d.strip()})
    if not names:
        return None
    return Filter(
        must=[FieldCondition(key="source", match=MatchAny(any=names))]
    )


def chunk_text(text: str, chunk_size: int = 600, overlap: int = 120) -> List[str]:
    """Split text into overlapping chunks.

    Paragraphs are kept together where possible; oversized paragraphs are
    windowed with overlap so facts near a boundary still appear in a chunk.

    Raises ``ValueError`` for invalid windows: ``chunk_size`` must be at
    least 1 and ``overlap`` must satisfy ``0 <= overlap < chunk_size``
    (an overlap at or above the window size would never advance and
    would loop forever on an oversized paragraph).
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1.")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size.")
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []

    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    chunks: List[str] = []
    current = ""

    def flush(buf: str) -> None:
        if buf:
            chunks.append(buf)

    for block in blocks:
        if len(block) > chunk_size:
            flush(current)
            current = ""
            start = 0
            while start < len(block):
                chunks.append(block[start : start + chunk_size])
                if start + chunk_size >= len(block):
                    break
                start += chunk_size - overlap
        elif len(current) + len(block) + 1 <= chunk_size:
            current = f"{current}\n{block}" if current else block
        else:
            flush(current)
            current = block
    flush(current)
    return chunks


class RagStore:
    """Thin wrapper over Qdrant + an embedder.

    Connects to a Qdrant server when ``qdrant_url`` is given, otherwise
    uses local embedded mode persisted at ``qdrant_path``.
    """

    def __init__(self, embedder, qdrant_url: str = "", qdrant_path: str = ""):
        if qdrant_url:
            self._client = QdrantClient(url=qdrant_url)
        else:
            self._client = QdrantClient(path=qdrant_path)
        self._embedder = embedder

    @property
    def embedder_name(self) -> str:
        return getattr(self._embedder, "name", "unknown")

    def ensure_collection(self, tenant_id: str) -> str:
        name = collection_name(tenant_id)
        if not self._client.collection_exists(name):
            self._client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(
                    size=self._embedder.dim, distance=Distance.COSINE
                ),
            )
        return name

    def add_document(
        self, tenant_id: str, source: str, text: str, chunk_size: int, overlap: int
    ) -> int:
        name = self.ensure_collection(tenant_id)
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            return 0
        vectors = self._embedder.embed(chunks)
        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector.tolist(),
                payload={"text": chunk, "source": source, "chunk_index": i},
            )
            for i, (chunk, vector) in enumerate(zip(chunks, vectors))
        ]
        self._client.upsert(collection_name=name, points=points)
        return len(points)

    def _vector_search(self, name: str, vector, limit: int, query_filter=None) -> List[Dict]:
        """Vector search; returns hits with their Qdrant point id attached.

        ``query_filter`` (a Qdrant ``Filter``) restricts the search to the
        matching points — used to scope retrieval to selected documents.
        """
        try:  # qdrant-client >= 1.10
            result = self._client.query_points(
                collection_name=name,
                query=vector,
                limit=limit,
                query_filter=query_filter,
            )
            hits = result.points
        except AttributeError:  # older clients
            hits = self._client.search(
                collection_name=name,
                query_vector=vector,
                limit=limit,
                query_filter=query_filter,
            )
        return [
            {
                "id": str(hit.id),
                "text": hit.payload.get("text", ""),
                "source": hit.payload.get("source"),
                "chunk_index": hit.payload.get("chunk_index"),
                "score": float(hit.score),
            }
            for hit in hits
        ]

    def _scroll_corpus(self, name: str, query_filter=None) -> List[Dict]:
        """All chunks of a collection (id + payload), for BM25 scoring.

        ``query_filter`` restricts the corpus to the matching points, so
        hybrid retrieval over selected documents never scores chunks from
        documents outside the filter.
        """
        corpus: List[Dict] = []
        offset = None
        while True:
            records, offset = self._client.scroll(
                collection_name=name,
                limit=1000,
                offset=offset,
                with_payload=True,
                with_vectors=False,
                scroll_filter=query_filter,
            )
            for record in records:
                payload = record.payload or {}
                corpus.append(
                    {
                        "id": str(record.id),
                        "text": payload.get("text", ""),
                        "source": payload.get("source"),
                        "chunk_index": payload.get("chunk_index"),
                    }
                )
            if offset is None:
                break
        return corpus

    def search(
        self,
        tenant_id: str,
        query: str,
        top_k: int,
        hybrid: bool = False,
        multi_query: bool = False,
        num_variants: int = DEFAULT_NUM_VARIANTS,
        query_expander=None,
        documents=None,
        mmr_lambda=None,
    ) -> List[Dict]:
        """Retrieve the top-k chunks for a query.

        With ``documents`` given (a list of uploaded filenames), retrieval
        is restricted to chunks of those documents: the vector search gets
        a Qdrant ``source`` payload filter, and the hybrid BM25 corpus is
        scrolled with the same filter, so chunks from other documents can
        neither rank nor be fused in. Names that were never uploaded simply
        match nothing; an empty list behaves like ``None`` (no restriction).
        The restriction applies identically to the vector-only, hybrid and
        multi-query paths.

        Vector-only by default (Qdrant cosine search). With ``hybrid=True``,
        BM25 keyword scores over the tenant's whole chunk corpus are fused
        with the vector ranking via Reciprocal Rank Fusion (K=60, same as
        eaap-agent-platform), so an exact-keyword match can surface a chunk
        the vector ranking missed. Hybrid hits additionally carry
        ``vector_score`` / ``bm25_score`` (``None`` when a chunk only
        ranked on the other side).

        With ``multi_query=True``, the question is first expanded into up
        to ``num_variants`` variants (see :mod:`app.multiquery`), each
        variant is retrieved the same way, and the per-variant rankings
        are fused with RRF. ``query_expander`` is an optional callable
        ``(question, count) -> list[str]`` supplying LLM rephrasings; with
        none given the expansion is the deterministic offline one. Hits
        additionally carry ``matched_queries`` — how many variants ranked
        the chunk in their candidate pool.

        With ``mmr_lambda`` given (0-1), the final top-k is picked by
        Maximal Marginal Relevance from a ``2 * top_k`` candidate pool
        (see :mod:`app.mmr`): relevance is the retrieval score, redundancy
        is term-frequency cosine against already-picked chunks, so
        near-duplicate chunks stop crowding out diverse ones. It applies
        to the vector-only, hybrid and multi-query paths alike, and hits
        additionally carry ``mmr_score``. ``None`` (the default) disables
        it and behaviour is exactly as before.
        """
        if mmr_lambda is not None:
            mmr_lambda = validate_mmr_lambda(mmr_lambda)
        name = self.ensure_collection(tenant_id)
        query_filter = source_filter(documents)
        if multi_query:
            return self._multi_query_search(
                name,
                query,
                top_k,
                hybrid,
                num_variants,
                query_expander,
                query_filter,
                mmr_lambda,
            )
        vector = self._embedder.embed([query])[0].tolist()
        if not hybrid:
            pool_k = top_k * 2 if mmr_lambda is not None else top_k
            hits = [
                {k: v for k, v in hit.items() if k != "id"}
                for hit in self._vector_search(name, vector, pool_k, query_filter)
            ]
            if mmr_lambda is not None:
                return mmr_rerank(hits, top_k, mmr_lambda)
            return hits

        # Candidate pool wider than top_k: fusion needs both rankings to
        # see chunks the other side would have cut off.
        candidate_limit = max(top_k * 2, 20)
        vec_hits = self._vector_search(name, vector, candidate_limit, query_filter)
        corpus = self._scroll_corpus(name, query_filter)
        bm25 = bm25_scores(tokenize(query), corpus)
        bm25_ranked = [
            cid for cid, _ in sorted(bm25.items(), key=lambda kv: -kv[1])
        ]
        fused = rrf_fuse(
            [hit["id"] for hit in vec_hits],
            bm25_ranked,
            top_k=top_k * 2 if mmr_lambda is not None else top_k,
        )
        by_id = {hit["id"]: hit for hit in vec_hits}
        by_id.update(
            {doc["id"]: doc for doc in corpus if doc["id"] not in by_id}
        )
        vec_scores = {hit["id"]: hit["score"] for hit in vec_hits}
        out = []
        for entry in fused:
            hit = by_id[entry["id"]]
            out.append(
                {
                    "text": hit["text"],
                    "source": hit.get("source"),
                    "chunk_index": hit.get("chunk_index"),
                    "score": round(entry["score"], 6),
                    "vector_score": (
                        round(vec_scores[entry["id"]], 6)
                        if entry["id"] in vec_scores
                        else None
                    ),
                    "bm25_score": (
                        round(bm25[entry["id"]], 4)
                        if entry["id"] in bm25
                        else None
                    ),
                }
            )
        if mmr_lambda is not None:
            return mmr_rerank(out, top_k, mmr_lambda)
        return out

    def _multi_query_search(
        self,
        name: str,
        query: str,
        top_k: int,
        hybrid: bool,
        num_variants: int,
        query_expander,
        query_filter=None,
        mmr_lambda=None,
    ) -> List[Dict]:
        """Expand ``query`` into variants, retrieve each one, fuse with RRF.

        The corpus is scrolled once and shared across variants (it does
        not depend on the query). Per-variant scores are reported as the
        best value across variants, so a chunk rescued by a rephrasing
        still shows how strongly it matched. ``query_filter`` restricts
        every per-variant vector search and the shared corpus to the
        selected documents.
        """
        queries = expand_query(
            query, num_variants=num_variants, llm_expand=query_expander
        )
        candidate_limit = max(top_k * 2, 20)
        corpus = self._scroll_corpus(name, query_filter) if hybrid else []
        by_id: Dict[str, Dict] = {doc["id"]: doc for doc in corpus}
        rankings: List[List[str]] = []
        vec_scores: Dict[str, float] = {}
        bm25_best: Dict[str, float] = {}
        for variant in queries:
            vector = self._embedder.embed([variant])[0].tolist()
            vec_hits = self._vector_search(name, vector, candidate_limit, query_filter)
            for hit in vec_hits:
                by_id.setdefault(hit["id"], hit)
                prev = vec_scores.get(hit["id"])
                if prev is None or hit["score"] > prev:
                    vec_scores[hit["id"]] = hit["score"]
            if hybrid:
                bm25 = bm25_scores(tokenize(variant), corpus)
                bm25_ranked = [
                    cid for cid, _ in sorted(bm25.items(), key=lambda kv: -kv[1])
                ]
                for cid, score in bm25.items():
                    prev = bm25_best.get(cid)
                    if prev is None or score > prev:
                        bm25_best[cid] = score
                ranked = [
                    entry["id"]
                    for entry in rrf_fuse(
                        [hit["id"] for hit in vec_hits],
                        bm25_ranked,
                        top_k=candidate_limit,
                    )
                ]
            else:
                ranked = [hit["id"] for hit in vec_hits]
            rankings.append(ranked)
        fused = rrf_fuse_many(
            rankings, top_k=top_k * 2 if mmr_lambda is not None else top_k
        )
        matched: Dict[str, int] = {}
        for ranking in rankings:
            for cid in ranking:
                matched[cid] = matched.get(cid, 0) + 1
        out = []
        for entry in fused:
            hit = by_id[entry["id"]]
            item: Dict = {
                "text": hit["text"],
                "source": hit.get("source"),
                "chunk_index": hit.get("chunk_index"),
                "score": round(entry["score"], 6),
                "matched_queries": matched[entry["id"]],
            }
            if hybrid:
                item["vector_score"] = (
                    round(vec_scores[entry["id"]], 6)
                    if entry["id"] in vec_scores
                    else None
                )
                item["bm25_score"] = (
                    round(bm25_best[entry["id"]], 4)
                    if entry["id"] in bm25_best
                    else None
                )
            out.append(item)
        if mmr_lambda is not None:
            return mmr_rerank(out, top_k, mmr_lambda)
        return out

    def count(self, tenant_id: str) -> int:
        name = self.ensure_collection(tenant_id)
        info = self._client.get_collection(name)
        return int(info.points_count or 0)

    def list_documents(self, tenant_id: str) -> List[Dict]:
        """List documents uploaded to a tenant, aggregated from chunk payloads.

        No separate registry is kept: each point's payload carries its
        ``source`` filename, so the listing works retroactively for
        documents indexed before this endpoint existed.
        """
        name = self.ensure_collection(tenant_id)
        docs: Dict[str, Dict] = {}
        offset = None
        while True:
            records, offset = self._client.scroll(
                collection_name=name,
                limit=1000,
                offset=offset,
                with_payload=["source"],
                with_vectors=False,
            )
            for record in records:
                source = (record.payload or {}).get("source")
                if source is None:
                    continue
                entry = docs.setdefault(source, {"document": source, "chunks": 0})
                entry["chunks"] += 1
            if offset is None:
                break
        return sorted(docs.values(), key=lambda d: d["document"])

    def delete_document(self, tenant_id: str, filename: str) -> int:
        """Delete every chunk of one document; returns the number removed."""
        name = self.ensure_collection(tenant_id)
        flt = Filter(
            must=[FieldCondition(key="source", match=MatchValue(value=filename))]
        )
        result = self._client.count(collection_name=name, count_filter=flt)
        removed = int(result.count or 0)
        if removed:
            self._client.delete(collection_name=name, points_selector=flt)
        return removed

    def drop_tenant(self, tenant_id: str) -> None:
        name = collection_name(tenant_id)
        if self._client.collection_exists(name):
            self._client.delete_collection(name)
