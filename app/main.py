"""RAG Document Q&A API.

Multi-tenant retrieval-augmented generation over uploaded text documents:

* POST /tenants/{tenant_id}/documents - upload a .txt/.md/.pdf file; its
  text is extracted, chunked, embedded and stored in that tenant's own
  Qdrant collection. Pass ``?dedupe=true`` to skip chunks that duplicate
  ones already in the tenant's collection (exact normalised-text hash,
  or TF-cosine at/above ``dedup_threshold``, default 0.9); the response
  then reports how many chunks were skipped and what each duplicated.
* POST /tenants/{tenant_id}/chat      - ask a question; the top-k chunks from
  the tenant's collection are retrieved and used to build the LLM prompt.
  The last few turns of this tenant's conversation are included as
  context (in-memory, per tenant; see DELETE .../history to clear it).
  Pass ``"documents": ["file.txt"]`` to restrict retrieval to those
  uploaded documents (vector, hybrid and multi-query paths alike).
  Pass ``"mmr_lambda": 0.5`` to diversity-re-rank the candidate pool
  with Maximal Marginal Relevance so near-duplicate chunks do not
  crowd out the top-k. Pass ``"min_score": 0.3`` to drop retrieved
  chunks whose final score is below the threshold before they can
  ground an answer; if every chunk is dropped the answer is
  ``no-context`` with ``"no_context_reason": "below_min_score"``
  (mind the scale: cosine on the vector path, RRF ~0.01-0.03 on the
  hybrid / multi-query paths). Pass ``"verify_citations": true`` to
  check the finished answer sentence by sentence against the retrieved
  chunks (offline token-overlap + number guard): the response then
  carries a ``citations`` list marking each sentence supported or
  unsupported with its best-matching source chunk, plus
  ``unsupported_count``.
* DELETE /tenants/{tenant_id}/history - clear a tenant's stored chat
  history without touching its documents.
* GET  /tenants/{tenant_id}/documents - list the documents the tenant has
  indexed (filename + chunk count each).
* DELETE /tenants/{tenant_id}/documents/{filename} - remove one document's
  chunks; 404 when the tenant has no document by that name.
* GET  /tenants/{tenant_id}/stats     - chunk count for a tenant.
* DELETE /tenants/{tenant_id}         - drop a tenant's collection.
* GET  /health                        - liveness + active embedding mode.

With OPENAI_API_KEY set, embeddings and answers come from any
OpenAI-compatible API. Without it, the service runs fully offline: local
hashing embeddings and an extractive answer built from the top chunk.
"""

import functools
import httpx
from typing import Literal, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from .citations import verify_citations
from .config import settings
from .documents import extract_text, is_supported
from .embeddings import get_embedder
from .history import (
    MAX_MESSAGE_CHARS,
    ConversationHistory,
    format_history,
    trim_history,
)
from .multiquery import llm_rephrasings
from .rag import RagStore, validate_tenant_id

app = FastAPI(
    title="RAG Document Q&A API",
    description="Multi-tenant RAG chat over uploaded documents (FastAPI + Qdrant).",
    version="1.0.0",
)

store = RagStore(
    embedder=get_embedder(settings),
    qdrant_url=settings.qdrant_url,
    qdrant_path=settings.qdrant_path,
)

# Per-tenant in-memory chat history (multi-turn context). Cleared with
# the tenant; never persisted to disk.
history_store = ConversationHistory(max_turns=settings.chat_history_turns)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=MAX_MESSAGE_CHARS)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=settings.top_k, ge=1, le=20)
    # None = fall back to the HYBRID_RETRIEVAL setting; True/False override
    # it for this request. Hybrid fuses vector search with BM25 keyword
    # search (RRF), which helps exact-term questions vector search misses.
    hybrid: Optional[bool] = None
    # Same pattern for multi-query retrieval (MULTI_QUERY_RETRIEVAL):
    # expand the question into variants and fuse the per-variant rankings
    # with RRF, which helps when one phrasing misses the answering chunk.
    # With a chat API key configured the variants are LLM rephrasings;
    # offline they are the original question plus a keyword-only form.
    multi_query: Optional[bool] = None
    # Prior turns for this conversation, oldest first. When given, these
    # replace the server-side memory for this one call; when omitted, the
    # tenant's stored history is used (if history is enabled). At most
    # CHAT_HISTORY_TURNS turns are kept — older ones are dropped.
    history: Optional[list[ChatMessage]] = Field(default=None, max_length=20)
    # None = fall back to the CHAT_HISTORY_ENABLED setting; True/False
    # override it for this request. False means: no stored history is
    # read for this call and this turn is not recorded.
    history_enabled: Optional[bool] = None
    # Optional list of uploaded filenames to restrict retrieval to. Only
    # chunks whose ``source`` payload is one of these are searched —
    # vector, hybrid and multi-query paths alike. Omitted (or empty) means
    # no restriction. Names that were never uploaded match nothing.
    documents: Optional[list[str]] = Field(default=None, max_length=20)
    # Optional MMR diversity re-ranking strength, 0-1: 1 = pure
    # relevance (original order), 0 = pure diversity after the top hit.
    # The final top-k is picked from a 2*top_k candidate pool, trading
    # retrieval score against term-frequency cosine similarity to the
    # chunks already picked. Omitted = off, behaviour unchanged.
    mmr_lambda: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    # Optional minimum final retrieval score, -1 to 1: chunks scoring
    # below it are dropped and never enter the prompt, on every
    # retrieval path and combined with the document filter and MMR
    # (applied to the candidate pool before MMR picks, so MMR backfills
    # with above-threshold chunks). The score's scale depends on the
    # path: cosine similarity ([-1, 1], useful thresholds ~0.3-0.7) for
    # vector-only, but an RRF score (max ~0.033, useful ~0.01-0.03) for
    # hybrid / multi-query — a vector-style 0.5 blocks everything
    # there. Omitted = off, behaviour unchanged.
    min_score: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    # Check the finished answer against the retrieved chunks, sentence
    # by sentence (offline token overlap + a guard that every number
    # in the answer appears in the chunks). Applies to LLM and
    # extractive-fallback answers alike. Default off: the response
    # then carries citations/unsupported_count as null, exactly the
    # old behaviour otherwise.
    verify_citations: bool = False


def build_prompt(question: str, contexts, history=None) -> tuple:
    context_text = "\n\n".join(
        f"[{i + 1}] (source: {c['source']})\n{c['text']}"
        for i, c in enumerate(contexts)
    )
    system = (
        "You are a helpful assistant. Answer the user's question using only "
        "the context below. If the answer is not in the context, say you "
        "don't know. Cite sources like [1], [2] where relevant."
    )
    user_parts = [f"Context:\n{context_text}"]
    if history:
        user_parts.append(
            "Conversation so far:\n" + format_history(history)
        )
    user_parts.append(f"Question: {question}")
    return system, "\n\n".join(user_parts)


def generate_answer(
    question: str,
    contexts,
    history=None,
    min_score=None,
    dropped_below_min_score: int = 0,
) -> tuple:
    """Return (answer, mode). Uses the chat API when a key is configured,
    otherwise falls back to an extractive answer from the top chunk.

    History only enters the LLM prompt: the offline extractive fallback
    answers from the top retrieved chunk exactly as before.

    With no contexts, the answer distinguishes "nothing was retrieved"
    from "chunks were retrieved but every one scored below
    ``min_score``" (``dropped_below_min_score > 0``): the mode is
    ``no-context`` either way, but the wording — and the response's
    ``no_context_reason`` — say which happened.
    """
    if not contexts:
        if dropped_below_min_score:
            return (
                "I found documents for this tenant, but every retrieved "
                f"passage scored below the min_score threshold "
                f"({min_score}), so I can't answer from them. Lower "
                "min_score or upload more relevant documents.",
                "no-context",
            )
        return (
            "I don't have any documents for this tenant yet, so I can't "
            "answer that. Upload a document first.",
            "no-context",
        )
    if settings.openai_api_key:
        system, user = build_prompt(question, contexts, history=history)
        messages = [{"role": "system", "content": system}]
        messages.extend(history or [])
        messages.append({"role": "user", "content": user})
        try:
            resp = httpx.post(
                f"{settings.openai_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {settings.openai_api_key}"},
                json={
                    "model": settings.chat_model,
                    "messages": messages,
                    "temperature": 0.2,
                },
                timeout=60.0,
            )
            resp.raise_for_status()
            answer = resp.json()["choices"][0]["message"]["content"]
            return answer, "llm"
        except Exception:
            pass  # fall through to the offline extractive answer
    top = contexts[0]["text"].strip()
    return (
        f"Based on the uploaded documents, the most relevant passage is:\n\n{top}",
        "extractive-fallback",
    )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "embedder": store.embedder_name,
        "llm_configured": bool(settings.openai_api_key),
        "chat_model": settings.chat_model if settings.openai_api_key else None,
        "hybrid_retrieval": settings.hybrid_retrieval,
        "multi_query_retrieval": settings.multi_query_retrieval,
        "chat_history_enabled": settings.chat_history_enabled,
        "chat_history_turns": settings.chat_history_turns,
        "dedupe_on_ingest": settings.dedupe_on_ingest,
        "dedup_threshold": settings.dedup_threshold,
    }


@app.post("/tenants/{tenant_id}/documents")
async def upload_document(
    tenant_id: str,
    file: UploadFile = File(...),
    chunk_size: int = Query(
        default=settings.chunk_size,
        ge=1,
        le=10000,
        description="Max characters per chunk; defaults to CHUNK_SIZE.",
    ),
    chunk_overlap: int = Query(
        default=settings.chunk_overlap,
        ge=0,
        le=9999,
        description="Characters shared between consecutive chunks of an "
        "oversized paragraph; must be smaller than chunk_size.",
    ),
    dedupe: Optional[bool] = Query(
        default=None,
        description="Skip chunks duplicating ones already in this "
        "tenant's collection (exact hash or TF-cosine at/above "
        "dedup_threshold). Omitted = the DEDUPE_ON_INGEST setting.",
    ),
    dedup_threshold: float = Query(
        default=settings.dedup_threshold,
        gt=0.0,
        le=1.0,
        description="Near-duplicate TF-cosine threshold in (0, 1]; "
        "only used when dedupe is on.",
    ),
):
    try:
        validate_tenant_id(tenant_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if chunk_overlap >= chunk_size:
        raise HTTPException(
            status_code=400,
            detail="chunk_overlap must be smaller than chunk_size.",
        )
    filename = file.filename or ""
    if not is_supported(filename):
        raise HTTPException(
            status_code=400, detail="Only .txt, .md and .pdf files are supported."
        )
    raw = await file.read()
    try:
        text = extract_text(filename, raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not text.strip():
        raise HTTPException(status_code=400, detail="File is empty.")
    dedupe_on = settings.dedupe_on_ingest if dedupe is None else dedupe
    result = store.add_document_detailed(
        tenant_id=tenant_id,
        source=filename,
        text=text,
        chunk_size=chunk_size,
        overlap=chunk_overlap,
        dedupe=dedupe_on,
        dedup_threshold=dedup_threshold,
    )
    return {
        "tenant_id": tenant_id,
        "document": filename,
        "chunks_stored": result["chunks_stored"],
        "chunks_skipped_duplicates": result["chunks_skipped_duplicates"],
        "duplicates": result["duplicates"],
        "dedupe": dedupe_on,
        "dedup_threshold": result["dedup_threshold"],
        "total_chunks": store.count(tenant_id),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
    }


@app.post("/tenants/{tenant_id}/chat")
def chat(tenant_id: str, req: ChatRequest):
    try:
        validate_tenant_id(tenant_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    hybrid = settings.hybrid_retrieval if req.hybrid is None else req.hybrid
    multi_query = (
        settings.multi_query_retrieval
        if req.multi_query is None
        else req.multi_query
    )
    # LLM rephrasings only when a key is configured; otherwise the store
    # expands offline (original question + keyword-only variant).
    expander = (
        functools.partial(llm_rephrasings, settings=settings)
        if multi_query and settings.openai_api_key
        else None
    )
    # Normalize the document filter: strip whitespace, drop empties and
    # duplicates (order kept); an empty result means "no restriction".
    documents = None
    if req.documents:
        seen: set[str] = set()
        documents = []
        for name in req.documents:
            name = name.strip()
            if name and name not in seen:
                seen.add(name)
                documents.append(name)
        if not documents:
            documents = None
    detailed = store.search_detailed(
        tenant_id,
        req.question,
        req.top_k,
        hybrid=hybrid,
        multi_query=multi_query,
        query_expander=expander,
        documents=documents,
        mmr_lambda=req.mmr_lambda,
        min_score=req.min_score,
    )
    contexts = detailed["hits"]
    dropped_below_min_score = detailed["dropped_below_min_score"]
    history_enabled = (
        settings.chat_history_enabled
        if req.history_enabled is None
        else req.history_enabled
    )
    if req.history is not None:
        # Caller-supplied history replaces stored memory for this call.
        history = trim_history(
            [msg.model_dump() for msg in req.history],
            settings.chat_history_turns,
        )
    elif history_enabled:
        history = history_store.get(tenant_id)
    else:
        history = []
    answer, mode = generate_answer(
        req.question,
        contexts,
        history=history,
        min_score=req.min_score,
        dropped_below_min_score=dropped_below_min_score,
    )
    # Why there is no context, when there is none: the threshold dropped
    # everything retrieved ("below_min_score") vs nothing was retrieved
    # at all ("no_matches" — empty tenant, or a document filter matching
    # no uploaded file). None when chunks did ground the answer.
    if contexts:
        no_context_reason = None
    elif dropped_below_min_score:
        no_context_reason = "below_min_score"
    else:
        no_context_reason = "no_matches"
    if history_enabled:
        history_store.add(tenant_id, req.question, answer)
    # Citation check runs on the finished answer, whichever mode
    # produced it; off (the default) leaves both fields null.
    if req.verify_citations:
        report = verify_citations(answer, contexts)
        citations = report["citations"]
        unsupported_count = report["unsupported_count"]
    else:
        citations = None
        unsupported_count = None
    parts = []
    if hybrid:
        parts.append("hybrid")
    if multi_query:
        parts.append("multi-query")
    if req.mmr_lambda is not None:
        if not parts:
            parts.append("vector")
        parts.append("mmr")
    return {
        "tenant_id": tenant_id,
        "question": req.question,
        "answer": answer,
        "mode": mode,
        "retrieval": "+".join(parts) if parts else "vector",
        "documents": documents,
        "mmr_lambda": req.mmr_lambda,
        "min_score": req.min_score,
        "dropped_below_min_score": dropped_below_min_score,
        "no_context_reason": no_context_reason,
        "verify_citations": req.verify_citations,
        "citations": citations,
        "unsupported_count": unsupported_count,
        "history_turns": sum(1 for m in history if m["role"] == "user"),
        "sources": contexts,
    }


@app.delete("/tenants/{tenant_id}/history")
def clear_history(tenant_id: str):
    try:
        validate_tenant_id(tenant_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    cleared = history_store.clear(tenant_id)
    return {
        "tenant_id": tenant_id,
        "history_cleared": True,
        "turns_cleared": cleared,
    }


@app.get("/tenants/{tenant_id}/documents")
def list_documents(tenant_id: str):
    try:
        validate_tenant_id(tenant_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {
        "tenant_id": tenant_id,
        "documents": store.list_documents(tenant_id),
    }


@app.delete("/tenants/{tenant_id}/documents/{filename:path}")
def delete_document(tenant_id: str, filename: str):
    try:
        validate_tenant_id(tenant_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid document name.")
    removed = store.delete_document(tenant_id, filename)
    if removed == 0:
        raise HTTPException(
            status_code=404,
            detail=f"Document {filename!r} not found for this tenant.",
        )
    return {
        "tenant_id": tenant_id,
        "document": filename,
        "chunks_deleted": removed,
    }


@app.get("/tenants/{tenant_id}/stats")
def stats(tenant_id: str):
    try:
        validate_tenant_id(tenant_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"tenant_id": tenant_id, "chunks": store.count(tenant_id)}


@app.delete("/tenants/{tenant_id}")
def delete_tenant(tenant_id: str):
    try:
        validate_tenant_id(tenant_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    store.drop_tenant(tenant_id)
    history_store.clear(tenant_id)
    return {"tenant_id": tenant_id, "deleted": True}
