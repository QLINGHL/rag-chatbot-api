"""RAG Document Q&A API.

Multi-tenant retrieval-augmented generation over uploaded text documents:

* POST /tenants/{tenant_id}/documents - upload a .txt/.md/.pdf file; its
  text is extracted, chunked, embedded and stored in that tenant's own
  Qdrant collection.
* POST /tenants/{tenant_id}/chat      - ask a question; the top-k chunks from
  the tenant's collection are retrieved and used to build the LLM prompt.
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
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from .config import settings
from .documents import extract_text, is_supported
from .embeddings import get_embedder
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


def build_prompt(question: str, contexts) -> tuple:
    context_text = "\n\n".join(
        f"[{i + 1}] (source: {c['source']})\n{c['text']}"
        for i, c in enumerate(contexts)
    )
    system = (
        "You are a helpful assistant. Answer the user's question using only "
        "the context below. If the answer is not in the context, say you "
        "don't know. Cite sources like [1], [2] where relevant."
    )
    user = f"Context:\n{context_text}\n\nQuestion: {question}"
    return system, user


def generate_answer(question: str, contexts) -> tuple:
    """Return (answer, mode). Uses the chat API when a key is configured,
    otherwise falls back to an extractive answer from the top chunk."""
    if not contexts:
        return (
            "I don't have any documents for this tenant yet, so I can't "
            "answer that. Upload a document first.",
            "no-context",
        )
    if settings.openai_api_key:
        system, user = build_prompt(question, contexts)
        try:
            resp = httpx.post(
                f"{settings.openai_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {settings.openai_api_key}"},
                json={
                    "model": settings.chat_model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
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
    chunks = store.add_document(
        tenant_id=tenant_id,
        source=filename,
        text=text,
        chunk_size=chunk_size,
        overlap=chunk_overlap,
    )
    return {
        "tenant_id": tenant_id,
        "document": filename,
        "chunks_stored": chunks,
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
    contexts = store.search(
        tenant_id,
        req.question,
        req.top_k,
        hybrid=hybrid,
        multi_query=multi_query,
        query_expander=expander,
    )
    answer, mode = generate_answer(req.question, contexts)
    parts = []
    if hybrid:
        parts.append("hybrid")
    if multi_query:
        parts.append("multi-query")
    return {
        "tenant_id": tenant_id,
        "question": req.question,
        "answer": answer,
        "mode": mode,
        "retrieval": "+".join(parts) if parts else "vector",
        "sources": contexts,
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
    return {"tenant_id": tenant_id, "deleted": True}
