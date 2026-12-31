# RAG Document Q&A API

[![CI](https://github.com/QLINGHL/rag-chatbot-api/actions/workflows/ci.yml/badge.svg)](https://github.com/QLINGHL/rag-chatbot-api/actions/workflows/ci.yml)

A multi-tenant **Retrieval-Augmented Generation (RAG)** service built with
**FastAPI** and **Qdrant**. Upload documents (`.txt`, `.md`, or `.pdf`) for a
tenant, then ask questions — the API retrieves the most relevant chunks from
that tenant's own vector collection, builds a grounded prompt, and answers
with an LLM.

Runs in two modes:

- **Online mode** — set `OPENAI_API_KEY` to use any OpenAI-compatible API
  (OpenAI, Azure, or a local gateway) for embeddings and chat answers.
- **Offline demo mode** — no keys at all. A pure Python/NumPy hashing
  embedder and an extractive answer fallback keep the full pipeline
  (upload → chunk → embed → retrieve → answer) working end-to-end.

## Features

- 📄 **Document ingestion** — upload `.txt` / `.md` / `.pdf` files (PDF text
  extracted with `pypdf`); automatic paragraph-aware chunking with overlap.
- 🏢 **Multi-tenant by design** — every tenant gets a dedicated Qdrant
  collection (`tenant_<id>`), so tenant data is physically isolated and can
  be dropped with one call.
- 🔎 **Semantic retrieval** — top-k cosine search per tenant, with source
  attribution (file name, chunk index, score) returned on every answer.
- 🔀 **Hybrid retrieval (optional)** — BM25 keyword search fused with the
  vector ranking via Reciprocal Rank Fusion (K=60), the same scheme as
  eaap-agent-platform's knowledge base. Enable per request with
  `"hybrid": true` on `/chat`, or globally with `HYBRID_RETRIEVAL=1`.
  Hybrid hits also report `vector_score` / `bm25_score`. On the sample
  handbook benchmark it lifts hit@1 from 0.92 to 1.00 (see
  `eval/evaluate.py --hybrid`).
- 🔁 **Multi-query retrieval (optional)** — one question is expanded into
  up to 3 variants (LLM rephrasings when a chat API key is configured,
  otherwise the original question plus a keyword-only form) and the
  per-variant rankings are fused with RRF, so a chunk one phrasing misses
  can be rescued by another. Enable per request with `"multi_query": true`
  on `/chat`, or globally with `MULTI_QUERY_RETRIEVAL=1`; it combines with
  hybrid (`"retrieval": "hybrid+multi-query"`). Hits report
  `matched_queries` — how many variants ranked the chunk.
- 💬 **Multi-turn chat (optional, on by default)** — the last
  `CHAT_HISTORY_TURNS` (default 4) turns per tenant are kept in memory
  and included in the LLM prompt, so follow-ups ("and the second one?")
  resolve against earlier turns. A request can pass its own `"history"`
  (list of `{"role", "content"}`) for one call, or set
  `"history_enabled": false` to skip memory; clear a tenant's history
  with `DELETE /tenants/{tenant_id}/history`. The offline extractive
  answer ignores history. History is per-tenant, like the collections.
- 📄 **Per-document filter** — a `/chat` request can pass `"documents":
  ["handbook.txt"]` to restrict retrieval to those uploaded files, so
  a question is answered only from the documents it names. The filter
  is a Qdrant `source` payload filter (the same predicate the delete
  endpoint uses): it applies to the vector search and to the hybrid
  BM25 corpus alike, and to every multi-query variant. Unknown names
  match nothing; an omitted or empty list means no restriction. The
  response echoes the applied filter in `"documents"`.
- 🌈 **MMR diversity re-ranking (optional)** — pass `"mmr_lambda": 0.5`
  (0–1) on `/chat` and the final top-k is picked by Maximal Marginal
  Relevance from a `2 * top_k` candidate pool:
  `lambda * relevance - (1 - lambda) * max TF-cosine to already-picked
  chunks`, so near-duplicate chunks stop crowding out diverse ones.
  `1` is pure relevance (original order), `0` is pure diversity after
  the top hit. It combines with hybrid, multi-query and the document
  filter; hits carry `mmr_score` and the response echoes `mmr_lambda`.
  Omitted = off, behaviour unchanged.
- 🚧 **Minimum-score threshold (optional)** — pass `"min_score": 0.3`
  (-1 to 1) on `/chat` and retrieved chunks whose final `score` is
  below it are dropped before they can ground an answer, so a question
  the documents never mention stops being answered from the
  least-irrelevant chunks. It applies on the vector, hybrid and
  multi-query paths, combined with the document filter, and to the
  candidate pool *before* MMR picks (so MMR backfills with
  above-threshold chunks). Mind the scale: the final score is a cosine
  similarity on the vector path (useful thresholds ~0.3–0.7) but an
  RRF score on the hybrid / multi-query paths (max ~0.033, useful
  ~0.01–0.03 — a cosine-style 0.5 blocks everything there). The
  response echoes `min_score`, reports `dropped_below_min_score`, and
  when the threshold drops everything the answer is `no-context` with
  `"no_context_reason": "below_min_score"` (vs `"no_matches"` when
  nothing was retrieved at all). Omitted = off, behaviour unchanged.
- 🧾 **Answer citation verification (optional)** — pass
  `"verify_citations": true` on `/chat` and the finished answer is
  checked sentence by sentence against the retrieved chunks, fully
  offline: each sentence's content-token overlap with its
  best-matching chunk must reach 0.5, and every number in the answer
  must appear in the chunks (so "refund within 90 days" against a
  chunk that says 30 is flagged even though the words overlap). The
  response carries a `citations` list — per sentence: `supported` /
  `unsupported`, `overlap`, the best-matching `source` file and
  `chunk_index`, and any `missing_numbers` — plus
  `unsupported_count`. It runs on LLM and extractive-fallback answers
  alike (`[1]`-style citation markers and the extractive preamble are
  not treated as claims). It is a lexical check, not a proof: a
  heavily paraphrased true sentence can be flagged for review, which
  is the point — invented details whose words or numbers never appear
  in the retrieved text get caught. Omitted = off, behaviour
  unchanged (`citations` / `unsupported_count` are `null`).
- ♻️ **Near-duplicate suppression on ingest (optional)** — upload with
  `?dedupe=true` (or set `DEDUPE_ON_INGEST=1`) and each new chunk is
  checked against the chunks already in that tenant's collection before
  it is embedded: an exact normalised-text hash match (same paragraph,
  different line breaks/capitalisation) or term-frequency cosine
  at/above `dedup_threshold` (default `0.9`, the same TF-cosine MMR
  uses) skips the chunk instead of storing another copy, so
  re-uploading a document or a revised edition does not spend top-k on
  duplicates. Duplicates inside one upload are suppressed too; judging
  is strictly within the tenant — another tenant's chunks never
  suppress yours. The upload response reports
  `chunks_skipped_duplicates` and a `duplicates` list naming the source
  file and chunk index each skipped chunk duplicated (with
  `similarity` and whether the match was `exact`). Omitted = off,
  behaviour unchanged.
- 🔌 **Pluggable embeddings** — OpenAI-compatible endpoint, or the built-in
  offline hashing embedder (TF-IDF-style, deterministic).
- 🗄️ **Flexible vector store** — Qdrant in local embedded mode (path-based)
  for zero-infra demos, or a Qdrant server when `QDRANT_URL` is set.
- 🐳 **Docker deployment** — `docker compose up` runs the API plus a Qdrant
  server, wired together out of the box.
- ✅ **Tested** — a pytest suite (`tests/`) covers health, upload/retrieval
  correctness, PDF ingestion, per-document management (list + delete),
  tenant isolation, hybrid retrieval (BM25 + RRF), multi-query retrieval
  (query expansion + N-way RRF fusion), multi-turn chat history
  (per-tenant memory, explicit history, opt-out, clear endpoint),
  per-document retrieval filter (vector / hybrid / multi-query paths,
  unknown names, empty list), MMR diversity re-ranking (lambda extremes,
  near-duplicate demotion, all retrieval paths), minimum-score threshold
  (weak-hit dropping on all paths, RRF vs cosine scale, MMR backfill,
  below-threshold vs no-matches), answer citation verification
  (supported vs invented sentences, changed-number guard, citation
  markers, CJK sentences, off-by-default), near-duplicate suppression
  on ingest (exact hash, near-duplicate threshold, intra-upload and
  cross-tenant isolation, off-by-default) and input validation —
  all fully offline.
  `test_smoke.py` remains as a quick script-style check.

## Tech Stack

| Layer        | Technology                                  |
|--------------|---------------------------------------------|
| API          | FastAPI, Pydantic, Uvicorn                  |
| Vector store | Qdrant (`qdrant-client`, embedded or server mode) |
| PDF parsing  | `pypdf`                                     |
| Embeddings   | OpenAI-compatible API, or local NumPy hashing embedder |
| LLM          | Any OpenAI-compatible chat completions API  |
| Deployment   | Docker + Docker Compose                     |
| Language     | Python 3.10+                                |

## Project Structure

```
rag-chatbot-api/
├── app/
│   ├── main.py        # FastAPI app: endpoints, prompt building, answer generation
│   ├── documents.py   # Text extraction for .txt / .md / .pdf uploads
│   ├── rag.py         # Chunking + multi-tenant Qdrant store
│   ├── hybrid.py      # BM25 keyword scoring + RRF fusion (mirrors EAAP)
│   ├── multiquery.py  # Query expansion (LLM rephrasings / keyword form)
│   ├── mmr.py         # MMR diversity re-ranking (TF-cosine redundancy)
│   ├── threshold.py   # Minimum-score threshold (cosine vs RRF score scales)
│   ├── citations.py   # Answer citation verification (per-sentence grounding)
│   ├── dedup.py       # Near-duplicate chunk suppression on ingest
│   ├── embeddings.py  # OpenAI embedder + offline hashing embedder
│   └── config.py      # Env-based settings (with .env support)
├── sample_docs/
│   ├── northwind_handbook.txt   # Sample text document
│   └── aurora_x200_guide.pdf    # Sample PDF document
├── eval/                # Offline retrieval benchmark (qa_set.json + evaluate.py)
├── tests/             # Pytest suite (offline, TestClient-based)
│   ├── conftest.py
│   ├── test_api.py
│   └── test_documents.py
├── demo.sh            # curl walkthrough against a running server
├── test_smoke.py      # Offline end-to-end smoke test (script form)
├── Dockerfile
├── docker-compose.yml # API + Qdrant server, one command
├── requirements.txt
└── .env.example
```

## Quickstart with Docker

The fastest way to run the full stack — API plus a real Qdrant server:

```bash
docker compose up --build
```

The API is then at <http://localhost:8000> (Swagger UI at `/docs`), and
Qdrant's dashboard/API at <http://localhost:6333>. Compose sets
`QDRANT_URL=http://qdrant:6333` for the API, so data persists in Qdrant's
own volume across restarts. Set `OPENAI_API_KEY` in your shell (or a `.env`
file) before `up` to enable online mode; without it the stack runs fully
offline.

## Setup (without Docker)

```bash
git clone <this-repo>
cd rag-chatbot-api

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # optional: add your OPENAI_API_KEY
```

## Run

```bash
uvicorn app.main:app --reload --port 8000
```

Without `QDRANT_URL`, Qdrant runs embedded and stores data under
`./data/qdrant`. Interactive docs (Swagger UI) are available at
<http://localhost:8000/docs>.

## Testing

```bash
python -m pytest tests/ -q
```

The suite runs fully offline against a throwaway store and covers: health,
`.txt` upload → retrieval correctness, tenant isolation, `.pdf` upload →
retrieval, and rejection of invalid file types / corrupt PDFs / bad tenant
ids.

A script-style smoke test is also included:

```bash
python test_smoke.py
```

It spins the app up in-process, uploads the sample handbook, and verifies
that a refund question retrieves the refund chunk and that tenants are
isolated from each other.

### Evaluation (offline retrieval)

`eval/` holds a small retrieval benchmark: 12 questions grounded in the
sample handbook, each with the answer phrase its chunk must contain.

```bash
python eval/evaluate.py
python eval/evaluate.py --top-k 2 --output eval/results.json
python eval/evaluate.py --hybrid --output eval/results-hybrid.json
python eval/evaluate.py --multi-query --output eval/results-multiquery.json
```

It uploads the sample document, asks every question through the real
`/chat` endpoint, and reports chunk-level hit@1, hit@k and MRR. Baseline
with the offline hashing embedder (2026-11-01): 12 questions, hit@1 0.92,
hit@4 1.00, MRR 0.958 — only the password question ranked 2nd, the rest
ranked 1st. With `--hybrid` (2026-11-05): hit@1 1.00, hit@4 1.00,
MRR 1.000 — the password question now ranks 1st. With `--multi-query`
alone (2026-11-27): hit@1 0.92, MRR 0.958 — no change on this set, which
is already near-saturated and whose questions are phrased close to the
document text; the offline keyword variant adds no new ranking signal
here. With `--hybrid --multi-query`: hit@1 1.00, MRR 1.000. The
multi-query gain on paraphrased questions is covered by the store-level
rescue test in `tests/test_multiquery.py` (a chunk the original question
ranks 2nd is lifted to 1st by its variants). The report file is a run
artifact and is not committed.

### Demo with curl

With the server running:

```bash
bash demo.sh
```

## API

### `GET /health`

```json
{ "status": "ok", "embedder": "local-hashing", "llm_configured": false }
```

### `POST /tenants/{tenant_id}/documents`

Upload a `.txt`, `.md`, or `.pdf` file (multipart, field name `file`). For
PDFs, text is extracted page by page first; from there the pipeline is the
same — the file is chunked, embedded, and stored in the tenant's collection.
Unsupported types, corrupt PDFs, and PDFs with no extractable text are
rejected with HTTP 400.

Chunking is configurable per upload with the `chunk_size` and
`chunk_overlap` query parameters (defaults `600` / `120`, also settable
via the `CHUNK_SIZE` / `CHUNK_OVERLAP` environment variables);
`chunk_overlap` must be smaller than `chunk_size`, and the response echoes
the values actually used. Overlap only applies when a single paragraph is
longer than `chunk_size` — short paragraphs are packed whole.

Near-duplicate suppression is opt-in per upload with `?dedupe=true`
(default from `DEDUPE_ON_INGEST`, off) and `?dedup_threshold=0.9`
(in `(0, 1]`, default from `DEDUP_THRESHOLD`): a new chunk that exactly
hash-matches an existing chunk in the same tenant, or whose
term-frequency cosine to the closest existing chunk reaches the
threshold, is skipped instead of stored — duplicates within the same
upload count too. The response then reports
`chunks_skipped_duplicates` and `duplicates` (per skipped chunk: its
`chunk_index`, the `matched_source` / `matched_chunk_index` it
duplicates, `similarity`, and `exact`); with dedupe off both report
zero/empty and every chunk is stored as before. Note the threshold is
lexical: at the default 0.9 a long paragraph with one changed number
still counts as a duplicate, so raise it towards 1 if small edits must
always be kept.

```bash
curl -X POST http://localhost:8000/tenants/acme/documents \
  -F "file=@sample_docs/northwind_handbook.txt"

curl -X POST http://localhost:8000/tenants/acme/documents \
  -F "file=@sample_docs/aurora_x200_guide.pdf"
```

```json
{
  "tenant_id": "acme",
  "document": "northwind_handbook.txt",
  "chunks_stored": 3,
  "total_chunks": 3
}
```

### `POST /tenants/{tenant_id}/chat`

```bash
curl -X POST http://localhost:8000/tenants/acme/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "How many days do customers have to request a refund?"}'
```

```json
{
  "tenant_id": "acme",
  "question": "How many days do customers have to request a refund?",
  "answer": "Based on the uploaded documents, the most relevant passage is:\n\nRefunds and Returns\nCustomers may request a full refund within 30 days of purchase...",
  "mode": "extractive-fallback",
  "sources": [
    {
      "text": "Refunds and Returns\nCustomers may request a full refund within 30 days ...",
      "source": "northwind_handbook.txt",
      "chunk_index": 0,
      "score": 0.61
    }
  ]
}
```

`mode` is `llm` when a chat API key is configured, and
`extractive-fallback` in offline mode. `sources` always shows exactly which
chunks grounded the answer. `retrieval` is `vector` by default, `hybrid`
when hybrid retrieval is on for the request, `multi-query` when multi-query
retrieval is on, or `hybrid+multi-query` when both are on; hybrid hits
additionally carry `vector_score` and `bm25_score` (either may be `null`
when the chunk only ranked on the other side), and multi-query hits carry
`matched_queries` (how many query variants ranked the chunk). With
`"mmr_lambda"` set, `retrieval` gains a `+mmr` suffix (e.g.
`vector+mmr`, `hybrid+mmr`), hits carry `mmr_score`, and the response
echoes `mmr_lambda` (`null` when off).

With `"min_score"` set (-1 to 1), chunks whose final `score` is below
the threshold are dropped and never enter the prompt; the response
echoes `min_score` (`null` when off) and reports
`dropped_below_min_score`. The threshold is judged on the final score,
whose scale depends on the path: cosine similarity ([-1, 1]) for
vector-only retrieval, but an RRF score for hybrid / multi-query
(each ranking contributes at most `1/61`, so a hybrid hit ranked first
by both sides scores only ~0.033). Use ~0.3–0.7 for vector, ~0.01–0.03
for hybrid / multi-query. It combines with `"documents"`, `"hybrid"`,
`"multi_query"` and `"mmr_lambda"` (applied to the candidate pool
before MMR picks, so MMR backfills with above-threshold chunks). If
every retrieved chunk is below the threshold, the answer is
`"mode": "no-context"` with `"no_context_reason": "below_min_score"`;
if nothing was retrieved at all (empty tenant, or a document filter
matching no uploaded file) the reason is `"no_matches"` instead, and
`null` when chunks did ground the answer.

With `"verify_citations": true`, the finished answer — LLM or
extractive-fallback — is checked sentence by sentence against the
retrieved chunks (offline content-token overlap, threshold 0.5, plus
a guard that every number in the answer appears in the chunks). The
response then carries `citations` (per sentence: `status`
`supported`/`unsupported`, `overlap`, best-matching `source` +
`chunk_index`, `missing_numbers`) and `unsupported_count`; with the
check off (the default) both are `null` and the answer is unchanged.
A `no-context` answer has no chunks to support it, so its sentences
are all reported unsupported.

Multi-turn: the response also reports `history_turns` — how many prior
turns were included in the prompt. By default the API keeps the last
`CHAT_HISTORY_TURNS` (4) turns per tenant in memory and reuses them on
the next call. A request can instead pass its own history for that one
call:

```bash
curl -X POST http://localhost:8000/tenants/acme/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "And what about exchanges?", "history": [{"role": "user", "content": "How many days do customers have to request a refund?"}, {"role": "assistant", "content": "30 days."}]}'
```

History only enters the prompt sent to the LLM; the offline extractive
answer is unchanged by it. To stop the server keeping history, set
`CHAT_HISTORY_ENABLED=0` globally or `"history_enabled": false` on a
request (that turn is then neither read from nor written to memory).
Clear a tenant's stored history without touching its documents:

```bash
curl -X DELETE http://localhost:8000/tenants/acme/history
```

To answer only from specific documents, pass their filenames:

```bash
curl -X POST http://localhost:8000/tenants/acme/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "How many days do customers have to request a refund?", "documents": ["northwind_handbook.txt"]}'
```

The filter restricts the vector search, the hybrid BM25 corpus and every
multi-query variant to those documents, so no chunk from another document
can ground the answer; it combines with `"hybrid"` and `"multi_query"`.
The response echoes the applied filter in `"documents"` (`null` when
unrestricted). A name that was never uploaded matches nothing, so a
filter listing only unknown names returns `"mode": "no-context"`.

Deleting a tenant (`DELETE /tenants/{tenant_id}`) also clears its history.

### `GET /tenants/{tenant_id}/documents` · `DELETE /tenants/{tenant_id}/documents/{filename}`

List the documents a tenant has indexed (each entry: filename + chunk
count — aggregated from chunk payloads, no separate registry), and remove
a single document's chunks. Deleting a missing document returns 404;
path-traversal style names (`/`, `..`, `\`) are rejected with 400.

### `GET /tenants/{tenant_id}/stats` · `DELETE /tenants/{tenant_id}`

Chunk count for a tenant, and dropping a tenant's whole collection.

## Configuration

| Variable          | Default                      | Description                                   |
|-------------------|------------------------------|-----------------------------------------------|
| `OPENAI_API_KEY`  | *(empty = offline mode)*     | API key for embeddings + chat                 |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1`  | Any OpenAI-compatible base URL                |
| `CHAT_MODEL`      | `gpt-4o-mini`                | Chat model for answers                        |
| `EMBEDDING_MODEL` | `text-embedding-3-small`     | Embedding model (online mode)                 |
| `QDRANT_URL`      | *(empty = embedded mode)*    | Qdrant server URL, e.g. `http://qdrant:6333`  |
| `QDRANT_PATH`     | `./data/qdrant`              | Local Qdrant storage path (embedded mode)     |
| `TOP_K`           | `4`                          | Chunks retrieved per question                 |
| `CHUNK_SIZE`      | `600`                        | Default chunk size in characters (overridable per upload) |
| `CHUNK_OVERLAP`   | `120`                        | Default chunk overlap in characters; must be smaller than `CHUNK_SIZE` |
| `HYBRID_RETRIEVAL`| *(empty = off)*              | `1`/`true` enables hybrid (vector + BM25, RRF) retrieval by default; per-request `"hybrid"` overrides it |
| `MULTI_QUERY_RETRIEVAL`| *(empty = off)*         | `1`/`true` enables multi-query retrieval by default (question expanded into up to 3 variants, rankings fused by RRF); per-request `"multi_query"` overrides it |
| `CHAT_HISTORY_ENABLED`| *(empty = on)*             | `0`/`false` turns off per-tenant in-memory chat history globally; per-request `"history_enabled"` overrides it |
| `CHAT_HISTORY_TURNS`| `4`                          | How many prior turns (user question + assistant answer) are kept per tenant and included in the LLM prompt; older turns are dropped |
| `DEDUPE_ON_INGEST`| *(empty = off)*              | `1`/`true` enables near-duplicate chunk suppression on upload by default; per-upload `?dedupe=` overrides it |
| `DEDUP_THRESHOLD` | `0.9`                        | TF-cosine at/above which a new chunk counts as a near-duplicate of an existing one in the same tenant (exact hash matches always count); per-upload `?dedup_threshold=` overrides it |

> Note: a tenant's collection is created with the vector size of the
> embedder active at first upload. If you switch embedders (e.g. from the
> offline embedder to OpenAI), delete the tenant's collection and re-upload.

## Production Notes

- For anything beyond a demo, run Qdrant as a server: set `QDRANT_URL`
  (the included `docker-compose.yml` does this) or point it at a Qdrant
  Cloud cluster — no code changes needed.
- Add auth (API keys / JWT) in front of the tenant endpoints and validate
  tenant ownership before serving requests.
- The offline hashing embedder is a demo/testing tool; use a real embedding
  model for production retrieval quality.
- Scanned/image-only PDFs have no embedded text and are rejected; add an
  OCR step (e.g. Tesseract) in front of ingestion if you need them.

## License

MIT
