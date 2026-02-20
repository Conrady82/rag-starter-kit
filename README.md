# RAG Starter Kit

[![CI](https://github.com/Conrady82/rag-starter-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/Conrady82/rag-starter-kit/actions)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A production-ready **Retrieval-Augmented Generation (RAG)** API. Ingest documents, query them with natural language, get streamed LLM answers grounded in your data.

Works with **OpenAI** and **Anthropic Claude** — switch providers with one env var.

---

## Architecture

```mermaid
graph LR
    Client -->|POST /ingest/text| Chunker
    Client -->|POST /ingest/url| Chunker
    Chunker --> Embedder
    Embedder -->|vectors| ChromaDB[(ChromaDB)]

    Client -->|POST /query| QueryHandler
    QueryHandler --> Embedder
    Embedder -->|query vector| ChromaDB
    ChromaDB -->|top-k chunks| LLM
    LLM -->|SSE stream| Client

    style ChromaDB fill:#4a90d9,color:#fff
    style LLM fill:#7b68ee,color:#fff
```

**Data flow:**
1. **Ingest** — text is chunked → embedded (ada-002 or sentence-transformers) → stored in ChromaDB
2. **Query** — question is embedded → top-k similar chunks retrieved → LLM answers with context → streamed via SSE

---

## Quick Start

```bash
git clone https://github.com/Conrady82/rag-starter-kit.git
cd rag-starter-kit
cp .env.example .env    # add your API key
docker-compose up
```

API is live at `http://localhost:8000`. Docs at `http://localhost:8000/docs`.

**No Docker?**
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

---

## API Reference

### Ingest text
```bash
curl -X POST http://localhost:8000/ingest/text \
  -H "Content-Type: application/json" \
  -d '{
    "text": "FastAPI is a modern, fast web framework for building APIs with Python...",
    "collection": "my-docs",
    "source": "fastapi-docs"
  }'
```
```json
{ "collection": "my-docs", "chunks_added": 3, "source": "fastapi-docs" }
```

### Ingest URL (text or PDF)
```bash
curl -X POST http://localhost:8000/ingest/url \
  -H "Content-Type: application/json" \
  -d '{
    "url": "https://example.com/whitepaper.pdf",
    "collection": "my-docs"
  }'
```

### Query (streaming)
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is FastAPI best used for?",
    "collection": "my-docs",
    "top_k": 5,
    "stream": true
  }'
```
Response: `text/event-stream` — tokens arrive as `data: <token>\n\n`, terminated by `data: [DONE]\n\n`.

### Collection stats
```bash
curl http://localhost:8000/collection/my-docs/stats
# { "collection": "my-docs", "document_count": 42 }
```

### Delete collection
```bash
curl -X DELETE http://localhost:8000/collection/my-docs
```

---

## Configuration

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `openai` | `openai` or `anthropic` |
| `OPENAI_API_KEY` | — | Required if provider is openai |
| `OPENAI_MODEL` | `gpt-4o-mini` | Any OpenAI chat model |
| `ANTHROPIC_API_KEY` | — | Required if provider is anthropic |
| `ANTHROPIC_MODEL` | `claude-3-5-haiku-20241022` | Any Anthropic model |
| `CHROMA_PATH` | `./chroma_db` | ChromaDB persistence path |
| `ALLOWED_ORIGINS` | `*` | Comma-separated CORS origins |

**Switch to Anthropic:**
```bash
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
```

**Use local embeddings (no API key for embeddings):**
Set `LLM_PROVIDER=anthropic` — the embedder falls back to `all-MiniLM-L6-v2` via `sentence-transformers`.

---

## Project Structure

```
rag-starter-kit/
├── app/
│   ├── main.py                 # FastAPI app, CORS, router registration
│   ├── routes/
│   │   ├── ingest.py           # POST /ingest/text, POST /ingest/url
│   │   ├── query.py            # POST /query (streaming SSE)
│   │   └── collections.py     # GET/DELETE /collection/{name}
│   └── services/
│       ├── chunker.py          # Word-boundary chunking with overlap
│       ├── embedder.py         # OpenAI ada-002 / sentence-transformers
│       ├── retriever.py        # ChromaDB CRUD + similarity search
│       └── llm.py              # OpenAI + Anthropic streaming abstraction
├── tests/
│   └── test_api.py             # pytest suite (LLM mocked, DB in tmp dir)
├── .github/workflows/ci.yml    # GitHub Actions: test + lint on push
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── .env.example
```

---

## Testing

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Tests mock all LLM calls — no API keys needed to run the suite. ChromaDB runs in a temporary directory, cleaned up after each test.

---

## Use This For

This architecture powers:
- **Internal knowledge bases** — ingest your company wiki, answer employee questions
- **Document Q&A** — legal docs, medical literature, technical manuals
- **Customer support bots** — ingest your help center, answer support tickets
- **Code documentation search** — ingest your codebase, query it in natural language
- **Research assistants** — ingest papers, synthesize answers across sources

---

## Extending

**Add a new LLM provider:** Add a `_yourprovider_stream()` function in `app/services/llm.py` and handle it in `stream_answer()`.

**Persistent collections per user:** Add a `user_id` field to `IngestTextRequest` and namespace collection names as `f"{user_id}_{collection}"`.

**Metadata filtering:** ChromaDB supports `where` filters — extend `similarity_search()` to accept `filter_metadata: dict`.

**Re-ranking:** After retrieval, add a cross-encoder re-ranking step in `query.py` before passing chunks to the LLM.

---

## License

MIT — use it, fork it, build on it.

---

*Built by [Conrad Preston](https://conradpreston.dev) — Senior Software Engineer specializing in AI/LLM systems and full-stack development.*
