"""Ingest route — accepts text or a URL to a plain-text / PDF file."""
import hashlib
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, HttpUrl
from typing import Optional

from app.services.chunker import chunk_text
from app.services.embedder import embed
from app.services.retriever import add_documents

router = APIRouter()


class IngestTextRequest(BaseModel):
    text: str
    collection: str = "default"
    source: Optional[str] = None
    chunk_size: int = 500
    overlap: int = 50


class IngestUrlRequest(BaseModel):
    url: HttpUrl
    collection: str = "default"
    chunk_size: int = 500
    overlap: int = 50


class IngestResponse(BaseModel):
    collection: str
    chunks_added: int
    source: Optional[str]


@router.post("/ingest/text", response_model=IngestResponse)
def ingest_text(req: IngestTextRequest) -> IngestResponse:
    if not req.text.strip():
        raise HTTPException(status_code=422, detail="text must not be empty")
    chunks = chunk_text(req.text, req.chunk_size, req.overlap)
    embeddings = embed(chunks)
    # Deterministic IDs based on content hash
    ids = [hashlib.md5(c.encode()).hexdigest() for c in chunks]
    metadatas = [{"source": req.source or "direct", "chunk_index": i}
                 for i in range(len(chunks))]
    added = add_documents(req.collection, chunks, embeddings, metadatas, ids)
    return IngestResponse(collection=req.collection, chunks_added=added, source=req.source)


@router.post("/ingest/url", response_model=IngestResponse)
def ingest_url(req: IngestUrlRequest) -> IngestResponse:
    import urllib.request
    url_str = str(req.url)
    try:
        with urllib.request.urlopen(url_str, timeout=15) as resp:
            raw = resp.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not fetch URL: {e}")

    content_type = ""
    if hasattr(resp, "headers"):
        content_type = resp.headers.get("content-type", "")

    if "pdf" in content_type or url_str.lower().endswith(".pdf"):
        try:
            import io
            import pypdf
            reader = pypdf.PdfReader(io.BytesIO(raw))
            text = "\n".join(p.extract_text() or "" for p in reader.pages)
        except ImportError:
            raise HTTPException(status_code=400,
                                detail="pypdf not installed; cannot parse PDF")
    else:
        text = raw.decode("utf-8", errors="replace")

    chunks = chunk_text(text, req.chunk_size, req.overlap)
    embeddings = embed(chunks)
    ids = [hashlib.md5(c.encode()).hexdigest() for c in chunks]
    metadatas = [{"source": url_str, "chunk_index": i} for i in range(len(chunks))]
    added = add_documents(req.collection, chunks, embeddings, metadatas, ids)
    return IngestResponse(collection=req.collection, chunks_added=added, source=url_str)
