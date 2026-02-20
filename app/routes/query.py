"""Query route — retrieves relevant chunks and streams an LLM answer."""
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional

from app.services.embedder import embed
from app.services.retriever import similarity_search, get_or_create_collection
from app.services.llm import stream_answer

router = APIRouter()


class QueryRequest(BaseModel):
    question: str
    collection: str = "default"
    top_k: int = 5
    stream: bool = True


@router.post("/query")
def query(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=422, detail="question must not be empty")

    # Check collection has documents
    collection = get_or_create_collection(req.collection)
    if collection.count() == 0:
        raise HTTPException(
            status_code=404,
            detail=f"Collection '{req.collection}' is empty. Ingest documents first.",
        )

    # Embed the query
    [query_embedding] = embed([req.question])

    # Retrieve top-k chunks
    chunks = similarity_search(req.collection, query_embedding, top_k=req.top_k)

    if not chunks:
        raise HTTPException(status_code=404, detail="No relevant documents found.")

    if req.stream:
        def event_stream():
            for token in stream_answer(req.question, chunks):
                yield f"data: {token}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    # Non-streaming: collect full response
    answer = "".join(stream_answer(req.question, chunks))
    return {
        "question": req.question,
        "answer": answer,
        "sources": [{"text": c["text"][:200], "score": c["score"],
                     "metadata": c["metadata"]} for c in chunks],
    }
