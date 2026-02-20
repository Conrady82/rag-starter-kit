"""RAG Starter Kit — FastAPI application entry point."""
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes import ingest, query, collections

app = FastAPI(
    title="RAG Starter Kit",
    description=(
        "Production-ready Retrieval-Augmented Generation API. "
        "Ingest documents, query with LLM-powered streaming answers."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ingest.router,      tags=["Ingestion"])
app.include_router(query.router,       tags=["Query"])
app.include_router(collections.router, tags=["Collections"])


@app.get("/health", tags=["Health"])
def health():
    return {
        "status": "ok",
        "llm_provider": os.getenv("LLM_PROVIDER", "openai"),
        "version": "1.0.0",
    }
