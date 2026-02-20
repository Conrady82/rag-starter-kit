"""ChromaDB retriever — similarity search over ingested documents."""
import os
from typing import List, Dict, Any
import chromadb
from chromadb.config import Settings

_client: chromadb.Client | None = None

CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")


def _get_client() -> chromadb.Client:
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=CHROMA_PATH)
    return _client


def get_or_create_collection(name: str) -> chromadb.Collection:
    return _get_client().get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


def add_documents(
    collection_name: str,
    documents: List[str],
    embeddings: List[List[float]],
    metadatas: List[Dict[str, Any]] | None = None,
    ids: List[str] | None = None,
) -> int:
    collection = get_or_create_collection(collection_name)
    count = collection.count()
    doc_ids = ids or [f"doc_{count + i}" for i in range(len(documents))]
    metas = metadatas or [{"chunk": i} for i in range(len(documents))]
    collection.add(
        documents=documents,
        embeddings=embeddings,
        metadatas=metas,
        ids=doc_ids,
    )
    return len(documents)


def similarity_search(
    collection_name: str,
    query_embedding: List[float],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    collection = get_or_create_collection(collection_name)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, max(collection.count(), 1)),
        include=["documents", "metadatas", "distances"],
    )
    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({"text": doc, "metadata": meta, "score": 1 - dist})
    return chunks


def delete_collection(name: str) -> bool:
    try:
        _get_client().delete_collection(name)
        return True
    except Exception:
        return False
