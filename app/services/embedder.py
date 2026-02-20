"""Embedding service — OpenAI ada-002 with sentence-transformers fallback."""
import os
from typing import List

PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()


def embed(texts: List[str]) -> List[List[float]]:
    if PROVIDER == "openai":
        return _openai_embed(texts)
    return _local_embed(texts)


def _openai_embed(texts: List[str]) -> List[List[float]]:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    response = client.embeddings.create(model="text-embedding-ada-002", input=texts)
    return [item.embedding for item in response.data]


def _local_embed(texts: List[str]) -> List[List[float]]:
    """Fallback: all-MiniLM-L6-v2 via sentence-transformers (no API key needed)."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return model.encode(texts, convert_to_numpy=True).tolist()
