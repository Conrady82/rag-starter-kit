"""Collection management routes."""
from fastapi import APIRouter, HTTPException
from app.services.retriever import delete_collection, get_or_create_collection

router = APIRouter()


@router.delete("/collection/{name}")
def remove_collection(name: str):
    ok = delete_collection(name)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Collection '{name}' not found.")
    return {"deleted": name}


@router.get("/collection/{name}/stats")
def collection_stats(name: str):
    col = get_or_create_collection(name)
    return {"collection": name, "document_count": col.count()}
