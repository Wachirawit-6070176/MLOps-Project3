"""Chunk visualization API routes."""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database import get_db
from backend.models import Document, Chunk
from backend.services.fallback_store import get_document as get_fallback_document

router = APIRouter()


@router.get("/{doc_id}")
async def get_chunks_for_visualization(
    doc_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Get chunks with full metadata for the Chunk Visualizer UI.

    Returns chunk text, summary, token count, position info, and
    inter-chunk similarity for boundary visualization.
    """
    try:
        doc_result = await db.execute(select(Document).where(Document.id == doc_id))
        doc = doc_result.scalar_one_or_none()
        if not doc:
            fallback_doc = get_fallback_document(doc_id)
            if not fallback_doc:
                raise HTTPException(status_code=404, detail="Document not found")
            chunk_data = _serialize_chunk_dicts(fallback_doc.get("chunks", []))
            return {
                "document_id": fallback_doc["id"],
                "filename": fallback_doc["filename"],
                "total_chunks": len(chunk_data),
                "chunks": chunk_data,
                "storage_backend": "fallback",
            }

        chunks_result = await db.execute(
            select(Chunk).where(Chunk.document_id == doc_id).order_by(Chunk.chunk_index)
        )
        chunks = chunks_result.scalars().all()

        chunk_data = _serialize_chunks(chunks)
        return {
            "document_id": doc.id,
            "filename": doc.filename,
            "total_chunks": len(chunks),
            "chunks": chunk_data,
            "storage_backend": "database",
        }
    except SQLAlchemyError:
        doc = get_fallback_document(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")

        chunk_data = _serialize_chunk_dicts(doc.get("chunks", []))
        return {
            "document_id": doc["id"],
            "filename": doc["filename"],
            "total_chunks": len(chunk_data),
            "chunks": chunk_data,
            "storage_backend": "fallback",
        }


def _serialize_chunks(chunks):
    import numpy as np

    chunk_data = []
    for i, chunk in enumerate(chunks):
        similarity_to_next = None
        similarity_to_prev = None

        if chunk.embedding is not None and i < len(chunks) - 1 and chunks[i + 1].embedding is not None:
            a = np.array(chunk.embedding)
            b = np.array(chunks[i + 1].embedding)
            similarity_to_next = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))

        if chunk.embedding is not None and i > 0 and chunks[i - 1].embedding is not None:
            a = np.array(chunk.embedding)
            b = np.array(chunks[i - 1].embedding)
            similarity_to_prev = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))

        chunk_data.append(
            {
                "id": chunk.id,
                "chunk_index": chunk.chunk_index,
                "chunk_text": chunk.chunk_text,
                "summary": chunk.summary,
                "token_count": chunk.token_count,
                "metadata": chunk.metadata_,
                "similarity_to_next": similarity_to_next,
                "similarity_to_prev": similarity_to_prev,
            }
        )
    return chunk_data


def _serialize_chunk_dicts(chunks):
    class FallbackChunk:
        def __init__(self, raw):
            self.id = raw["id"]
            self.chunk_index = raw["chunk_index"]
            self.chunk_text = raw["chunk_text"]
            self.summary = raw.get("summary")
            self.token_count = raw.get("token_count")
            self.metadata_ = raw.get("metadata")
            self.embedding = raw.get("embedding")

    return _serialize_chunks([FallbackChunk(chunk) for chunk in chunks])
