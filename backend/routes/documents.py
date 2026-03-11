"""Document management API routes."""

import os
import tempfile

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database import get_db
from backend.models import Chunk, Document, StructuredData
from backend.services.chunker import chunk_document
from backend.services.fallback_store import delete_document as delete_fallback_document
from backend.services.fallback_store import get_document as get_fallback_document
from backend.services.fallback_store import list_documents as list_fallback_documents
from backend.services.fallback_store import save_document as save_fallback_document
from backend.services.ocr import ocr_service
from backend.services.thai_cleaner import clean_thai_text

router = APIRouter()

UPLOAD_DIR = os.path.join(tempfile.gettempdir(), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


def _build_structured_rows(filename: str, tables: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for i, table in enumerate(tables):
        headers = table.get("headers", [])
        for j, row in enumerate(table.get("rows", [])):
            row_dict = dict(zip(headers, row)) if headers else {"data": row}
            rows.append(
                {
                    "table_name": f"{filename}_table_{i}",
                    "headers": headers,
                    "row_data": row_dict,
                    "row_index": j,
                }
            )
    return rows


def _build_chunk_rows(chunk_results: list) -> list[dict]:
    return [
        {
            "chunk_index": cr.chunk_index,
            "chunk_text": cr.text,
            "summary": cr.summary,
            "token_count": cr.token_count,
            "embedding": cr.embedding,
            "metadata": {
                "start_char": cr.start_char,
                "end_char": cr.end_char,
            },
        }
        for cr in chunk_results
    ]


async def _persist_document_to_db(
    db: AsyncSession,
    *,
    filename: str,
    doc_type: str,
    source_url: str | None,
    cleaned_text: str,
    structured_rows: list[dict],
    chunk_rows: list[dict],
) -> dict:
    doc = Document(
        filename=filename,
        doc_type=doc_type,
        source_url=source_url,
        raw_text=cleaned_text,
        status="processing",
    )
    db.add(doc)
    await db.flush()

    for row in structured_rows:
        db.add(
            StructuredData(
                document_id=doc.id,
                table_name=row["table_name"],
                headers=row["headers"],
                row_data=row["row_data"],
                row_index=row["row_index"],
            )
        )

    for row in chunk_rows:
        db.add(
            Chunk(
                document_id=doc.id,
                chunk_index=row["chunk_index"],
                chunk_text=row["chunk_text"],
                summary=row.get("summary"),
                token_count=row.get("token_count"),
                embedding=row.get("embedding"),
                metadata_=row.get("metadata"),
            )
        )

    doc.status = "completed"
    await db.commit()
    await db.refresh(doc)

    return {
        "id": doc.id,
        "filename": doc.filename,
        "status": doc.status,
        "storage_backend": "database",
    }


def _persist_document_to_fallback(
    *,
    filename: str,
    doc_type: str,
    source_url: str | None,
    cleaned_text: str,
    structured_rows: list[dict],
    chunk_rows: list[dict],
) -> dict:
    doc = save_fallback_document(
        filename=filename,
        doc_type=doc_type,
        source_url=source_url,
        raw_text=cleaned_text,
        status="completed",
        error_message=None,
        chunks=chunk_rows,
        structured_data=structured_rows,
    )
    return {
        "id": doc["id"],
        "filename": doc["filename"],
        "status": doc["status"],
        "storage_backend": "fallback",
    }


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
):
    """Upload a PDF or image, run OCR -> clean -> chunk -> store pipeline."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in ("pdf", "png", "jpg", "jpeg", "webp", "tiff"):
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

    file_bytes = await file.read()
    filepath = os.path.join(UPLOAD_DIR, file.filename)
    with open(filepath, "wb") as temp_file:
        temp_file.write(file_bytes)

    try:
        if ext == "pdf":
            ocr_result = await ocr_service.extract_from_pdf(file_bytes)
        else:
            mime_map = {
                "png": "image/png",
                "jpg": "image/jpeg",
                "jpeg": "image/jpeg",
                "webp": "image/webp",
                "tiff": "image/tiff",
            }
            ocr_result = await ocr_service.extract_from_image(file_bytes, mime_map.get(ext, "image/png"))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"OCR failed: {exc}") from exc

    text_blocks = ocr_result.get("text_blocks", [])
    tables = ocr_result.get("tables", [])
    raw_text = "\n\n".join(text_blocks)
    cleaned_text = clean_thai_text(raw_text)
    chunk_results = await chunk_document(cleaned_text) if cleaned_text.strip() else []

    structured_rows = _build_structured_rows(file.filename, tables)
    chunk_rows = _build_chunk_rows(chunk_results)

    try:
        persisted = await _persist_document_to_db(
            db,
            filename=file.filename,
            doc_type=ext,
            source_url=None,
            cleaned_text=cleaned_text,
            structured_rows=structured_rows,
            chunk_rows=chunk_rows,
        )
    except Exception as exc:
        try:
            await db.rollback()
        except Exception:
            pass

        persisted = _persist_document_to_fallback(
            filename=file.filename,
            doc_type=ext,
            source_url=None,
            cleaned_text=cleaned_text,
            structured_rows=structured_rows,
            chunk_rows=chunk_rows,
        )
        persisted["warning"] = f"Primary database unavailable, stored in fallback mode: {exc}"

    return {
        "id": persisted["id"],
        "filename": persisted["filename"],
        "status": persisted["status"],
        "text_blocks": len(text_blocks),
        "tables_extracted": len(tables),
        "chunks_created": len(chunk_results),
        "storage_backend": persisted["storage_backend"],
        **({"warning": persisted["warning"]} if "warning" in persisted else {}),
    }


@router.get("")
async def list_documents(
    skip: int = 0,
    limit: int = 50,
    db: AsyncSession = Depends(get_db),
):
    """List all documents with chunk/table counts."""
    try:
        result = await db.execute(
            select(Document).order_by(Document.created_at.desc()).offset(skip).limit(limit)
        )
        docs = result.scalars().all()

        items = []
        for doc in docs:
            chunk_count = await db.execute(
                select(func.count(Chunk.id)).where(Chunk.document_id == doc.id)
            )
            table_count = await db.execute(
                select(func.count(StructuredData.id)).where(StructuredData.document_id == doc.id)
            )

            items.append(
                {
                    "id": doc.id,
                    "filename": doc.filename,
                    "source_url": doc.source_url,
                    "doc_type": doc.doc_type,
                    "status": doc.status,
                    "chunk_count": chunk_count.scalar() or 0,
                    "table_row_count": table_count.scalar() or 0,
                    "created_at": doc.created_at.isoformat() if doc.created_at else None,
                    "storage_backend": "database",
                }
            )

        fallback_docs = list_fallback_documents()
        if not items and fallback_docs:
            return {
                "documents": fallback_docs[skip:skip + limit],
                "total": len(fallback_docs),
                "storage_backend": "fallback",
            }
        return {"documents": items, "total": len(items), "storage_backend": "database"}
    except SQLAlchemyError:
        fallback_docs = list_fallback_documents()
        return {
            "documents": fallback_docs[skip:skip + limit],
            "total": len(fallback_docs),
            "storage_backend": "fallback",
        }


@router.get("/{doc_id}")
async def get_document(doc_id: int, db: AsyncSession = Depends(get_db)):
    """Get document details with its chunks and tables."""
    try:
        result = await db.execute(select(Document).where(Document.id == doc_id))
        doc = result.scalar_one_or_none()
        if not doc:
            fallback_doc = get_fallback_document(doc_id)
            if fallback_doc:
                return fallback_doc
            raise HTTPException(status_code=404, detail="Document not found")

        chunks_result = await db.execute(
            select(Chunk).where(Chunk.document_id == doc_id).order_by(Chunk.chunk_index)
        )
        chunks = chunks_result.scalars().all()

        structured_result = await db.execute(
            select(StructuredData).where(StructuredData.document_id == doc_id).order_by(StructuredData.row_index)
        )
        structured = structured_result.scalars().all()

        return {
            "id": doc.id,
            "filename": doc.filename,
            "source_url": doc.source_url,
            "doc_type": doc.doc_type,
            "status": doc.status,
            "raw_text": doc.raw_text,
            "error_message": doc.error_message,
            "created_at": doc.created_at.isoformat() if doc.created_at else None,
            "storage_backend": "database",
            "chunks": [
                {
                    "id": c.id,
                    "chunk_index": c.chunk_index,
                    "chunk_text": c.chunk_text,
                    "summary": c.summary,
                    "token_count": c.token_count,
                    "metadata": c.metadata_,
                }
                for c in chunks
            ],
            "structured_data": [
                {
                    "id": s.id,
                    "table_name": s.table_name,
                    "headers": s.headers,
                    "row_data": s.row_data,
                    "row_index": s.row_index,
                }
                for s in structured
            ],
        }
    except SQLAlchemyError:
        doc = get_fallback_document(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")
        return doc


@router.delete("/{doc_id}")
async def delete_document(doc_id: int, db: AsyncSession = Depends(get_db)):
    """Delete a document and all associated data."""
    try:
        result = await db.execute(select(Document).where(Document.id == doc_id))
        doc = result.scalar_one_or_none()
        if not doc:
            deleted = delete_fallback_document(doc_id)
            if deleted:
                return {"status": "deleted", "id": doc_id, "storage_backend": "fallback"}
            raise HTTPException(status_code=404, detail="Document not found")

        await db.delete(doc)
        await db.commit()
        return {"status": "deleted", "id": doc_id, "storage_backend": "database"}
    except SQLAlchemyError:
        deleted = delete_fallback_document(doc_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Document not found")
        return {"status": "deleted", "id": doc_id, "storage_backend": "fallback"}
