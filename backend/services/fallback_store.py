"""Lightweight JSON document store for serverless fallback mode."""

from __future__ import annotations

import json
import tempfile
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional

STORE_PATH = Path(tempfile.gettempdir()) / "financial_agent_store.json"
STORE_LOCK = Lock()


def _utcnow() -> str:
    return datetime.utcnow().isoformat()


def _default_store() -> Dict[str, Any]:
    return {
        "next_document_id": 1,
        "next_chunk_id": 1,
        "next_structured_id": 1,
        "documents": [],
    }


def _load_store() -> Dict[str, Any]:
    if not STORE_PATH.exists():
        return _default_store()

    try:
        return json.loads(STORE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return _default_store()


def _save_store(store: Dict[str, Any]) -> None:
    STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STORE_PATH.write_text(json.dumps(store, ensure_ascii=False, indent=2), encoding="utf-8")


def save_document(
    *,
    filename: str,
    doc_type: str,
    source_url: Optional[str],
    raw_text: str,
    status: str,
    error_message: Optional[str],
    chunks: List[Dict[str, Any]],
    structured_data: List[Dict[str, Any]],
) -> Dict[str, Any]:
    with STORE_LOCK:
        store = _load_store()
        created_at = _utcnow()
        document_id = store["next_document_id"]
        store["next_document_id"] += 1

        normalized_chunks = []
        for chunk in chunks:
            normalized_chunks.append(
                {
                    "id": store["next_chunk_id"],
                    "chunk_index": chunk["chunk_index"],
                    "chunk_text": chunk["chunk_text"],
                    "summary": chunk.get("summary"),
                    "token_count": chunk.get("token_count"),
                    "embedding": chunk.get("embedding"),
                    "metadata": chunk.get("metadata", {}),
                    "created_at": created_at,
                }
            )
            store["next_chunk_id"] += 1

        normalized_structured = []
        for row in structured_data:
            normalized_structured.append(
                {
                    "id": store["next_structured_id"],
                    "table_name": row.get("table_name"),
                    "headers": row.get("headers"),
                    "row_data": row.get("row_data"),
                    "row_index": row.get("row_index"),
                    "created_at": created_at,
                }
            )
            store["next_structured_id"] += 1

        document = {
            "id": document_id,
            "filename": filename,
            "source_url": source_url,
            "raw_text": raw_text,
            "doc_type": doc_type,
            "status": status,
            "error_message": error_message,
            "created_at": created_at,
            "updated_at": created_at,
            "chunks": normalized_chunks,
            "structured_data": normalized_structured,
        }
        store["documents"].append(document)
        _save_store(store)
        return deepcopy(document)


def list_documents() -> List[Dict[str, Any]]:
    with STORE_LOCK:
        store = _load_store()

    documents = []
    for doc in store["documents"]:
        documents.append(
            {
                "id": doc["id"],
                "filename": doc["filename"],
                "source_url": doc.get("source_url"),
                "doc_type": doc.get("doc_type"),
                "status": doc.get("status"),
                "chunk_count": len(doc.get("chunks", [])),
                "table_row_count": len(doc.get("structured_data", [])),
                "created_at": doc.get("created_at"),
                "storage_backend": "fallback",
            }
        )
    documents.sort(key=lambda item: item.get("created_at") or "", reverse=True)
    return documents


def get_document(document_id: int) -> Optional[Dict[str, Any]]:
    with STORE_LOCK:
        store = _load_store()

    for doc in store["documents"]:
        if doc["id"] == document_id:
            result = deepcopy(doc)
            result["storage_backend"] = "fallback"
            return result
    return None


def delete_document(document_id: int) -> bool:
    with STORE_LOCK:
        store = _load_store()
        before = len(store["documents"])
        store["documents"] = [doc for doc in store["documents"] if doc["id"] != document_id]
        deleted = len(store["documents"]) != before
        if deleted:
            _save_store(store)
        return deleted


def get_chunks_for_document(document_id: int) -> List[Dict[str, Any]]:
    doc = get_document(document_id)
    if not doc:
        return []
    return deepcopy(doc.get("chunks", []))


def list_all_chunks() -> List[Dict[str, Any]]:
    with STORE_LOCK:
        store = _load_store()

    chunk_rows: List[Dict[str, Any]] = []
    for doc in store["documents"]:
        for chunk in doc.get("chunks", []):
            chunk_rows.append(
                {
                    "document_id": doc["id"],
                    "filename": doc["filename"],
                    "chunk_id": chunk["id"],
                    "chunk_index": chunk["chunk_index"],
                    "text": chunk["chunk_text"],
                    "summary": chunk.get("summary"),
                    "embedding": chunk.get("embedding"),
                    "metadata": chunk.get("metadata", {}),
                }
            )
    return chunk_rows
