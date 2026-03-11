"""Hybrid RAG engine: Vector Search + Text-to-SQL."""

import json
import time
import numpy as np
from openai import AsyncOpenAI
from typing import List, Dict, Any, Optional
from sqlalchemy import text as sql_text, select
from sqlalchemy.ext.asyncio import AsyncSession
from backend.config import get_settings
from backend.services.embedding import get_embedding
from backend.services.fallback_store import list_all_chunks
from backend.services.mlflow_utils import start_run, log_metric, log_param, log_text
from backend.models import Chunk, Document

settings = get_settings()


async def vector_search(
    query: str,
    session: AsyncSession,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Search chunks by semantic similarity using pgvector cosine distance."""
    query_embedding = await get_embedding(query)

    try:
        stmt = (
            select(Chunk, Document.filename, Chunk.embedding.cosine_distance(query_embedding).label("distance"))
            .join(Document, Document.id == Chunk.document_id)
            .where(Chunk.embedding.is_not(None))
            .order_by(Chunk.embedding.cosine_distance(query_embedding))
            .limit(top_k)
        )
        result = await session.execute(stmt)
        rows = result.all()

        return [
            {
                "chunk_id": chunk.id,
                "text": chunk.chunk_text,
                "summary": chunk.summary,
                "chunk_index": chunk.chunk_index,
                "document_id": chunk.document_id,
                "filename": filename,
                "similarity": 1.0 - float(distance),
            }
            for chunk, filename, distance in rows
        ]
    except Exception:
        fallback_chunks = []
        query_vec = np.array(query_embedding)
        query_norm = np.linalg.norm(query_vec) + 1e-10

        for chunk in list_all_chunks():
            embedding = chunk.get("embedding")
            if not embedding:
                continue

            chunk_vec = np.array(embedding)
            similarity = float(np.dot(query_vec, chunk_vec) / (query_norm * (np.linalg.norm(chunk_vec) + 1e-10)))
            fallback_chunks.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                    "summary": chunk.get("summary"),
                    "chunk_index": chunk["chunk_index"],
                    "document_id": chunk["document_id"],
                    "filename": chunk["filename"],
                    "similarity": similarity,
                }
            )

        fallback_chunks.sort(key=lambda item: item["similarity"], reverse=True)
        return fallback_chunks[:top_k]


async def generate_sql_from_query(question: str, session: AsyncSession) -> str:
    """Use LLM to generate SQL from a natural language question.

    The SQL targets the structured_data table which stores table data in JSONB.
    """
    # Get sample schema info
    sample_result = await session.execute(
        sql_text("""
            SELECT table_name, headers::text
            FROM structured_data
            LIMIT 10
        """)
    )
    tables_info = sample_result.fetchall()

    schema_desc = "Available tables in structured_data:\n"
    for row in tables_info:
        schema_desc += f"- table_name: '{row[0]}', columns: {row[1]}\n"

    if not tables_info:
        schema_desc += "(No structured data tables available yet)\n"

    prompt = (
        "You are a SQL expert. Generate a PostgreSQL query to answer the user's question.\n"
        "The data is stored in a table called 'structured_data' with columns:\n"
        "- id (integer), document_id (integer), table_name (text), headers (jsonb), "
        "row_data (jsonb), row_index (integer)\n"
        "The row_data column contains JSONB with keys matching the headers.\n\n"
        f"{schema_desc}\n"
        f"Question: {question}\n\n"
        "Return ONLY the SQL query, no explanation. Use proper JSONB operators (->>, ->).\n"
        "SQL:"
    )

    try:
        start_time = time.time()
        client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
        
        with start_run(nested=True, run_name="generate_sql"):
            log_param("model", settings.OPENAI_MODEL)
            log_param("question", question)
            log_text(prompt, "prompt_text.txt")

            response = await client.chat.completions.create(
                model=settings.OPENAI_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=500
            )
            
            sql = response.choices[0].message.content.strip()

            # Clean up the SQL (remove markdown fences if present)
            if sql.startswith("```"):
                sql = sql.split("```")[1]
                if sql.startswith("sql"):
                    sql = sql[3:]
                sql = sql.strip()

            response_time = time.time() - start_time
            log_metric("response_time_sec", response_time)
            log_text(sql, "generated_sql.txt")

            return sql
    except Exception as e:
        print(f"⚠️ SQL generation failed: {e}")
        return ""


async def execute_text_to_sql(
    question: str,
    session: AsyncSession,
) -> Dict[str, Any]:
    """Generate and execute SQL from natural language question."""
    sql = await generate_sql_from_query(question, session)

    if not sql:
        return {"success": False, "error": "Could not generate SQL", "sql": "", "results": []}

    try:
        # Safety: only allow SELECT statements
        sql_upper = sql.upper().strip()
        if not sql_upper.startswith("SELECT"):
            return {"success": False, "error": "Only SELECT queries are allowed", "sql": sql, "results": []}

        result = await session.execute(sql_text(sql))
        rows = result.fetchall()
        columns = list(result.keys()) if result.keys() else []

        return {
            "success": True,
            "sql": sql,
            "columns": columns,
            "results": [dict(zip(columns, row)) for row in rows],
            "row_count": len(rows),
        }
    except Exception as e:
        return {"success": False, "error": str(e), "sql": sql, "results": []}
