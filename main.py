"""FastAPI entrypoint for the Honest RAG Hour 1 API."""

from __future__ import annotations

import logging
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
import google.genai as genai
from pydantic import BaseModel, Field
import uvicorn

from config import settings
from ingestion import (
    PDFProcessingError,
    create_chroma_collection,
    create_embedding_model,
    ingest_pdf,
)
from retrieval import query_chunks

app = FastAPI(title="Honest RAG API", version="0.1.0")
logger = logging.getLogger(__name__)

# Create shared singletons once at module import.
embedding_model = create_embedding_model()
collection = create_chroma_collection()
gemini_client = (
    genai.Client(api_key=settings.gemini_api_key) if settings.gemini_api_key else None
)


class QueryRequest(BaseModel):
    """Request body for retrieval-only question answering."""

    question: str = Field(..., description="User question to retrieve supporting chunks.")


def _build_grounded_prompt(question: str, chunks: List[dict]) -> str:
    """Build a grounded Gemini prompt from retrieved chunks."""
    chunk_context = "\n\n".join(
        f"[Chunk {index + 1} | Source: {chunk.get('source', 'unknown')}]\n{chunk.get('text', '')}"
        for index, chunk in enumerate(chunks)
    )
    return (
        "Answer the following question ONLY using these chunks. "
        "If the chunks don't contain the answer, respond with: "
        "'I don't have enough information to answer this.'\n\n"
        f"Question: {question}\n\n"
        f"Chunks:\n{chunk_context}"
    )


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)) -> dict:
    """Upload a PDF file, chunk it, embed chunks, and store in ChromaDB."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename in upload.")

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        result = ingest_pdf(
            pdf_bytes=content,
            source_name=file.filename,
            collection=collection,
            embedding_model=embedding_model,
        )
    except PDFProcessingError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Upload processing failed.")
        raise HTTPException(
            status_code=500, detail=f"Failed to process PDF upload: {exc}"
        ) from exc

    return {
        "message": "PDF ingested successfully.",
        "source": result["source"],
        "chunks_ingested": result["chunks_ingested"],
    }


@app.post("/query")
async def query(request: QueryRequest) -> dict:
    """Retrieve top matching chunks and confidence scores for a question."""
    try:
        return query_chunks(
            question=request.question,
            collection=collection,
            embedding_model=embedding_model,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Query processing failed.")
        raise HTTPException(
            status_code=500, detail=f"Failed to retrieve chunks: {exc}"
        ) from exc


@app.get("/debug")
async def debug_collection() -> dict:
    """Return in-memory collection diagnostics for troubleshooting."""
    current_collection = collection
    current_model = embedding_model
    return {
        "collection_name": settings.collection_name,
        "document_count": current_collection.count(),
        "collection_instance_id": id(current_collection),
        "embedding_model_instance_id": id(current_model),
        "embedding_model_name": settings.embedding_model_name,
    }


@app.post("/query-with-answer")
async def query_with_answer(request: QueryRequest) -> dict:
    """Run retrieval, apply confidence refusal, and optionally call Gemini."""
    try:
        retrieval_result = query_chunks(
            question=request.question,
            collection=collection,
            embedding_model=embedding_model,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Query-with-answer retrieval failed.")
        return {
            "question": request.question,
            "answer": "I don't have enough information to answer this.",
            "confidence": 0.0,
            "sources": [],
            "refused": True,
            "error": f"Retrieval failed: {exc}",
        }

    chunks = retrieval_result.get("chunks", [])
    confidence = float(retrieval_result.get("mean_confidence", 0.0))
    sources = sorted({chunk.get("source", "unknown") for chunk in chunks})

    if confidence < settings.confidence_threshold:
        return {
            "question": request.question,
            "answer": "I don't have enough information to answer this.",
            "confidence": confidence,
            "sources": sources,
            "refused": True,
        }

    if gemini_client is None:
        return {
            "question": request.question,
            "answer": "I don't have enough information to answer this.",
            "confidence": confidence,
            "sources": sources,
            "refused": True,
            "error": "GEMINI_API_KEY is not configured.",
        }

    prompt = _build_grounded_prompt(request.question, chunks)
    try:
        logger.info(
            "Calling Gemini with model=gemini-2.0-flash, prompt_len=%d, confidence=%.4f, sources=%s",
            len(prompt),
            confidence,
            sources,
        )
        response = gemini_client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt,
        )
        answer = (response.text or "").strip() or "I don't have enough information to answer this."
        logger.info("Gemini success, answer_len=%d", len(answer))
    except Exception as exc:
        logger.exception("Gemini API call failed")
        return {
            "question": request.question,
            "answer": "I don't have enough information to answer this.",
            "confidence": confidence,
            "sources": sources,
            "refused": True,
            "error": str(exc),
        }

    return {
        "question": request.question,
        "answer": answer,
        "confidence": confidence,
        "sources": sources,
        "refused": False,
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host=settings.host, port=settings.port, reload=False)
