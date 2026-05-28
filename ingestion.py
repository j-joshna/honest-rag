"""PDF ingestion and embedding pipeline for Honest RAG."""

from __future__ import annotations

from io import BytesIO
from typing import List
from uuid import uuid4

import chromadb
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer

from config import settings


class PDFProcessingError(Exception):
    """Raised when uploaded PDF content cannot be processed safely."""


def create_embedding_model() -> SentenceTransformer:
    """Create and return the sentence-transformers embedding model."""
    return SentenceTransformer(settings.embedding_model_name)


def create_chroma_collection() -> chromadb.Collection:
    """Create an in-memory ChromaDB collection for document chunks."""
    client = chromadb.Client()
    return client.get_or_create_collection(name=settings.collection_name)


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Extract text from a PDF byte stream.

    Raises:
        PDFProcessingError: If the PDF is empty, unreadable, or has no text.
    """
    if not pdf_bytes:
        raise PDFProcessingError("Uploaded file is empty.")

    try:
        reader = PdfReader(BytesIO(pdf_bytes))
    except Exception as exc:
        raise PDFProcessingError("Invalid or unreadable PDF file.") from exc

    if not reader.pages:
        raise PDFProcessingError("PDF contains no pages.")

    text_parts: List[str] = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        if page_text.strip():
            text_parts.append(page_text.strip())

    full_text = "\n".join(text_parts).strip()
    if not full_text:
        raise PDFProcessingError("PDF contains no extractable text.")

    return full_text


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """Split text into overlapping token-like chunks."""
    tokens = text.split()
    if not tokens:
        return []

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be less than chunk_size.")

    step = chunk_size - chunk_overlap
    chunks: List[str] = []

    for start in range(0, len(tokens), step):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]
        if not chunk_tokens:
            continue
        chunks.append(" ".join(chunk_tokens))
        if end >= len(tokens):
            break

    return chunks


def ingest_pdf(
    pdf_bytes: bytes,
    source_name: str,
    collection: chromadb.Collection,
    embedding_model: SentenceTransformer,
) -> dict:
    """Extract, chunk, embed, and store PDF content in ChromaDB."""
    text = extract_text_from_pdf(pdf_bytes)
    chunks = chunk_text(
        text=text,
        chunk_size=settings.chunk_size_tokens,
        chunk_overlap=settings.chunk_overlap_tokens,
    )

    if not chunks:
        raise PDFProcessingError("No chunks could be created from this PDF.")

    embeddings = embedding_model.encode(chunks, convert_to_numpy=True).tolist()
    chunk_ids = [str(uuid4()) for _ in chunks]
    metadatas = [
        {"source": source_name, "chunk_index": index}
        for index, _ in enumerate(chunks)
    ]

    collection.add(
        ids=chunk_ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return {
        "source": source_name,
        "chunks_ingested": len(chunks),
    }