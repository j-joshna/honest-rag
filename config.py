"""Application configuration for the Honest RAG API."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Runtime settings and constants used across the application."""

    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    embedding_model_name: str = "all-MiniLM-L6-v2"
    collection_name: str = "honest_rag_chunks"
    chunk_size_tokens: int = 500
    chunk_overlap_tokens: int = 50
    top_k: int = 5
    confidence_threshold: float = 0.15
    host: str = "0.0.0.0"
    port: int = 8000


settings = Settings()
CONFIDENCE_THRESHOLD = settings.confidence_threshold