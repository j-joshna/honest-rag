"""Retrieval logic with confidence scoring for Honest RAG."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

import chromadb

from config import settings


def query_chunks(
    question: str,
    collection: chromadb.Collection,
    embedding_model: Any,
) -> Dict[str, Any]:
    """Retrieve top chunks and confidence scores for a user question."""
    normalized_question = question.strip()
    if not normalized_question:
        raise ValueError("Question must not be empty.")

    # Support both transformer models (`encode`) and vectorizers (`transform`).
    if hasattr(embedding_model, "encode"):
        query_embedding = embedding_model.encode(
            [normalized_question], convert_to_numpy=True
        )[0]
    elif hasattr(embedding_model, "transform"):
        query_embedding = embedding_model.transform([normalized_question]).toarray()[0]
    else:
        raise ValueError("Embedding model must implement `encode` or `transform`.")

    # Get all documents from collection
    all_results = collection.get(
        include=["documents", "metadatas", "embeddings"]
    )

    if not all_results or not all_results["documents"]:
        return {"chunks": [], "mean_confidence": 0.0}

    documents = all_results["documents"]
    metadatas = all_results["metadatas"]
    embeddings = np.array(all_results["embeddings"])

    # Compute cosine similarities
    similarities = cosine_similarity([query_embedding], embeddings)[0]

    # Sort by similarity and get top-k
    top_k_indices = np.argsort(similarities)[::-1][:settings.top_k]

    chunks: List[Dict[str, Any]] = []
    top_similarities: List[float] = []

    for idx in top_k_indices:
        similarity = float(similarities[idx])
        top_similarities.append(similarity)
        chunks.append(
            {
                "text": documents[idx],
                "source": (metadatas[idx] or {}).get("source", "unknown"),
                "similarity_score": round(similarity, 4),
            }
        )

    mean_confidence = (
        round(sum(top_similarities) / len(top_similarities), 4)
        if top_similarities
        else 0.0
    )

    return {"chunks": chunks, "mean_confidence": mean_confidence}