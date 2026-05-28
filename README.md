# Honest RAG

Semantic retrieval with confidence thresholds that refuses to hallucinate.

## Features

- PDF ingestion with chunking and embedding storage in ChromaDB
- Retrieval-first pipeline with similarity scoring and mean confidence
- Refusal logic: low-confidence queries do not trigger generation
- Grounded answers from Gemini only when confidence is high enough
- FastAPI endpoints for upload, retrieval, debug, and answer generation

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Add your API key in `.env`:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```
3. Start the API:
   ```bash
   python main.py
   ```

## Example curl commands

Upload a PDF:

```bash
curl -X POST http://127.0.0.1:8000/upload -F "file=@test.pdf"
```

Retrieve chunks only:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d "{\"question\":\"What is this document about?\"}"
```

Retrieve + answer with refusal guard:

```bash
curl -X POST http://127.0.0.1:8000/query-with-answer \
  -H "Content-Type: application/json" \
  -d "{\"question\":\"What is this document about?\"}"
```

## What makes it special

Most demo RAG systems always answer. Honest RAG evaluates retrieval confidence first, refuses when evidence is weak, and only generates when the context is strong enough to trust.
