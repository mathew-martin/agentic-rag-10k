# Agentic RAG — 10-K

A local agentic RAG system that answers questions about Apple (AAPL), Microsoft (MSFT), and Alphabet (GOOGL) using their 10-K filings and structured financial data for FY2023–2025.

## Architecture

```
User Question
     │
     ▼
FastAPI server (server.py | POST /api/chat)
     │
     ▼
Agent loop (agent/agent.py | tool-calling loop)
     │
     ├──▶ query_sql   ──▶ SQLite (financials.db)
     │
     └──▶ search_pdfs ──▶ ChromaDB vector store
     │
     ▼
Synthesized answer with source citations
```

Tool routing is implicit — the LLM reads the tool descriptions and decides at runtime which tool(s) to call and in what order. There's no hardcoded if/else routing logic: quantitative questions typically trigger `query_sql`, qualitative questions trigger `search_pdfs`, and multi-step questions can call both in sequence before synthesizing a final answer.

## Prerequisites

- Python 3.10+
- An OpenAI API key
- The `data/` directory must contain `financials.db` and the six 10-K PDFs

## Setup

1. Create and activate a virtual environment:
    ```bash
    python -m venv .venv
    source .venv/bin/activate
    ```

2. Install dependencies:
    ```
    pip install -r requirements.txt
    ```

3. Set your API key:

    - Copy .env.example to .env and fill in your API key:
    - cp .env.example .env

    Edit .env:
    OPENAI_API_KEY=your_api_key_here

4. Build the PDF index (one-time):
    ```
    python agent/indexer.py
    ```

    This extracts text from all six 10-K PDFs, splits it into ~1,400 chunks using a 1,500-character sliding window with 200-character overlap (snapped to the nearest newline to avoid cutting mid-sentence), embeds each chunk locally with `all-MiniLM-L6-v2`, and stores everything in a local ChromaDB vector store at `chroma_db/`.

## Running the System

Start the API server and the UI in two separate terminals (both with the venv active).

Terminal 1 — API server:
```
source .venv/bin/activate
uvicorn server:app --port 8000
```

Terminal 2 — Chat UI:
```
source .venv/bin/activate
python ui.py
```

Open ```http://localhost:7860``` in your browser to use the interactive chat interface.

API

The server exposes a REST endpoint at ```http://localhost:8000/api/chat.```

Request:
```
curl -s -X POST http://localhost:8000/api/chat \
-H "Content-Type: application/json" \
-d '{"question": "What was Apple total net revenue in fiscal year 2025?"}' \
| python3 -m json.tool
```

Response:
```
{
"answer": "Apple's total net revenue for fiscal year 2025 was $416.161 billion.",
"sources": ["SQL: What was Apple total net revenue in fiscal year 2025?"]
}
```

Health check:
```curl http://localhost:8000/health```

**Project Structure**

```
agentic-rag-10k/
  ├── agent/                                                                                                        
  │   ├── __init__.py
  │   ├── agent.py
  │   ├── indexer.py
  │   ├── pdf_tool.py
  │   └── sql_tool.py
  ├── data/
  │   ├── pdfs/
  │   │   ├── AAPL_FY2024_10-K.pdf
  │   │   ├── AAPL_FY2025_10-K.pdf
  │   │   ├── GOOGL_FY2024_10-K.pdf
  │   │   ├── GOOGL_FY2025_10-K.pdf
  │   │   ├── MSFT_FY2024_10-K.pdf
  │   │   └── MSFT_FY2025_10-K.pdf
  │   ├── financials.db
  │   └── manifest.json
  ├── scripts/
  ├── .env.example
  ├── README.md
  ├── requirements.txt
  ├── server.py
  └── ui.py
```

**Models Used:**

Agent reasoning + SQL generation: gpt-4o-mini
PDF embeddings: all-MiniLM-L6-v2 (local, via sentence-transformers)

**Notes:**

- The embedding model (all-MiniLM-L6-v2) downloads automatically (~90 MB) on first run of indexer.py or ui.py. An internet connection is required for this download only.
- All subsequent runs are fully local except for OpenAI API calls for LLM inference.
- The chroma_db/ directory is excluded from the repo. Run python agent/indexer.py to rebuild it.

## Design Notes

**Chunking.** PDFs are split with a sliding window rather than one chunk per page — a page-level split (~500 chunks) missed content that spans page boundaries, since a sentence cut off at the bottom of a page and continued on the next would land in two disconnected chunks. The 200-character overlap keeps boundary-spanning content inside at least one complete chunk. Cost: roughly 3x more chunks than page-level chunking, and proportionally more storage.

**Embeddings.** Chunks are embedded locally with `all-MiniLM-L6-v2` instead of a hosted embedding API. This avoids rate limits during bulk indexing, keeps indexing deterministic and fast (~2 minutes for all six filings), and removes an external dependency from the query hot path. Trade-off: a smaller embedding dimension (384) than larger hosted embedding models, which may cost some retrieval recall on subtler semantic queries.

**Vector store.** ChromaDB over FAISS — persists to disk with no server process, installs via pip, and has a simple Python API. FAISS is faster at large scale but requires more setup and manual index serialization; for ~1,400 chunks the performance difference is negligible.

**SQL retrieval.** The full SQLite schema (tables, columns, known companies, fiscal years, segments, regions) is generated dynamically from the live database and injected into the system prompt, so the LLM can write accurate queries without a hardcoded schema description going stale. A one-shot retry appends the SQL error back to the LLM so it can self-correct before giving up.

## Future Improvements

- **Reranking** — add a cross-encoder reranker between retrieval and synthesis to improve passage relevance for complex multi-step questions.
- **Structured PDF extraction** — a dedicated table parser for financial statements (income statement, segment tables) would produce cleaner structured data than raw text chunking.
- **Streaming responses** — SSE in the FastAPI server and Gradio UI so answers render token by token instead of appearing all at once.
- **Evaluation harness** — a scoring script (numeric fuzzy-match, entity match, LLM-as-judge) to catch regressions during development.
- **Conversation memory** — maintain history across turns so the agent can handle natural follow-up questions.
- **Caching** — cache SQL and retrieval results for repeated or near-identical questions to cut latency and API cost.
