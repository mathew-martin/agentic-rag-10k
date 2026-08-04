import os
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"
COLLECTION_NAME = "tenk_filings"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=EMBEDDING_MODEL
)

_collection = None


def _get_collection():
    global _collection
    if _collection is None:
        chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = chroma_client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=embedding_fn,
        )
    return _collection


def search_pdfs(query: str, k: int = 5, ticker: str = None, fiscal_year: int = None) -> str:
    collection = _get_collection()

    where = {}
    if ticker and fiscal_year:
        where = {"$and": [{"ticker": ticker}, {"fiscal_year": fiscal_year}]}
    elif ticker:
        where = {"ticker": ticker}
    elif fiscal_year:
        where = {"fiscal_year": fiscal_year}

    results = collection.query(
        query_texts=[query],
        n_results=k,
        where=where if where else None,
        include=["documents", "metadatas", "distances"],
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    if not documents:
        return "No relevant passages found."

    passages = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        relevance = round((1 - dist) * 100, 1)
        passages.append(
            f"[Source: {meta['source']} | Relevance: {relevance}%]\n{doc}"
        )

    return "\n\n---\n\n".join(passages)


if __name__ == "__main__":
    test_queries = [
        ("Apple supply chain risk factors", None, None),
        ("YouTube advertising revenue", "GOOGL", None),
        ("Microsoft segment definitions Intelligent Cloud", "MSFT", 2025),
    ]
    for query, ticker, year in test_queries:
        print(f"\nQ: {query}")
        print(search_pdfs(query, k=3, ticker=ticker, fiscal_year=year))
        print("=" * 60)