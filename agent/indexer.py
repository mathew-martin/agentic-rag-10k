import os
import re
from pathlib import Path

import chromadb
import fitz  # PyMuPDF
from chromadb.utils import embedding_functions

PDF_DIR = Path(__file__).parent.parent / "data" / "pdfs"
CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"

COLLECTION_NAME = "tenk_filings"
BATCH_SIZE = 50
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

CHUNK_SIZE = 1500
OVERLAP = 200

COMPANY_MAP = {
    "AAPL": "Apple Inc.",
    "MSFT": "Microsoft Corporation",
    "GOOGL": "Alphabet Inc.",
}

embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=EMBEDDING_MODEL
)


def parse_filename(filename: str) -> tuple[str, int]:
    match = re.match(r"([A-Z]+)_FY(\d{4})_", filename)
    if not match:
        raise ValueError(f"Cannot parse filename: {filename}")
    return match.group(1), int(match.group(2))


def extract_chunks(pdf_path: Path) -> list[dict]:
    ticker, fiscal_year = parse_filename(pdf_path.name)
    company_name = COMPANY_MAP.get(ticker, ticker)

    doc = fitz.open(str(pdf_path))
    # Collect pages with their start positions in the full document string
    page_boundaries = []  # (start_char_position, page_number)
    full_text = ""
    
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text().strip()
        if not text:
            continue
        page_boundaries.append((len(full_text), page_num))
        full_text += text + "\n\n"

    doc.close()

    def page_at(pos: int) -> int:
        """Return the page number that contains character position pos."""
        page_num = 1
        for boundary_pos, pnum in page_boundaries:
            if boundary_pos <= pos:
                page_num = pnum
        return page_num

    # Sliding window over the full document text
    chunks = []
    chunk_idx = 0
    pos = 0

    while pos < len(full_text):
        end = pos + CHUNK_SIZE

        # Snap end to the nearest newline to avoid cutting mid-sentence
        if end < len(full_text):
            newline = full_text.rfind("\n", pos, end)
            if newline > pos:
                end = newline

        chunk_text = full_text[pos:end].strip()
        if not chunk_text:
            break

        start_page = page_at(pos)
        chunks.append({
            "id": f"{ticker}_FY{fiscal_year}_chunk_{chunk_idx:04d}",
            "text": chunk_text,
            "metadata": {
                "ticker": ticker,
                "company": company_name,
                "fiscal_year": fiscal_year,
                "page_number": start_page,
                "filename": pdf_path.name,
                "source": f"{company_name} FY{fiscal_year} 10-K, page ~{start_page}",
            },  
        })
        
        chunk_idx += 1
        pos += CHUNK_SIZE - OVERLAP  # advance by stride, keeping OVERLAP chars

    return chunks


def build_index() -> None:
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    try:
        collection = chroma_client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=embedding_fn,
        )
        existing_ids = set(collection.get(include=[])["ids"])
        print(f"Found existing index — {len(existing_ids)} chunks already stored. Resuming.")
    except Exception:
        collection = chroma_client.create_collection(
            name=COLLECTION_NAME,
            embedding_function=embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
        existing_ids = set()
        print("Created new collection.")

    all_chunks = []
    pdf_files = sorted(PDF_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found in {PDF_DIR}")

    print(f"Found {len(pdf_files)} PDFs — extracting text...")
    for pdf in pdf_files:
        chunks = extract_chunks(pdf)
        print(f"  {pdf.name}: {len(chunks)} chunks")
        all_chunks.extend(chunks)

    pending = [c for c in all_chunks if c["id"] not in existing_ids]
    print(f"\n{len(pending)} chunks to embed ({len(existing_ids)} already done)...")

    if not pending:
        print("Index is already complete.")
        return

    for i in range(0, len(pending), BATCH_SIZE):
        batch = pending[i : i + BATCH_SIZE]

        collection.upsert(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[c["metadata"] for c in batch],
        )

        end = min(i + BATCH_SIZE, len(pending))
        print(f"  [{end}/{len(pending)}] stored")

    print(f"\nDone. {collection.count()} chunks total in {CHROMA_DIR}")


if __name__ == "__main__":
    build_index()