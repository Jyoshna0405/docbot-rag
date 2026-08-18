"""
Ingestion pipeline (Step A of RAG — done once, or whenever source docs change).

Flow:
    file (pdf/txt) -> raw text -> chunks -> embeddings -> stored in ChromaDB

Run directly:
    python ingest.py ../sample_docs
"""
import os
import sys
import uuid

import chromadb
from pypdf import PdfReader

import config
from chunking import chunk_text


def load_text_from_file(filepath: str) -> str:
    """Extracts raw text from a .pdf or .txt file."""
    if filepath.lower().endswith(".pdf"):
        reader = PdfReader(filepath)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


def get_chroma_collection():
    client = chromadb.PersistentClient(path=config.CHROMA_DB_PATH)
    return client.get_or_create_collection(name=config.COLLECTION_NAME)


def embed_texts(azure_client, texts: list[str]) -> list[list[float]]:
    """
    Calls Azure OpenAI's embedding deployment for a batch of chunks.
    Batching (instead of one call per chunk) is faster and cheaper.
    """
    response = azure_client.embeddings.create(
        model=config.AZURE_EMBEDDING_DEPLOYMENT,
        input=texts,
    )
    return [item.embedding for item in response.data]


def ingest_directory(dir_path: str):
    azure_client = config.get_azure_client()
    collection = get_chroma_collection()

    files = [
        os.path.join(dir_path, f)
        for f in os.listdir(dir_path)
        if f.lower().endswith((".pdf", ".txt", ".md"))
    ]
    if not files:
        print(f"No .pdf/.txt/.md files found in {dir_path}")
        return

    total_chunks = 0
    for filepath in files:
        filename = os.path.basename(filepath)
        print(f"Reading {filename}...")
        raw_text = load_text_from_file(filepath)
        if not raw_text.strip():
            print(f"  Skipped (no extractable text): {filename}")
            continue

        chunks = chunk_text(raw_text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        print(f"  Split into {len(chunks)} chunks")

        embeddings = embed_texts(azure_client, chunks)

        ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = [{"source": filename, "chunk_index": i} for i in range(len(chunks))]

        collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        total_chunks += len(chunks)

    print(f"\nDone. Ingested {total_chunks} chunks from {len(files)} file(s) into "
          f"'{config.COLLECTION_NAME}' at {config.CHROMA_DB_PATH}")


if __name__ == "__main__":
    target_dir = sys.argv[1] if len(sys.argv) > 1 else "../sample_docs"
    ingest_directory(target_dir)
