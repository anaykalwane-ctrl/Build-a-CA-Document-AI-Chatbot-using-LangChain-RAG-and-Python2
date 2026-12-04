"""PDF ingestion script to chunk and index CA documents into ChromaDB."""

import argparse
import sys
import time
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from vector_store import DOCUMENT_FOLDER, get_vectorstore

BATCH_SIZE = 50       # Safely below the 100 requests/minute free-tier cap
SLEEP_SECONDS = 65    # Reset the 1-minute quota window between batches


def load_pdf_documents(document_folder: Path):
    """Recursively load PDFs from document_folder with source and 1-based page metadata."""
    all_documents = []
    for pdf_file in sorted(document_folder.rglob("*.pdf")):
        try:
            loader = PyPDFLoader(str(pdf_file))
            pages = loader.load()
        except Exception as exc:
            print(f"Warning: Failed to load '{pdf_file}': {exc}")
            continue

        for page in pages:
            page.metadata["source"] = pdf_file.name
            page.metadata["category"] = pdf_file.parent.name
            page.metadata["page"] = page.metadata.get("page", 0) + 1

        all_documents.extend(pages)
    return all_documents


def ingest(dry_run: bool = False, reset: bool = False) -> None:
    """Load, chunk, and store PDF documents into ChromaDB."""
    if not DOCUMENT_FOLDER.exists():
        print(f"Document folder '{DOCUMENT_FOLDER}' does not exist.")
        sys.exit(1)

    all_documents = load_pdf_documents(DOCUMENT_FOLDER)
    print("Documents loaded:", len(all_documents))

    if not all_documents:
        print(f"No PDFs found in '{DOCUMENT_FOLDER}'. Add PDF files and run again.")
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(all_documents)
    print("Total chunks:", len(chunks))

    if dry_run:
        print("Dry run complete; skipping vector database writes.")
        return

    vectorstore = get_vectorstore()
    if reset:
        existing = vectorstore.get(include=[])["ids"]
        if existing:
            vectorstore.delete(ids=existing)
            print(f"Cleared {len(existing)} existing chunks from vector database.")

    existing_ids = set(vectorstore.get(include=[]).get("ids", []))
    pending = [
        (f"chunk_{i}", chunk)
        for i, chunk in enumerate(chunks)
        if f"chunk_{i}" not in existing_ids
    ]

    if not pending:
        print("All chunks are already stored in ChromaDB!")
        return

    print(
        f"Skipping {len(chunks) - len(pending)} already-indexed chunks; "
        f"storing {len(pending)} remaining chunks..."
    )

    total_batches = (len(pending) + BATCH_SIZE - 1) // BATCH_SIZE

    for batch_num, start in enumerate(range(0, len(pending), BATCH_SIZE), start=1):
        batch_items = pending[start : start + BATCH_SIZE]
        batch_ids = [item[0] for item in batch_items]
        batch_docs = [item[1] for item in batch_items]

        while True:
            try:
                vectorstore.add_documents(documents=batch_docs, ids=batch_ids)
                print(
                    f"[{batch_num}/{total_batches}] Stored chunks "
                    f"{start + 1} to {start + len(batch_docs)}"
                )
                break
            except Exception as exc:
                if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                    print("Rate limit hit. Waiting 65 seconds before retrying batch...")
                    time.sleep(SLEEP_SECONDS)
                else:
                    raise

        if batch_num < total_batches:
            time.sleep(SLEEP_SECONDS)

    print("All documents successfully stored in ChromaDB!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest PDFs into ChromaDB.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load and split PDFs without calling embeddings or writing to ChromaDB.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear existing chunks in ChromaDB before ingesting.",
    )
    args = parser.parse_args()
    ingest(dry_run=args.dry_run, reset=args.reset)
