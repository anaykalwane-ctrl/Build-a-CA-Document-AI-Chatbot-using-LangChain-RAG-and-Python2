"""Shared ChromaDB and Gemini embedding configuration."""

import os
import sys
import types
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
DOCUMENT_FOLDER = BASE_DIR / "document"
VECTOR_FOLDER = BASE_DIR / "vector_db"
COLLECTION_NAME = "ca_knowledge"
EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def load_environment() -> None:
    """Load environment variables from the project .env file and validate API key."""
    load_dotenv(BASE_DIR / ".env")
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError(
            "GOOGLE_API_KEY is missing. Set it in the .env file before running."
        )


def _ensure_chromadb_importable() -> None:
    """Stub optional OpenTelemetry gRPC exporter if native cygrpc DLL is blocked."""
    module_name = "opentelemetry.exporter.otlp.proto.grpc.trace_exporter"
    if module_name in sys.modules:
        return
    try:
        __import__(module_name)
    except (ImportError, OSError):
        stub = types.ModuleType(module_name)
        stub.OTLPSpanExporter = None
        sys.modules[module_name] = stub


def get_vectorstore():
    """Return a Chroma vector store instance backed by Gemini embeddings."""
    load_environment()
    _ensure_chromadb_importable()

    from langchain_chroma import Chroma
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(VECTOR_FOLDER),
    )
