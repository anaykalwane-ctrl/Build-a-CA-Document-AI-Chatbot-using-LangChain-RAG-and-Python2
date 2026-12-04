"""RAG query logic for the CA Document AI assistant."""

import os
from functools import lru_cache
from textwrap import dedent

from langchain_google_genai import ChatGoogleGenerativeAI

from vector_store import DEFAULT_GEMINI_MODEL, get_vectorstore, load_environment


@lru_cache(maxsize=1)
def _get_vectorstore():
    """Return a cached Chroma vector store instance."""
    return get_vectorstore()


@lru_cache(maxsize=1)
def _get_llm() -> ChatGoogleGenerativeAI:
    """Return a cached Gemini chat model instance."""
    load_environment()
    model_name = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    return ChatGoogleGenerativeAI(model=model_name)


def _extract_text(content) -> str:
    """Normalize LangChain/Gemini response content blocks into a single string."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(part for part in parts if part).strip()
    return str(content).strip()


def _format_context(docs) -> str:
    """Format retrieved document chunks with source and page metadata."""
    sections = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")
        sections.append(
            f"SOURCE {i}\n"
            f"Document: {source}\n"
            f"Page: {page}\n"
            f"Content:\n{doc.page_content}"
        )
    return "\n\n".join(sections)


def ask_question(question: str):
    """Retrieve relevant CA document chunks and generate a grounded answer."""
    if not question or not question.strip():
        return "Please enter a question.", []

    vectorstore = _get_vectorstore()
    if vectorstore._collection.count() == 0:
        return (
            "No indexed documents were found in the vector database. "
            "Add PDF files to the 'document' folder and run `python ingest.py` first.",
            [],
        )

    docs = vectorstore.similarity_search(question, k=5)
    if not docs:
        return "No relevant documents found.", []

    context = _format_context(docs)
    prompt = dedent(
        f"""
        You are an AI assistant for a Chartered Accountant firm.

        Answer the user's question using ONLY the supplied document context.

        Instructions:
        1. Do not invent legal provisions.
        2. If information is unavailable, say so.
        3. Mention relevant sections or rules only when they appear in the supplied text.
        4. Explain in simple professional language.
        5. Mention document names and page numbers.
        6. Distinguish historical information from current law when the source indicates this.

        DOCUMENT CONTEXT:
        {context}

        USER QUESTION:
        {question}

        ANSWER:
        """
    ).strip()

    response = _get_llm().invoke(prompt)
    return _extract_text(response.content), docs
