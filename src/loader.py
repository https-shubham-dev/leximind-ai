"""
loader.py — PDF Document Loader
=================================

PURPOSE:
    Load PDF files from disk and convert them into a list of
    LangChain Document objects. Each Document = one PDF page.

CONCEPT — LLMs & Context Windows:
    An LLM (Large Language Model) like Gemini can only process
    a limited amount of text at once — this is called the
    "context window" (measured in TOKENS, not characters).

    WHAT IS A TOKEN?
    ─────────────────
    A token is roughly 0.75 words (or ~4 characters).
    "Hello world" = 2 tokens
    "Gemini" = 1 token
    A 100-page PDF ≈ 500,000 tokens (too large to fit at once!)

    CONTEXT WINDOW SIZES:
    ─────────────────────
    Model                   Context Window
    ──────────────────────────────────────
    GPT-4o                  128K tokens
    Gemini 1.5 Flash        1M tokens
    Gemini 1.5 Pro          2M tokens (largest available)
    Claude 3.5 Sonnet       200K tokens

    JAVA ANALOGY:
    ─────────────
    Think of the context window like Java's method stack.
    You can't pass an infinite-size String to a method.
    There's a limit. So we CHUNK the document (Phase 2).

ARCHITECTURE POSITION:
    PDF File
        ↓
    [THIS FILE] PyPDFLoader
        ↓
    List[Document]  ← Goes to chunker.py next
        ↓
    ...

INTERVIEW KEY POINTS:
    1. PyPDFLoader loads one Document per page
    2. Documents have page_content + metadata dict
    3. metadata is important for citation/traceability
    4. Loading ≠ Chunking. Loading extracts text;
       Chunking splits it into LLM-friendly pieces.
"""

import os
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain.schema import Document  # The standard LangChain data unit

from src.logger import get_logger

# Initialize module-level logger
# __name__ will be "src.loader" — creates a hierarchy
logger = get_logger(__name__)


def load_pdf(file_path: str) -> List[Document]:
    """
    Load a PDF file and return a list of LangChain Document objects.

    Each page of the PDF becomes ONE Document object with:
        - page_content: str  → raw text of that page
        - metadata: dict     → {"source": "file.pdf", "page": 0}

    Think of Document as a Java DTO (Data Transfer Object):

        public class Document {
            private String pageContent;
            private Map<String, Object> metadata;
        }

    Args:
        file_path: Absolute or relative path to the PDF file.

    Returns:
        List[Document]: One Document per PDF page.

    Raises:
        FileNotFoundError: If the PDF doesn't exist at the path.
        ValueError: If the file is not a PDF or is corrupted.

    Example:
        docs = load_pdf("data/sample.pdf")
        print(docs[0].page_content)   # Text of page 1
        print(docs[0].metadata)       # {"source": ..., "page": 0}
    """

    # ── Input Validation ──────────────────────────────────────
    # Always validate inputs before processing.
    # Like @NotNull / @Valid in Spring Boot controllers.
    if not file_path:
        raise ValueError("file_path cannot be empty or None.")

    if not os.path.exists(file_path):
        logger.error(f"PDF not found at path: {file_path}")
        raise FileNotFoundError(f"No file found at: {file_path}")

    if not file_path.lower().endswith(".pdf"):
        logger.warning(f"File does not have .pdf extension: {file_path}")
        raise ValueError(f"Expected a PDF file, got: {file_path}")

    # ── Load PDF ──────────────────────────────────────────────
    logger.info(f"Loading PDF: {file_path}")

    try:
        # PyPDFLoader internally uses pypdf library.
        # It opens the binary PDF and extracts text page by page.
        loader = PyPDFLoader(file_path)

        # .load() returns List[Document]
        # .load_and_split() also splits — but we do that manually
        # in chunker.py for full control over chunk strategy.
        documents = loader.load()

        # ── Post-load Validation ──────────────────────────────
        if not documents:
            logger.warning(f"PDF loaded but no content extracted: {file_path}")
            raise ValueError(f"PDF appears to be empty or unreadable: {file_path}")

        # ── Enrich Metadata ───────────────────────────────────
        # Add the filename to metadata for citation purposes.
        # When we display answers later, we can say:
        # "This answer comes from: annual_report.pdf, page 3"
        # This is called GROUNDING — critical for enterprise RAG.
        file_name = os.path.basename(file_path)
        for doc in documents:
            doc.metadata["file_name"] = file_name
            # Convert 0-indexed page to 1-indexed for human display
            doc.metadata["page_number"] = doc.metadata.get("page", 0) + 1

        logger.info(
            f"Successfully loaded '{file_name}': "
            f"{len(documents)} pages extracted."
        )

        # Log a preview of the first page (first 200 chars)
        preview = documents[0].page_content[:200].replace("\n", " ")
        logger.debug(f"First page preview: {preview}...")

        return documents

    except (FileNotFoundError, ValueError):
        # Re-raise our custom exceptions — don't swallow them
        raise

    except Exception as e:
        # Catch unexpected errors (corrupted PDF, password-protected, etc.)
        logger.error(f"Failed to load PDF '{file_path}': {str(e)}", exc_info=True)
        raise RuntimeError(f"PDF loading failed for '{file_path}': {str(e)}") from e


def load_multiple_pdfs(file_paths: List[str]) -> List[Document]:
    """
    Load multiple PDF files and merge into a single Document list.

    Used when the user uploads more than one PDF.
    The metadata['source'] on each Document tracks which file
    it came from — essential for multi-document RAG.

    Args:
        file_paths: List of PDF file paths.

    Returns:
        Merged List[Document] from all PDFs.

    Example:
        docs = load_multiple_pdfs(["doc1.pdf", "doc2.pdf"])
        # Each doc knows which PDF it came from via metadata
    """
    all_documents: List[Document] = []

    logger.info(f"Loading {len(file_paths)} PDF file(s)...")

    for path in file_paths:
        try:
            docs = load_pdf(path)
            all_documents.extend(docs)
        except Exception as e:
            # Log error but continue loading other files
            # Like a try-catch inside a loop in Java — fail gracefully
            logger.error(f"Skipping '{path}' due to error: {e}")
            continue

    logger.info(f"Total documents loaded: {len(all_documents)} pages across all PDFs.")
    return all_documents


def get_document_stats(documents: List[Document]) -> dict:
    """
    Return statistics about loaded documents for display in the UI.

    Returns a dict with:
        - total_pages: int
        - total_characters: int
        - estimated_tokens: int (rough estimate: chars / 4)
        - sources: List[str] — unique PDF filenames

    INTERVIEW TIP:
        "How do you estimate token count without calling the API?"
        → Rule of thumb: 1 token ≈ 4 characters (for English)
        → Use tiktoken library for precise counting (OpenAI's tokenizer)
        → This estimate helps warn users if their doc is very large
    """
    total_chars = sum(len(doc.page_content) for doc in documents)
    estimated_tokens = total_chars // 4

    sources = list({doc.metadata.get("file_name", "unknown") for doc in documents})

    stats = {
        "total_pages": len(documents),
        "total_characters": total_chars,
        "estimated_tokens": estimated_tokens,
        "sources": sources,
    }

    logger.debug(f"Document stats: {stats}")
    return stats
