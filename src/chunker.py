"""
chunker.py — Text Splitting / Chunking
========================================

PURPOSE:
    Split large documents into smaller, overlapping chunks
    that can be embedded and stored in FAISS individually.
    This is Step 2 of the RAG pipeline.

CONCEPT — Why Chunking?
    LLMs have context window limits (measured in tokens).
    We cannot send a 500-page PDF in a single prompt.
    Instead, we:
        1. Split the doc into chunks (~500 chars each)
        2. Embed each chunk as a vector
        3. At query time, retrieve only the RELEVANT chunks
        4. Send ONLY those chunks to the LLM

    This is the core idea of Retrieval-Augmented Generation (RAG).

CHUNKING STRATEGIES (Interview Gold):
    ┌─────────────────────────────────────────────────────┐
    │  Strategy              │ Best For                   │
    │─────────────────────────────────────────────────────│
    │  Fixed-size (chars)    │ General docs, simplicity   │
    │  Sentence-based        │ Q&A, factual docs           │
    │  Recursive Character   │ General purpose (our choice)│
    │  Semantic chunking     │ Complex docs, high accuracy │
    │  Token-based           │ Precise context management  │
    └─────────────────────────────────────────────────────┘

    We use RecursiveCharacterTextSplitter because:
    - It tries natural boundaries first (paragraphs → lines → words)
    - Best balance of speed vs. accuracy for most use cases
    - Standard choice in production RAG systems

CHUNK SIZE TRADE-OFF (Very common interview question):
    Small chunks (200-300 chars):
        ✅ More precise retrieval
        ❌ Loses surrounding context
        ❌ More vectors to store and search

    Large chunks (1000-2000 chars):
        ✅ More context preserved
        ❌ Less precise — noisy retrieval
        ❌ Uses more LLM tokens per query

    Sweet spot: 500-800 chars with 50-100 char overlap.
    We use 800 chars / 100 overlap for document intelligence.

OVERLAP EXPLAINED:
    chunk_size=500, chunk_overlap=100 means:
    Chunk 1: characters 0 → 500
    Chunk 2: characters 400 → 900   ← starts 100 chars BEFORE chunk 1 ends
    Chunk 3: characters 800 → 1300
    This ensures sentences split at the boundary appear in BOTH chunks.

ARCHITECTURE POSITION:
    List[Document] from loader.py
        ↓
    [THIS FILE] RecursiveCharacterTextSplitter
        ↓
    List[Document] (many smaller chunks)
        ↓
    embedder.py (converts each chunk to a vector)
"""

from typing import List

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

from src.logger import get_logger

logger = get_logger(__name__)

# ──────────────────────────────────────────────────────────
# Default Chunk Configuration
# These are tunable hyperparameters — like model hyperparams.
# In production, you'd expose these via config file or UI sliders.
# ──────────────────────────────────────────────────────────
DEFAULT_CHUNK_SIZE = 800       # characters per chunk
DEFAULT_CHUNK_OVERLAP = 100    # character overlap between chunks
DEFAULT_MIN_CHUNK_SIZE = 50    # discard chunks smaller than this


def chunk_documents(
    documents: List[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Document]:
    """
    Split a list of Documents into smaller overlapping chunks.

    Uses RecursiveCharacterTextSplitter which tries to split on:
        1. Double newlines (paragraph breaks)  ← most preferred
        2. Single newlines (line breaks)
        3. Spaces (word boundaries)
        4. Characters (last resort)

    This is the "recursive" part — it tries larger natural breaks
    first, falling back to smaller ones only when needed.

    Args:
        documents:      List of Document objects from loader.py
        chunk_size:     Max characters per chunk (default: 800)
        chunk_overlap:  Characters shared between adjacent chunks

    Returns:
        List[Document]: Many smaller chunks with inherited metadata.
                        Each chunk's metadata includes the original
                        page number and source — critical for citations.

    INTERVIEW QUESTION:
        "Why do you preserve metadata on chunks?"
        → Because after retrieval, we want to CITE the source:
          "This answer is based on page 3 of annual_report.pdf"
        → Without metadata, you can't trace answers back to source.
        → In legal/medical/finance domains, traceability is mandatory.
    """

    if not documents:
        logger.warning("chunk_documents received empty document list.")
        return []

    logger.info(
        f"Chunking {len(documents)} page(s) | "
        f"chunk_size={chunk_size} | overlap={chunk_overlap}"
    )

    # ── Create the Splitter ────────────────────────────────
    # separators list controls the splitting priority.
    # Keep "\n\n" first — paragraph breaks are the cleanest split.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,           # measure in characters
        add_start_index=True,          # adds 'start_index' to metadata
                                       # useful for debugging chunk position
    )

    # ── Split Documents ────────────────────────────────────
    # split_documents() preserves metadata from the original Document.
    # So if page 3 says {"source": "report.pdf", "page_number": 3},
    # all its chunks inherit that metadata automatically.
    chunks = splitter.split_documents(documents)

    # ── Filter Out Tiny Chunks ─────────────────────────────
    # Very short chunks (e.g., page headers like "Chapter 1") add noise.
    # They get embedded but carry almost no semantic information.
    # Filtering them improves retrieval quality.
    original_count = len(chunks)
    chunks = [
        chunk for chunk in chunks
        if len(chunk.page_content.strip()) >= DEFAULT_MIN_CHUNK_SIZE
    ]
    filtered_count = original_count - len(chunks)

    if filtered_count > 0:
        logger.debug(f"Filtered out {filtered_count} tiny/empty chunks.")

    # ── Add Chunk Index to Metadata ────────────────────────
    # This helps with debugging and citation — "chunk 12 of 47"
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
        chunk.metadata["total_chunks"] = len(chunks)

    logger.info(
        f"Chunking complete: {len(chunks)} chunks created "
        f"from {len(documents)} pages."
    )

    # Log a sample chunk for debugging
    if chunks:
        sample = chunks[0].page_content[:150].replace("\n", " ")
        logger.debug(f"Sample chunk[0]: '{sample}...'")

    return chunks


def get_chunking_stats(chunks: List[Document]) -> dict:
    """
    Return statistics about chunked documents.

    Returns:
        dict with total_chunks, avg_chunk_size, min/max sizes.

    Used in the UI to show users what happened to their document.
    Transparency about processing = better user trust.
    """
    if not chunks:
        return {"total_chunks": 0}

    sizes = [len(chunk.page_content) for chunk in chunks]

    stats = {
        "total_chunks": len(chunks),
        "avg_chunk_size": round(sum(sizes) / len(sizes)),
        "min_chunk_size": min(sizes),
        "max_chunk_size": max(sizes),
        "estimated_tokens": sum(sizes) // 4,
    }

    logger.debug(f"Chunking stats: {stats}")
    return stats
