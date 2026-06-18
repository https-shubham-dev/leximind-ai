"""
embedder.py — Embeddings + FAISS Vector Store
===============================================

PURPOSE:
    1. Take text chunks from chunker.py
    2. Convert each chunk into a vector (embedding)
    3. Store all vectors + chunks in a FAISS index
    4. Provide a save/load mechanism for the FAISS index

WHAT IS AN EMBEDDING?
    An embedding is a list of floating-point numbers that
    captures the SEMANTIC MEANING of a piece of text.

    Similar texts → similar vectors (close in vector space)
    Different texts → different vectors (far apart)

    Example with Gemini embedding-001 (768 dimensions):
        "The profit increased by 20%"
        → [0.23, -0.41, 0.87, 0.12, ..., -0.33]  (768 numbers)

        "Revenue grew by a fifth"         ← SAME meaning
        → [0.21, -0.39, 0.85, 0.14, ..., -0.31]  ← SIMILAR vector!

WHAT IS FAISS?
    FAISS = Facebook AI Similarity Search
    It's an in-memory nearest-neighbor search library.
    Think of it as a special HashMap<vector, Document>
    that supports "find the N closest vectors to this query."

    FAISS uses an algorithm called:
    - Flat L2 (exact brute-force): IndexFlatL2
    - IVF (approximate, for large scale): IndexIVFFlat
    We use IndexFlatL2 for correctness (small doc sets).

ARCHITECTURE POSITION:
    List[Document] (chunks from chunker.py)
        ↓
    GoogleGenerativeAIEmbeddings.embed_documents()
        ↓
    768-dimensional vectors (one per chunk)
        ↓
    FAISS.from_documents()  ← stores chunks + vectors together
        ↓
    FAISS index (in memory)
        ↓  (can be persisted to disk)
    faiss_index/ directory

INTERVIEW KEY POINTS:
    1. Embedding = converting text to a numerical vector
    2. FAISS does k-NN search (k nearest neighbors)
    3. Similarity measured via cosine similarity / L2 distance
    4. The embedding model and retrieval model must MATCH
       (same model that embedded must embed the query)
    5. FAISS is in-memory; for production use Pinecone/Weaviate

COMMON MISTAKE (interview gotcha):
    "Can I use a different embedding model for queries vs. storage?"
    → NO! You must use the SAME model for both.
    → Embeddings from model-A and model-B live in different
      vector spaces — comparing them is meaningless.
"""

import os
from typing import List, Optional

from langchain.schema import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from src.logger import get_logger

logger = get_logger(__name__)

# ──────────────────────────────────────────────────────────
# Embedding Model Configuration
# ──────────────────────────────────────────────────────────
# We use a fast, lightweight open-source embedding model running locally.
# all-MiniLM-L6-v2 is the industry standard for local prototype RAG.
# It produces 384-dimensional vectors.
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# FAISS index save directory
FAISS_INDEX_PATH = "faiss_index"


def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Initialize the HuggingFace local embedding model.

    This is a singleton-like factory.
    The embedding model is STATELESS — it transforms text to vectors.
    No memory. No state. Just a math function: text → float[]

    Java analogy:
        Like a utility class with a static method:
        public static float[] embed(String text) { ... }

    Returns:
        HuggingFaceEmbeddings instance

    Note:
        The first time this runs, it will download ~80MB of model
        weights to your local huggingface cache. After that, it
        runs entirely offline and for free.
    """
    logger.debug(f"Initializing local embedding model: {EMBEDDING_MODEL}")

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        # Set to 'cpu' or 'cuda' depending on hardware
        model_kwargs={'device': 'cpu'}, 
        encode_kwargs={'normalize_embeddings': True}
    )


def build_vector_store(chunks: List[Document]) -> FAISS:
    """
    Build a FAISS vector store from a list of Document chunks.

    This is the most computationally expensive step:
        - Each chunk is sent to the Gemini API to get its embedding
        - N chunks = N API calls (batched internally by LangChain)
        - 100 chunks × 768 dimensions = 76,800 floats stored

    Process:
        1. For each chunk: chunk.page_content → embed → float[768]
        2. FAISS stores (float[768], chunk) pairs
        3. An index is built for fast k-NN search later

    Args:
        chunks: List of Document chunks from chunker.py

    Returns:
        FAISS: In-memory vector store ready for similarity search.

    Raises:
        ValueError: If chunks list is empty.
        RuntimeError: If embedding API call fails.

    INTERVIEW Q: "What happens internally when FAISS is created?"
    A: "FAISS.from_documents() calls the embedding model once per chunk,
       collects all vectors into a numpy matrix, and builds an IndexFlatL2
       which allows exact nearest-neighbor search in O(n) time.
       For large-scale production, we'd use IndexIVFFlat with quantization
       for approximate but much faster sub-linear search."
    """
    if not chunks:
        raise ValueError("Cannot build vector store: chunks list is empty.")

    logger.info(f"Building FAISS index from {len(chunks)} chunks...")
    logger.info("Sending chunks to Gemini for embedding generation (API calls)...")

    try:
        embeddings = get_embeddings()

        # FAISS.from_documents() does:
        # 1. Extract page_content from each Document
        # 2. Call embeddings.embed_documents(texts) — ONE API call batch
        # 3. Store (vector, document) pairs in FAISS index
        # 4. Return a FAISS object wrapping the index
        vector_store = FAISS.from_documents(
            documents=chunks,
            embedding=embeddings
        )

        logger.info(
            f"FAISS index built successfully. "
            f"Total vectors: {vector_store.index.ntotal}"
        )
        return vector_store

    except Exception as e:
        logger.error(f"Failed to build FAISS index: {e}", exc_info=True)
        raise RuntimeError(f"Vector store creation failed: {e}") from e


def save_vector_store(vector_store: FAISS, path: str = FAISS_INDEX_PATH) -> None:
    """
    Persist FAISS index to disk.

    Creates two files:
        - {path}/index.faiss  → the binary vector index
        - {path}/index.pkl    → the Document objects + metadata

    Java analogy:
        Like Java serialization: ObjectOutputStream.writeObject()
        But FAISS uses its own binary format for the vectors.

    INTERVIEW Q: "Why save FAISS to disk?"
    A: "Without persistence, every time the app restarts, we'd need
       to re-embed all documents — expensive in API calls and time.
       By saving the index, we load it instantly on restart.
       This is critical for production cost management."

    Args:
        vector_store: FAISS instance to save.
        path: Directory to save index files in.
    """
    os.makedirs(path, exist_ok=True)
    logger.info(f"Saving FAISS index to: {path}/")
    vector_store.save_local(path)
    logger.info("FAISS index saved successfully.")


def load_vector_store(path: str = FAISS_INDEX_PATH) -> Optional[FAISS]:
    """
    Load a previously saved FAISS index from disk.

    Args:
        path: Directory containing the FAISS index files.

    Returns:
        FAISS instance if found, None if index doesn't exist.

    SECURITY NOTE:
        allow_dangerous_deserialization=True is required because
        FAISS uses pickle for the Document objects.
        Only load indexes you created yourself — never from untrusted sources.
        This is a known prompt injection / supply chain attack vector!
    """
    index_file = os.path.join(path, "index.faiss")

    if not os.path.exists(index_file):
        logger.info(f"No existing FAISS index found at: {path}")
        return None

    logger.info(f"Loading existing FAISS index from: {path}/")

    try:
        embeddings = get_embeddings()
        vector_store = FAISS.load_local(
            path,
            embeddings,
            allow_dangerous_deserialization=True  # required for pickle
        )
        logger.info(
            f"FAISS index loaded. "
            f"Total vectors: {vector_store.index.ntotal}"
        )
        return vector_store

    except Exception as e:
        logger.error(f"Failed to load FAISS index: {e}", exc_info=True)
        return None


def add_documents_to_store(
    vector_store: FAISS,
    new_chunks: List[Document]
) -> FAISS:
    """
    Add new document chunks to an existing FAISS index.

    This supports INCREMENTAL ingestion — you can add more documents
    without rebuilding the entire index from scratch.

    INTERVIEW Q: "How do you handle new documents being added to the system?"
    A: "FAISS supports add_documents() which appends new vectors to the
       existing index. For deletions, FAISS doesn't support in-place removal
       — you'd need to rebuild the index or use a DB like Pinecone that
       supports upserts and deletes natively."

    Args:
        vector_store: Existing FAISS instance.
        new_chunks: New Document chunks to add.

    Returns:
        Updated FAISS instance.
    """
    logger.info(f"Adding {len(new_chunks)} new chunks to existing index...")
    vector_store.add_documents(new_chunks)
    logger.info(f"Index now has {vector_store.index.ntotal} total vectors.")
    return vector_store
