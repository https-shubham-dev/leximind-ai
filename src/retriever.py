"""
retriever.py — Semantic Retrieval Configuration
=================================================

PURPOSE:
    Configure and return a FAISS retriever that finds
    the most semantically relevant document chunks
    for a given user query.

CONCEPT — Semantic Search vs. Keyword Search:
    ┌─────────────────────────────────────────────────────┐
    │  Keyword Search (Elasticsearch, SQL LIKE)           │
    │  Query: "revenue increase"                          │
    │  Finds: docs containing exact words "revenue"       │
    │         and "increase"                              │
    │  Misses: "profit grew", "earnings surged" ❌        │
    │                                                     │
    │  Semantic Search (FAISS + Embeddings)               │
    │  Query: "revenue increase"                          │
    │  Finds: ALL semantically similar passages ✅         │
    │  "profit grew", "earnings surged",                  │
    │  "financial performance improved"                   │
    └─────────────────────────────────────────────────────┘

HOW RETRIEVAL WORKS:
    1. User types: "What is the refund policy?"
    2. This text is embedded → float[768] query vector
    3. FAISS computes cosine similarity between query vector
       and ALL stored chunk vectors
    4. Returns top-k chunks with highest similarity scores
    5. These chunks become the CONTEXT for the LLM

RETRIEVAL MODES IN LANGCHAIN:
    ┌────────────────────────────────────────────────────┐
    │ similarity       → top-k by cosine similarity      │
    │ mmr              → Maximum Marginal Relevance       │
    │                    (diversity + relevance balance)  │
    │ similarity_score_threshold → filter by min score   │
    └────────────────────────────────────────────────────┘

    MMR EXPLAINED (Interview gold!):
    Regular similarity might return 4 chunks that all say
    the same thing (redundant context). MMR balances:
        score = λ × similarity - (1-λ) × similarity_to_already_chosen
    This ensures diverse, non-redundant retrieved context.

ARCHITECTURE POSITION:
    FAISS vector_store
        ↓
    [THIS FILE] as_retriever()
        ↓
    BaseRetriever (LangChain interface)
        ↓
    Used by RAG chain in chain.py / memory.py

INTERVIEW Q: "What is k in retrieval?"
    k = number of chunks returned.
    k=4 is the standard starting point.
    Too small k → may miss relevant context.
    Too large k → sends too many tokens to LLM (expensive).
    In production, tune k based on:
    - Average chunk size
    - LLM context window size
    - Quality metrics (answer faithfulness score)
"""

from langchain_community.vectorstores import FAISS
from langchain.schema import BaseRetriever

from src.logger import get_logger

logger = get_logger(__name__)

# Default number of chunks to retrieve per query
DEFAULT_K = 4


def get_retriever(
    vector_store: FAISS,
    k: int = DEFAULT_K,
    search_type: str = "similarity"
) -> BaseRetriever:
    """
    Create a retriever from a FAISS vector store.

    The retriever is a LangChain abstraction that hides the
    complexity of embedding the query and running FAISS search.
    It exposes a simple interface:
        retriever.get_relevant_documents("your question here")

    Java analogy:
        Like a Repository interface in Spring Data:
        interface ChunkRepository extends JpaRepository<Chunk, Long> {
            List<Chunk> findTopKBySimilarity(float[] queryVector, int k);
        }
        The retriever is that repository — it handles the "how"
        of finding relevant data.

    Args:
        vector_store: Initialized FAISS vector store
        k:            Number of chunks to retrieve (default: 4)
        search_type:  "similarity" | "mmr" | "similarity_score_threshold"

    Returns:
        BaseRetriever: Ready-to-use LangChain retriever

    Search type guidance:
        - "similarity": Fast, standard. Use for most cases.
        - "mmr": Slower but diverse. Use when answers feel repetitive.
        - "similarity_score_threshold": Use when you want to filter
          out irrelevant results entirely (set score_threshold=0.7).
    """
    logger.info(f"Creating retriever | search_type={search_type} | k={k}")

    if search_type == "mmr":
        # MMR: Maximum Marginal Relevance
        # Balances relevance AND diversity
        # fetch_k: candidates to fetch before MMR reranking
        # lambda_mult: 0=max diversity, 1=max relevance
        retriever = vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": k,
                "fetch_k": k * 3,       # fetch 3x candidates, then rerank
                "lambda_mult": 0.7       # 70% relevance, 30% diversity
            }
        )
    elif search_type == "similarity_score_threshold":
        retriever = vector_store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={
                "k": k,
                "score_threshold": 0.6   # Only return chunks with ≥60% similarity
            }
        )
    else:
        # Default: simple cosine similarity top-k
        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k}
        )

    logger.info("Retriever created successfully.")
    return retriever


def test_retrieval(retriever: BaseRetriever, query: str) -> None:
    """
    Quick sanity check — retrieve and print results for a test query.
    Used during development/debugging only.

    Call this after building the vector store to verify retrieval works.
    Like a unit test's assertNotNull() for the retriever.
    """
    logger.debug(f"Testing retrieval with query: '{query}'")

    docs = retriever.get_relevant_documents(query)

    logger.debug(f"Retrieved {len(docs)} chunks:")
    for i, doc in enumerate(docs):
        preview = doc.page_content[:100].replace("\n", " ")
        source = doc.metadata.get("file_name", "unknown")
        page = doc.metadata.get("page_number", "?")
        logger.debug(f"  [{i+1}] {source} (p.{page}): {preview}...")
