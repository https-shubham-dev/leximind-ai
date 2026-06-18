"""
llm.py — Groq LLM Initialization
=====================================

PURPOSE:
    Initialize and return a configured Groq LLM instance
    that LangChain chains can use to generate text.

WHAT IS AN LLM?
    A Large Language Model is a transformer-based neural network
    trained on massive text data to predict the next token.

    KEY INSIGHT (Interview critical):
    ─────────────────────────────────
    LLMs are STATELESS by default.
    Every API call is independent. The model has NO memory
    of previous calls unless you explicitly pass history.

    This is why we need a MEMORY module (Phase 5) — to simulate
    "conversation" by concatenating past messages to each new prompt.

GROQ AND LPUs:
    Unlike Gemini which runs on TPUs/GPUs, Groq runs on custom
    Language Processing Units (LPUs). This makes inference 
    *blisteringly fast* (often 10x faster than traditional hardware).

    Model                    Context     Speed      Cost
    ─────────────────────────────────────────────────────
    llama3-8b-8192           8K tokens   Ultra⚡⚡  Very Low
    llama3-70b-8192          8K tokens   Fast ⚡    Low
    mixtral-8x7b-32768       32K tokens  Fast ⚡    Low

    We use llama3-8b-8192: Best speed and solid reasoning for RAG.

TEMPERATURE GUIDE:
    0.0 → Fully deterministic (same input = same output always)
          Use for: factual Q&A, data extraction, structured output
    0.3 → Mostly deterministic with slight variation
          Use for: document QA (our default)
    0.7 → Balanced creativity
          Use for: notes generation, summaries

ARCHITECTURE POSITION:
    Retriever returns relevant chunks
        ↓
    Chunks + Question → Prompt Template
        ↓
    [THIS FILE] ChatGroq
        ↓
    Generated Answer (text)
        ↓
    Memory (stores for next turn)
"""

import os
from langchain_groq import ChatGroq
from src.logger import get_logger

logger = get_logger(__name__)

# ──────────────────────────────────────────────────────────
# Model Configuration Constants
# ──────────────────────────────────────────────────────────
DEFAULT_MODEL = "llama-3.3-70b-versatile"
QA_TEMPERATURE = 0.3        # For factual document Q&A
CREATIVE_TEMPERATURE = 0.7  # For notes, MCQ, interview Q generation


def get_llm(
    temperature: float = QA_TEMPERATURE,
    model: str = DEFAULT_MODEL,
) -> ChatGroq:
    """
    Initialize and return a Groq LLM instance for LangChain.

    Args:
        temperature: Sampling temperature (0.0–1.0)
        model:       Groq model name (e.g., llama3-8b-8192)

    Returns:
        ChatGroq: LangChain-compatible Groq LLM
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY is not set. "
            "Add it to your .env file. "
            "Get it from https://console.groq.com/keys"
        )

    logger.info(
        f"Initializing LLM | model={model} | "
        f"temperature={temperature}"
    )

    try:
        llm = ChatGroq(
            model=model,
            temperature=temperature,
            groq_api_key=api_key,
            max_retries=2,
        )
        logger.info(f"LLM initialized: {model}")
        return llm

    except Exception as e:
        logger.error(f"Failed to initialize LLM: {e}", exc_info=True)
        raise RuntimeError(f"LLM initialization failed: {e}") from e


def get_creative_llm() -> ChatGroq:
    """Return an LLM configured for creative tasks."""
    return get_llm(temperature=CREATIVE_TEMPERATURE)


def get_qa_llm() -> ChatGroq:
    """Return an LLM configured for factual document Q&A."""
    return get_llm(temperature=QA_TEMPERATURE)
