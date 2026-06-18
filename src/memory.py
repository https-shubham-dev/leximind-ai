"""
memory.py — Conversation Memory + RAG Chain
=============================================

PURPOSE:
    1. Maintain conversation history across multiple turns
    2. Build a ConversationalRetrievalChain that combines:
       - FAISS retriever (finds relevant chunks)
       - Gemini LLM (generates answers)
       - Memory (maintains chat history)

THE CORE PROBLEM: LLMs are Stateless
    Every API call to Gemini is independent.
    No state is preserved between calls.
    Memory is OUR job — we must pass history explicitly.

    This is fundamentally different from a Java object:
        // Java: state lives in the object between method calls
        class ChatBot {
            private List<String> history = new ArrayList<>();
            public String chat(String msg) {
                history.add(msg);  // state persists!
                return llm.call(history);
            }
        }

        # Python LangChain: we simulate this with Memory classes
        memory = ConversationBufferWindowMemory(k=5)
        chain = ConversationalRetrievalChain(llm=llm,
                                             retriever=retriever,
                                             memory=memory)

MEMORY TYPES COMPARISON:
    ┌──────────────────────────────────────────────────────────┐
    │ ConversationBufferMemory                                 │
    │   → Stores ALL past messages                             │
    │   → Pro: Full context                                    │
    │   → Con: Token limit hit on long conversations           │
    │                                                          │
    │ ConversationBufferWindowMemory (k=5)  ← WE USE THIS     │
    │   → Stores last k human+AI exchanges                     │
    │   → Pro: Bounded token usage                             │
    │   → Con: Loses very old context                          │
    │                                                          │
    │ ConversationSummaryMemory                                │
    │   → Uses LLM to summarize old messages                   │
    │   → Pro: Infinite effective memory                       │
    │   → Con: Extra LLM call = extra cost + latency           │
    │                                                          │
    │ ConversationSummaryBufferMemory       ← Production best  │
    │   → Summary of old + raw recent                          │
    │   → Best balance of context vs cost                      │
    └──────────────────────────────────────────────────────────┘

HOW ConversationalRetrievalChain WORKS (step-by-step):
    1. User asks: "What did they say about Q3 revenue?"
    2. Chain first calls LLM to REPHRASE question using history:
       "What was the Q3 revenue mentioned in the earlier context?"
       (This is called "question condensation" — it de-contextualizes
        the question so FAISS can search it standalone)
    3. Rephased query → FAISS retrieval → top-k chunks
    4. Chunks + original question → LLM → final answer
    5. Answer + question added to memory buffer

    JAVA ANALOGY for step 2:
        Like a query pre-processor / interceptor:
        @Around("retrieval()")
        public String condenseQuestion(String rawQ, History h) {
            return llm.rephrase(rawQ, h);
        }

INTERVIEW Q: "What is the difference between RetrievalQA and
              ConversationalRetrievalChain?"
    RetrievalQA:
        - Single-turn (no memory)
        - Simpler, faster
        - Use for one-shot document queries

    ConversationalRetrievalChain:
        - Multi-turn (has memory)
        - Does question condensation
        - Use for chatbot-style interactions ← our use case

PROMPT ENGINEERING IN THIS CHAIN:
    We inject a custom system prompt that:
    1. Instructs the LLM to answer ONLY from context
    2. Prevents hallucination by saying "say I don't know if unsure"
    3. Controls tone and format of responses
    This is called "Hallucination Control via Prompt Engineering"
"""

from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from langchain.schema import BaseRetriever
from langchain_core.language_models.chat_models import BaseChatModel

from src.logger import get_logger

logger = get_logger(__name__)

# ──────────────────────────────────────────────────────────
# System Prompt — The Heart of Hallucination Control
# ──────────────────────────────────────────────────────────
# This is the most important prompt in our system.
# It constrains the LLM to ONLY answer from the provided context.
# Without this constraint, the LLM freely hallucinates.
#
# PROMPT ENGINEERING PRINCIPLES USED HERE:
# 1. Role assignment    → "You are an expert document analyst"
# 2. Constraint setting → "ONLY use the provided context"
# 3. Fallback behavior  → "If not in context, say so"
# 4. Format control     → "Be concise and clear"
# 5. Citation nudge     → "Reference page numbers when possible"

SYSTEM_PROMPT_TEMPLATE = """You are an expert document intelligence assistant.
Your job is to answer questions accurately based ONLY on the provided document context.

STRICT RULES:
1. Answer ONLY using information present in the context below.
2. If the answer is NOT in the context, say:
   "I couldn't find this information in the uploaded document."
   Do NOT guess or use external knowledge.
3. Always be concise, clear, and well-structured.
4. When possible, mention which part of the document supports your answer.
5. If the question is ambiguous, ask for clarification.

CONTEXT FROM DOCUMENT:
{context}
"""

HUMAN_PROMPT_TEMPLATE = """Question: {question}

Please answer based strictly on the document context provided above."""


def create_memory(k: int = 5) -> ConversationBufferWindowMemory:
    """
    Create a conversation memory buffer that stores the last k exchanges.

    k=5 means we keep the last 5 Human+AI pairs.
    That's roughly 10 messages = ~2000-3000 tokens of history.

    memory_key="chat_history" is the variable name that gets injected
    into the prompt template. The chain looks for this key.

    return_messages=True returns LangChain Message objects
    (HumanMessage, AIMessage) instead of raw strings — required
    for ChatGoogleGenerativeAI which expects message format.

    Java analogy:
        Like a circular buffer / ring buffer of size k.
        When full, oldest element is dropped as new one is added.

    Args:
        k: Number of conversation exchanges to retain

    Returns:
        ConversationBufferWindowMemory instance
    """
    logger.debug(f"Creating ConversationBufferWindowMemory with k={k}")

    memory = ConversationBufferWindowMemory(
        k=k,
        memory_key="chat_history",    # matches the chain's expected key
        return_messages=True,         # needed for Chat models
        output_key="answer"           # which chain output to memorize
    )
    return memory


def build_qa_prompt() -> ChatPromptTemplate:
    """
    Build the prompt template for document Q&A.

    ChatPromptTemplate uses {context} and {question} as placeholders.
    The chain fills these at runtime:
        - {context} ← top-k retrieved chunks (from FAISS)
        - {question} ← the user's actual question

    This is Prompt Engineering:
        We're carefully crafting instructions that:
        1. Ground the model in document context
        2. Prevent hallucination
        3. Define fallback behavior
        4. Control output format

    INTERVIEW Q: "How do you prevent LLM hallucination?"
    A: "Multiple layers:
        1. Prompt constraint: 'Answer ONLY from the context'
        2. Fallback instruction: 'Say I don't know if not in context'
        3. Low temperature (0.3): reduces random generation
        4. Source citation: traceable answers build trust
        5. In production: add faithfulness evaluation using
           tools like RAGAS or TruLens to measure hallucination rate"
    """
    system_message = SystemMessagePromptTemplate.from_template(
        SYSTEM_PROMPT_TEMPLATE
    )
    human_message = HumanMessagePromptTemplate.from_template(
        HUMAN_PROMPT_TEMPLATE
    )

    prompt = ChatPromptTemplate.from_messages([
        system_message,
        human_message
    ])

    return prompt


def create_conversational_chain(
    llm: BaseChatModel,
    retriever: BaseRetriever,
    memory: ConversationBufferWindowMemory
) -> ConversationalRetrievalChain:
    """
    Build the full Conversational RAG chain.

    This is the central pipeline of LexiMind:

    User Question
        ↓
    [Memory] Inject chat history + condense question
        ↓
    [Retriever] FAISS similarity search → top-k chunks
        ↓
    [Prompt] Fill {context} + {question} template
        ↓
    [Gemini LLM] Generate grounded answer
        ↓
    [Memory] Store Q+A for next turn
        ↓
    Return answer to user

    chain_type="stuff" means ALL retrieved chunks are "stuffed"
    into a single prompt. Other options:
        "map_reduce" → summarize each chunk separately, then combine
                       (better for very large documents)
        "refine"     → iteratively refine answer chunk by chunk
                       (most accurate but slowest)
        "map_rerank" → score each chunk's answer, return highest
                       (good when you want most confident answer)

    We use "stuff" because:
    - Simplest and fastest
    - Works fine when k=4 chunks (small context)
    - Good baseline for demonstrations and interviews

    INTERVIEW Q: "When would you NOT use chain_type='stuff'?"
    A: "When the retrieved context is too large to fit in one prompt.
       For example, if k=10 and each chunk is 1000 tokens, that's
       10K tokens just for context. In that case, map_reduce is better
       — it processes chunks independently and merges answers."

    Args:
        llm:       Configured Gemini LLM
        retriever: FAISS-backed retriever
        memory:    Window memory buffer

    Returns:
        ConversationalRetrievalChain ready to answer questions
    """
    logger.info("Building ConversationalRetrievalChain...")

    qa_prompt = build_qa_prompt()

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        chain_type="stuff",
        combine_docs_chain_kwargs={"prompt": qa_prompt},
        return_source_documents=True,  # returns the retrieved chunks too!
        verbose=False,
        output_key="answer"
    )

    logger.info("ConversationalRetrievalChain created successfully.")
    return chain


def ask_question(
    chain: ConversationalRetrievalChain,
    question: str
) -> dict:
    """
    Ask a question through the RAG chain and return the result.

    Returns a dict with:
        "answer"           → LLM's generated answer (string)
        "source_documents" → List of Document chunks used as context
        "sources"          → Formatted source citations

    INTERVIEW Q: "How do you show citations in a RAG system?"
    A: "We set return_source_documents=True on the chain.
       After getting the answer, we iterate over source_documents
       and extract metadata (file_name, page_number) to build
       a citation list like: 'Source: report.pdf, Page 3'.
       This is called answer grounding or attribution."

    Args:
        chain:    ConversationalRetrievalChain instance
        question: User's question string

    Returns:
        dict with answer, source_documents, and sources list
    """
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    logger.info(f"Processing question: '{question[:80]}...'")

    try:
        # Chain accepts {"question": "..."} and returns {"answer": "..."}
        result = chain.invoke({"question": question})

        answer = result.get("answer", "No answer generated.")
        source_docs = result.get("source_documents", [])

        # Build citation strings from source document metadata
        sources = []
        seen = set()
        for doc in source_docs:
            file_name = doc.metadata.get("file_name", "Document")
            page_num = doc.metadata.get("page_number", "?")
            citation = f"{file_name} — Page {page_num}"
            if citation not in seen:
                sources.append(citation)
                seen.add(citation)

        logger.info(
            f"Answer generated. Length: {len(answer)} chars. "
            f"Sources: {sources}"
        )

        return {
            "answer": answer,
            "source_documents": source_docs,
            "sources": sources
        }

    except Exception as e:
        logger.error(f"Error during Q&A: {e}", exc_info=True)
        raise RuntimeError(f"Failed to process question: {e}") from e


def clear_memory(memory: ConversationBufferWindowMemory) -> None:
    """
    Reset conversation memory (start a new conversation).
    Called when user clicks 'New Chat' in the UI.
    """
    memory.clear()
    logger.info("Conversation memory cleared.")
