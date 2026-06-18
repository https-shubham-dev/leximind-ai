"""
generators.py — Structured Content Generation
===============================================

PURPOSE:
    Provide utility functions that use the Gemini LLM to
    generate structured content (MCQs, Notes, Interview Qs)
    from document chunks.

CONCEPT — Structured LLM Calls (LangChain with_structured_output):
    We want the LLM to output pure JSON matching our Pydantic models.
    LangChain's `with_structured_output(Schema)` wraps the LLM call:
    1. It automatically passes the JSON schema to the Gemini API
       (using Gemini's native structured output feature or tool calling)
    2. It parses the resulting JSON string back into the Pydantic object
    3. It throws a validation error if the LLM hallucinated bad keys

    Java analogy:
        It's like an automatic JSON unmarshaller (Jackson/Gson) built
        directly into the HTTP client that calls the LLM.

ARCHITECTURE POSITION:
    Document Chunks (from retriever)
        ↓
    [THIS FILE] LLM + Pydantic Schema + Prompt
        ↓
    Structured Pydantic Object (e.g., MCQSet)
        ↓
    Streamlit UI (for display) or Tool (for saving to disk)

INTERVIEW Q: "How do you guarantee the LLM outputs exactly 4 MCQs?"
    A: "You can't *guarantee* it strictly through prompts alone, as LLMs
       are probabilistic. However, you can heavily enforce it by:
       1. Adding length constraints in the Pydantic schema (min_length=4)
       2. Explicitly stating 'Generate exactly 4 questions' in the prompt.
       3. Using an OutputFixingParser or a retry loop if the output
          violates the schema constraint."
"""

from typing import List
from langchain.schema import Document
from langchain.prompts import ChatPromptTemplate

from src.llm import get_creative_llm
from src.output_parser import MCQSet, InterviewQSet, DocumentNotes
from src.logger import get_logger

logger = get_logger(__name__)


def generate_mcqs(chunks: List[Document], topic: str) -> MCQSet:
    """
    Generate Multiple Choice Questions based on the provided document chunks.

    Args:
        chunks: List of retrieved chunks relevant to the topic.
        topic: The specific topic to generate MCQs for.

    Returns:
        MCQSet: Pydantic object containing the questions.
    """
    logger.info(f"Generating MCQs for topic: '{topic}'")

    if not chunks:
        raise ValueError("No context chunks provided for MCQ generation.")

    # Combine chunk text into a single context string
    context_text = "\n\n".join([c.page_content for c in chunks])

    # 1. Initialize the LLM (Creative temp)
    llm = get_creative_llm()

    # 2. Bind the Pydantic schema to the LLM
    # This tells Gemini: "Your output MUST match this JSON schema"
    structured_llm = llm.with_structured_output(MCQSet)

    # 3. Create the prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert educator and assessment creator. "
                   "Generate high-quality multiple choice questions based "
                   "strictly on the provided context. Ensure questions vary "
                   "in difficulty and distractors (wrong options) are plausible."),
        ("human", "Topic: {topic}\n\nContext:\n{context}\n\n"
                  "Generate exactly 3 to 5 multiple choice questions.")
    ])

    # 4. Create the chain: prompt | structured_llm
    chain = prompt | structured_llm

    try:
        # 5. Execute
        result: MCQSet = chain.invoke({
            "topic": topic,
            "context": context_text
        })
        # The result is automatically validated and parsed into an MCQSet object!
        
        # Populate total_count
        result.total_count = len(result.mcqs)
        logger.info(f"Successfully generated {result.total_count} MCQs.")
        
        return result

    except Exception as e:
        logger.error(f"Failed to generate MCQs: {e}", exc_info=True)
        raise RuntimeError(f"MCQ generation failed: {e}") from e


def generate_interview_questions(chunks: List[Document], role: str) -> InterviewQSet:
    """
    Generate interview questions based on the document context.
    
    Args:
        chunks: Relevant document chunks.
        role: Target job role (e.g., "Senior Python Developer").
        
    Returns:
        InterviewQSet Pydantic object.
    """
    logger.info(f"Generating interview questions for role: '{role}'")

    if not chunks:
        raise ValueError("No context chunks provided.")

    context_text = "\n\n".join([c.page_content for c in chunks])
    
    llm = get_creative_llm()
    structured_llm = llm.with_structured_output(InterviewQSet)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a strict, highly technical Senior Interviewer. "
                   "Generate realistic interview questions based on the "
                   "provided document context, tailored to the specified role. "
                   "Include a mix of conceptual and scenario-based questions. "
                   "Provide clear key points that a candidate must hit to pass."),
        ("human", "Role: {role}\n\nContext:\n{context}\n\n"
                  "Generate 3 to 5 tough interview questions.")
    ])

    chain = prompt | structured_llm

    try:
        result: InterviewQSet = chain.invoke({
            "role": role,
            "context": context_text
        })
        logger.info(f"Successfully generated {len(result.questions)} interview Qs.")
        return result
    except Exception as e:
        logger.error(f"Failed to generate interview questions: {e}", exc_info=True)
        raise RuntimeError(f"Interview Q generation failed: {e}") from e


def generate_document_notes(chunks: List[Document]) -> DocumentNotes:
    """
    Generate structured study notes/summary from the entire document context.
    
    Args:
        chunks: Document chunks to summarize.
        
    Returns:
        DocumentNotes Pydantic object.
    """
    logger.info("Generating structured document notes")

    if not chunks:
        raise ValueError("No context chunks provided.")

    # Note: If the document is very large, stuffing all chunks here might
    # exceed the token limit. In a production app, we would use a Map-Reduce
    # summarization chain here. For this prototype, we assume the chunks fit.
    context_text = "\n\n".join([c.page_content for c in chunks])
    
    llm = get_creative_llm()
    structured_llm = llm.with_structured_output(DocumentNotes)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert technical analyst. Extract structured, "
                   "comprehensive notes from the provided text. Organize the "
                   "information logically with clear headings, summaries, and "
                   "identify any action items or key takeaways."),
        ("human", "Please generate structured notes from this text:\n\n{context}")
    ])

    chain = prompt | structured_llm

    try:
        result: DocumentNotes = chain.invoke({
            "context": context_text
        })
        logger.info("Successfully generated document notes.")
        return result
    except Exception as e:
        logger.error(f"Failed to generate notes: {e}", exc_info=True)
        raise RuntimeError(f"Notes generation failed: {e}") from e
