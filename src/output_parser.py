"""
output_parser.py — Structured JSON Output Schemas
===================================================

PURPOSE:
    Define Pydantic models (schemas) for structured LLM outputs.
    Ensures the LLM returns valid, parseable JSON for:
    - MCQs (Multiple Choice Questions)
    - Interview Questions
    - Document Notes/Summaries

WHY STRUCTURED OUTPUT?
    LLMs naturally produce free-form text.
    In production systems, we need STRUCTURED data:
    - To render MCQs as interactive UI elements
    - To export data as JSON for other systems
    - To validate that the LLM followed instructions
    - To catch hallucinated or malformed responses early

    Without structure, you'd need complex regex to parse LLM output.
    With Pydantic + JSON mode, you get guaranteed schema compliance.

PYDANTIC vs JAVA BEAN VALIDATION:
    Java:                              Python (Pydantic):
    ─────────────────────────────────────────────────────
    @NotNull                           field: str
    @Size(min=1, max=200)              field: str = Field(min_length=1, max_length=200)
    @Pattern(regexp="[A-D]")           answer: Literal["A","B","C","D"]
    @Valid                             model_validate(data)
    @Schema(description="...")         Field(description="...")

    Pydantic v2 is the INDUSTRY STANDARD for Python data validation.
    Every major framework (FastAPI, LangChain) uses Pydantic.
    Knowing it well is a strong signal in Python interviews.

HOW LLM STRUCTURED OUTPUT WORKS:
    1. We define a Pydantic model (the schema)
    2. We generate a JSON schema from it: MyModel.model_json_schema()
    3. We inject the schema into the prompt:
       "Return your response as JSON matching this schema: {...}"
    4. LLM returns JSON string
    5. We parse and validate: MyModel.model_validate_json(llm_output)
    6. If validation fails → catch error, optionally retry

    LangChain provides OutputParsers that automate steps 3-6.

INTERVIEW Q: "How do you handle when the LLM returns malformed JSON?"
    A: "Three strategies:
       1. Retry with a correction prompt: 'Your previous response was
          invalid JSON. Please fix it and return only valid JSON.'
       2. Use LangChain's OutputFixingParser which automatically
          corrects malformed output using another LLM call.
       3. Fall back to a default/empty response and log the error.
       In production, I'd use strategy 2 with a retry limit of 2."
"""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


# ──────────────────────────────────────────────────────────
# MCQ Schema
# ──────────────────────────────────────────────────────────
class MCQOption(BaseModel):
    """A single option in an MCQ."""
    label: Literal["A", "B", "C", "D"] = Field(
        description="Option label (A, B, C, or D)"
    )
    text: str = Field(
        description="The text of this answer option",
        min_length=1
    )


class MCQItem(BaseModel):
    """
    A single Multiple Choice Question with 4 options.

    Java equivalent:
        public class MCQItem {
            @NotBlank private String question;
            @Size(min=4, max=4) private List<MCQOption> options;
            @Pattern(regexp="[A-D]") private String correctAnswer;
            @NotBlank private String explanation;
        }
    """
    question: str = Field(
        description="The MCQ question text",
        min_length=10
    )
    options: List[MCQOption] = Field(
        description="Exactly 4 answer options labeled A, B, C, D",
        min_length=4,
        max_length=4
    )
    correct_answer: Literal["A", "B", "C", "D"] = Field(
        description="The label of the correct option (A, B, C, or D)"
    )
    explanation: str = Field(
        description="Brief explanation of why the answer is correct",
        min_length=10
    )
    difficulty: Literal["Easy", "Medium", "Hard"] = Field(
        default="Medium",
        description="Difficulty level of the question"
    )


class MCQSet(BaseModel):
    """
    A set of Multiple Choice Questions generated from a document.
    This is the top-level response model for MCQ generation.
    """
    topic: str = Field(
        description="The main topic these MCQs cover"
    )
    mcqs: List[MCQItem] = Field(
        description="List of MCQ questions",
        min_length=1
    )
    total_count: int = Field(
        description="Total number of questions in this set"
    )

    def to_display_text(self) -> str:
        """Format MCQs as a readable text string for the UI."""
        lines = [f"📝 MCQ Set: {self.topic}\n{'='*50}\n"]
        for i, mcq in enumerate(self.mcqs, 1):
            lines.append(f"Q{i}. [{mcq.difficulty}] {mcq.question}")
            for opt in mcq.options:
                marker = "✅" if opt.label == mcq.correct_answer else "  "
                lines.append(f"   {marker} {opt.label}) {opt.text}")
            lines.append(f"   💡 {mcq.explanation}\n")
        return "\n".join(lines)


# ──────────────────────────────────────────────────────────
# Interview Question Schema
# ──────────────────────────────────────────────────────────
class InterviewQuestion(BaseModel):
    """A single interview question with answer guidance."""
    question: str = Field(
        description="The interview question"
    )
    question_type: Literal[
        "Conceptual", "Scenario-based", "Technical", "Behavioral"
    ] = Field(
        description="Category of the interview question"
    )
    key_points: List[str] = Field(
        description="Key points that a strong answer should cover",
        min_length=2,
        max_length=6
    )
    sample_answer: str = Field(
        description="A concise model answer for this question"
    )
    difficulty: Literal["Junior", "Mid", "Senior"] = Field(
        default="Mid",
        description="Target experience level"
    )


class InterviewQSet(BaseModel):
    """A set of interview questions generated from document content."""
    domain: str = Field(
        description="The technical domain or topic area"
    )
    questions: List[InterviewQuestion] = Field(
        description="List of interview questions",
        min_length=1
    )

    def to_display_text(self) -> str:
        """Format interview questions as readable text."""
        lines = [f"🎯 Interview Questions: {self.domain}\n{'='*50}\n"]
        for i, q in enumerate(self.questions, 1):
            lines.append(f"Q{i}. [{q.question_type} | {q.difficulty}]")
            lines.append(f"    {q.question}\n")
            lines.append("    Key Points to Cover:")
            for pt in q.key_points:
                lines.append(f"      • {pt}")
            lines.append(f"\n    Sample Answer:\n    {q.sample_answer}\n")
        return "\n".join(lines)


# ──────────────────────────────────────────────────────────
# Notes Schema
# ──────────────────────────────────────────────────────────
class DocumentSection(BaseModel):
    """A single section of structured notes."""
    heading: str = Field(description="Section heading")
    content: str = Field(description="Main content of this section")
    key_terms: List[str] = Field(
        description="Important terms or keywords from this section",
        default_factory=list
    )


class DocumentNotes(BaseModel):
    """
    Structured notes extracted from a document.
    Organizes content into sections with key terms.
    """
    title: str = Field(description="Document title or topic")
    summary: str = Field(
        description="2-3 sentence executive summary of the document"
    )
    sections: List[DocumentSection] = Field(
        description="Main content sections",
        min_length=1
    )
    action_items: List[str] = Field(
        default_factory=list,
        description="Any action items or takeaways mentioned. Leave empty if none."
    )

    def to_display_text(self) -> str:
        """Format notes as readable markdown-style text."""
        lines = [
            f"# 📄 {self.title}",
            f"\n## Executive Summary\n{self.summary}\n"
        ]
        for section in self.sections:
            lines.append(f"## {section.heading}")
            lines.append(section.content)
            if section.key_terms:
                lines.append(
                    f"\n**Key Terms**: {', '.join(section.key_terms)}"
                )
            lines.append("")

        if self.action_items:
            lines.append("## ✅ Action Items / Takeaways")
            for item in self.action_items:
                lines.append(f"- {item}")

        return "\n".join(lines)
