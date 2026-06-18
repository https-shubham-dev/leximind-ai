"""
tools.py — LangChain Custom Tools (Tool Calling / Agentic Workflows)
=====================================================================

PURPOSE:
    Define custom tools that an LLM agent can CALL to perform
    real-world actions: saving files, exporting content, etc.

WHAT IS TOOL CALLING?
    Tool calling (a.k.a. function calling) is the ability of an LLM
    to decide AT RUNTIME which function to call based on user intent.

    Normal LLM:    User input → [LLM] → text output
    With tools:    User input → [LLM] → decide to call tool
                                     → execute tool
                                     → [LLM] → final text response

    The LLM doesn't execute the tool — it DECIDES to call it.
    WE execute the tool and pass the result back to the LLM.

    REAL-WORLD ANALOGY:
        Like a smart assistant who doesn't write the report themselves
        but knows to call the right department:
        "Sales data needed? → call getSalesReport()
         Need to email? → call sendEmail()
         Need to save? → call saveFile()"

LANGCHAIN TOOL DEFINITION:
    In LangChain, a tool is defined using the @tool decorator.
    The function's docstring becomes the tool's description —
    which the LLM reads to understand WHEN to call this tool.

    THIS IS CRITICAL: The docstring IS the prompt for the LLM.
    Poor docstring → LLM calls the wrong tool at the wrong time.

    Java analogy:
        @tool is like @FunctionMapping in Spring AI, or like
        @WebMethod in JAX-WS — it exposes a method to an external caller.
        But here, the "caller" is the LLM, not a REST client.

AGENTIC WORKFLOW:
    Agent = LLM + Tools + Reasoning Loop

    The agent runs a ReAct loop:
        1. Reason: "User wants to save notes → I should use save_notes_tool"
        2. Act:    Calls save_notes_tool with arguments
        3. Observe: Gets result ("Saved to notes_2024.txt")
        4. Reason: "Task complete, respond to user"

    ReAct = Reason + Act (a famous 2022 Google DeepMind paper)

ARCHITECTURE POSITION:
    User request: "Save these notes"
        ↓
    Agent (Gemini LLM with tools bound)
        ↓ decides which tool to call
    Tool execution (this file)
        ↓ returns result
    Agent generates final response

INTERVIEW Q: "What's the difference between a Chain and an Agent?"
    Chain:
        - Fixed sequence of steps (deterministic)
        - You decide the flow: A → B → C
        - Faster, more predictable
        - Use when the workflow is always the same

    Agent:
        - LLM decides the sequence dynamically (non-deterministic)
        - Reasons about which tool to use and when
        - More flexible, handles novel situations
        - Use when user intent is varied and unpredictable

    Our app: Uses chains for Q&A (predictable),
             agents for save/export (varies by user request).
"""

import os
import json
from datetime import datetime
from typing import Optional

from langchain.tools import tool

from src.logger import get_logger

logger = get_logger(__name__)

# Export directory — all saved files go here
EXPORTS_DIR = "exports"
os.makedirs(EXPORTS_DIR, exist_ok=True)


# ──────────────────────────────────────────────────────────
# Tool 1: Save Notes
# ──────────────────────────────────────────────────────────
@tool
def save_notes_tool(content: str, filename: Optional[str] = None) -> str:
    """
    Save generated notes to a text file in the exports directory.

    Use this tool when the user wants to:
    - Save notes from the document
    - Export a summary to a file
    - Keep a written record of document analysis

    Args:
        content:  The notes/text content to save.
        filename: Optional custom filename (without extension).
                  If not provided, uses timestamp-based name.

    Returns:
        Confirmation message with the saved file path.
    """
    # DOCSTRING NOTE: The above docstring is what the LLM reads
    # to decide WHEN to call this tool. It must clearly describe
    # the use case. This IS the tool's prompt.

    logger.info(f"save_notes_tool called. Content length: {len(content)} chars.")

    # Generate timestamp-based filename if none provided
    if not filename:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"notes_{timestamp}"

    # Sanitize filename — remove unsafe characters
    # In Java: FilenameUtils.normalize(filename)
    safe_filename = "".join(
        c for c in filename if c.isalnum() or c in "._- "
    ).strip()
    if not safe_filename:
        safe_filename = f"notes_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    filepath = os.path.join(EXPORTS_DIR, f"{safe_filename}.txt")

    try:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"# LexiMind Notes Export\n")
            f.write(f"# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 60 + "\n\n")
            f.write(content)

        logger.info(f"Notes saved successfully: {filepath}")
        return f"✅ Notes saved successfully to: {filepath}"

    except Exception as e:
        logger.error(f"Failed to save notes: {e}", exc_info=True)
        return f"❌ Failed to save notes: {str(e)}"


# ──────────────────────────────────────────────────────────
# Tool 2: Export as JSON
# ──────────────────────────────────────────────────────────
@tool
def export_json_tool(data: str, filename: Optional[str] = None) -> str:
    """
    Export structured data (MCQs, interview questions) as a JSON file.

    Use this tool when the user wants to:
    - Save MCQs to a JSON file
    - Export interview questions as structured JSON
    - Save any structured data for later use

    Args:
        data:     JSON string to export (must be valid JSON).
        filename: Optional custom filename (without extension).

    Returns:
        Confirmation message with the saved file path.

    Note:
        This tool validates that the input is valid JSON before saving.
        Invalid JSON will return an error — do not call with raw text.
    """
    logger.info("export_json_tool called.")

    if not filename:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"export_{timestamp}"

    # Validate that data is actually valid JSON
    # INTERVIEW Q: "Why validate JSON before saving?"
    # A: "Defensive programming — the LLM might hallucinate invalid JSON.
    #     We catch it here rather than letting corrupt data reach disk."
    try:
        parsed = json.loads(data)
    except json.JSONDecodeError as e:
        logger.warning(f"export_json_tool received invalid JSON: {e}")
        return f"❌ Invalid JSON data: {str(e)}. Cannot export."

    filepath = os.path.join(EXPORTS_DIR, f"{filename}.json")

    try:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(parsed, f, indent=2, ensure_ascii=False)

        logger.info(f"JSON exported successfully: {filepath}")
        return f"✅ Data exported to: {filepath}"

    except Exception as e:
        logger.error(f"Failed to export JSON: {e}", exc_info=True)
        return f"❌ Export failed: {str(e)}"


# ──────────────────────────────────────────────────────────
# Tool 3: List Exports
# ──────────────────────────────────────────────────────────
@tool
def list_exports_tool(dummy: str = "") -> str:
    """
    List all previously exported files in the exports directory.

    Use this tool when the user asks:
    - "What files have I exported?"
    - "Show me my saved exports"
    - "List the saved notes"

    Args:
        dummy: Unused parameter (required by LangChain @tool decorator
               when the function takes no meaningful arguments).

    Returns:
        A formatted list of all exported files with their sizes.
    """
    logger.info("list_exports_tool called.")

    try:
        files = os.listdir(EXPORTS_DIR)
        if not files:
            return "No exports found yet. Generate some notes or MCQs first!"

        result_lines = [f"📁 Exports in '{EXPORTS_DIR}/' directory:\n"]
        for f in sorted(files):
            fpath = os.path.join(EXPORTS_DIR, f)
            size_kb = os.path.getsize(fpath) / 1024
            result_lines.append(f"  • {f} ({size_kb:.1f} KB)")

        return "\n".join(result_lines)

    except Exception as e:
        logger.error(f"list_exports_tool failed: {e}")
        return f"❌ Could not list exports: {str(e)}"


# ──────────────────────────────────────────────────────────
# Tool Registry
# ──────────────────────────────────────────────────────────
# Collect all tools in a list for the agent to use.
# Java analogy: Like a ServiceLocator or PluginRegistry —
# the agent queries this registry to know what tools exist.
ALL_TOOLS = [
    save_notes_tool,
    export_json_tool,
    list_exports_tool,
]
