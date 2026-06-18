"""
app.py — Main Streamlit Application
=====================================

PURPOSE:
    The entry point of the LexiMind Agentic Assistant.
    Provides the UI and wires together all backend modules:
    Loader → Chunker → Embedder → Memory/LLM → UI

STREAMLIT EXECUTION MODEL (Crucial for interviews):
    Streamlit runs from TOP to BOTTOM every single time the user
    interacts with the UI (clicks a button, types a message).

    Because of this, we MUST use `st.session_state` to store
    heavy objects (like the FAISS index and Conversation Memory).
    Without session_state, we would re-embed the PDF on every click,
    wasting API calls and destroying chat history.

    Java analogy:
        st.session_state is exactly like HTTP Session in Spring.
        session.setAttribute("memory", memoryObj);
        memoryObj = (Memory) session.getAttribute("memory");

APP FEATURES:
    - Sidebar: Upload PDF, view document stats
    - Main Tab 1: Q&A Chatbot (RAG pipeline)
    - Main Tab 2: Document Notes Generation
    - Main Tab 3: MCQ Generation
    - Main Tab 4: Interview Question Generation
"""

import os
import streamlit as st
from dotenv import load_dotenv

# ── Import Our Custom Modules ────────────────────────────────
from src.logger import get_logger
from src.loader import load_pdf, get_document_stats
from src.chunker import chunk_documents, get_chunking_stats
from src.embedder import build_vector_store
from src.llm import get_qa_llm
from src.retriever import get_retriever
from src.memory import create_memory, create_conversational_chain, ask_question, clear_memory
from src.generators import generate_document_notes, generate_mcqs, generate_interview_questions
from src.firebase.firebase_config import init_firebase
from src.firebase.auth_service import create_user, login_user, logout_user
from src.firebase.firestore_service import (
    create_user_profile, 
    create_document_record, 
    get_documents_by_user,
    create_chat_session,
    save_message,
    get_chat_history
)
from src.ui.styles import inject_custom_css
from src.ui.auth import render_auth_page

# Initialize Firebase Admin SDK
init_firebase()

# Initialize environment variables (loads .env file)
load_dotenv()

# Initialize logger for the main app
logger = get_logger("LexiMind.App")

# ──────────────────────────────────────────────────────────
# Streamlit Page Configuration
# ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LexiMind - Document Intelligence",
    page_icon="L",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject custom CSS
inject_custom_css()

# ──────────────────────────────────────────────────────────
# Session State Initialization
# ──────────────────────────────────────────────────────────
def init_session_state():
    """Initialize necessary variables in Streamlit session state."""
    # The FAISS vector database
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    
    # The LangChain conversational memory buffer
    if "memory" not in st.session_state:
        st.session_state.memory = create_memory(k=5)
    
    # The active conversational chain
    if "qa_chain" not in st.session_state:
        st.session_state.qa_chain = None
        
    # UI state flags
    if "doc_stats" not in st.session_state:
        st.session_state.doc_stats = None
    if "chunk_stats" not in st.session_state:
        st.session_state.chunk_stats = None
        
    # Generated content cache (prevents re-generating on tab switch)
    if "generated_notes" not in st.session_state:
        st.session_state.generated_notes = None
    if "generated_mcqs" not in st.session_state:
        st.session_state.generated_mcqs = None
    if "generated_interview_qs" not in st.session_state:
        st.session_state.generated_interview_qs = None

    # Chat history for UI rendering (separate from LangChain memory)
    if "chat_display" not in st.session_state:
        st.session_state.chat_display = []
        
    # Active Firestore Chat Session
    if "active_session_id" not in st.session_state:
        st.session_state.active_session_id = None
        
    # User authentication state
    if "user" not in st.session_state:
        st.session_state.user = None

init_session_state()

# ──────────────────────────────────────────────────────────
# Authentication Gate
# ──────────────────────────────────────────────────────────
if not st.session_state.user:
    render_auth_page()
    st.stop()

# ==========================================================
# AUTHENTICATED DASHBOARD (Everything below is protected)
# ==========================================================

# ──────────────────────────────────────────────────────────
# Sidebar: File Upload & Processing
# ──────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        '<div class="sidebar-logo">'
        '<span class="auth-logo-mark">L</span>'
        '<span class="auth-logo-text">LexiMind</span>'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown('<div class="sidebar-section">Workspace</div>', unsafe_allow_html=True)
    st.markdown("Upload a PDF to begin analysis.", unsafe_allow_html=True)
    uploaded_file = st.file_uploader("", type=["pdf"], label_visibility="collapsed")

    if uploaded_file is not None:
        # Check if we already processed this exact file
        if "processed_filename" not in st.session_state or st.session_state.processed_filename != uploaded_file.name:
            
            with st.status("Processing Document...", expanded=True) as status:
                try:
                    # 1. Save uploaded file to temp path
                    temp_dir = "data"
                    os.makedirs(temp_dir, exist_ok=True)
                    temp_path = os.path.join(temp_dir, uploaded_file.name)
                    
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    # 2. Phase 1: Load PDF
                    st.write("Extracting text from PDF...")
                    docs = load_pdf(temp_path)
                    st.session_state.doc_stats = get_document_stats(docs)
                    
                    # 3. Phase 2: Chunk Text
                    st.write("Splitting text into chunks...")
                    chunks = chunk_documents(docs)
                    st.session_state.chunk_stats = get_chunking_stats(chunks)
                    # Save raw chunks for generator functions
                    st.session_state.raw_chunks = chunks 
                    
                    # 4. Phase 3: Embed & Store in FAISS
                    st.write("Generating vector embeddings...")
                    st.session_state.vector_store = build_vector_store(chunks)
                    
                    # 5. Phase 4 & 5: Build RAG Chain
                    st.write("Initializing retrieval pipeline...")
                    retriever = get_retriever(st.session_state.vector_store)
                    llm = get_qa_llm()
                    
                    # Reset memory for new document
                    clear_memory(st.session_state.memory)
                    st.session_state.chat_display = []
                    
                    st.session_state.qa_chain = create_conversational_chain(
                        llm=llm,
                        retriever=retriever,
                        memory=st.session_state.memory
                    )
                    
                    st.session_state.processed_filename = uploaded_file.name
                    
                    # 6. Save to Firestore & Create Session
                    try:
                        doc_id = create_document_record(st.session_state.user["uid"], uploaded_file.name, temp_path)
                        session_id = create_chat_session(st.session_state.user["uid"], doc_id)
                        st.session_state.active_session_id = session_id
                    except Exception as db_err:
                        logger.error(f"Failed to save document metadata to Firestore: {db_err}")
                        
                    status.update(label="Document Processed Successfully!", state="complete", expanded=False)
                    logger.info(f"Full pipeline completed for {uploaded_file.name}")
                    
                except Exception as e:
                    status.update(label="Error processing document", state="error", expanded=True)
                    st.error(str(e))
                    logger.error(f"UI Processing error: {e}", exc_info=True)

    # Display processing stats if available
    if st.session_state.doc_stats:
        st.divider()
        st.subheader("📊 Document Statistics")
        st.caption(f"**Pages:** {st.session_state.doc_stats['total_pages']}")
        st.caption(f"**Est. Tokens:** {st.session_state.doc_stats['estimated_tokens']:,}")
        st.caption(f"**Chunks Created:** {st.session_state.chunk_stats['total_chunks']}")

    # ──────────────────────────────────────────────────────────
    # Display Past Documents
    # ──────────────────────────────────────────────────────────
    user = st.session_state.user
    if user:
        docs = get_documents_by_user(user["uid"])
        if docs:
            st.markdown('<div class="sidebar-section">Recent Documents</div>', unsafe_allow_html=True)
            for doc in docs:
                # Truncate long filenames
                fname = doc['fileName']
                display_name = fname if len(fname) < 25 else fname[:22] + "..."
                if st.button(f"📄 {display_name}", key=doc['documentId'], use_container_width=True):
                    # In a real app we'd load the file from doc['filePath'] here
                    # For now we'll just show a message to keep it simple
                    st.toast(f"Loaded {fname} from history (mock)")

    # ──────────────────────────────────────────────────────────
    # User Profile (Pinned to bottom)
    # ──────────────────────────────────────────────────────────
    if user:
        # Use margin-top to push it down visually
        st.markdown(
            f'<div class="sidebar-user" style="margin-top: 3rem;">{user["name"]}<br><span class="mono">{user["email"]}</span></div>', 
            unsafe_allow_html=True
        )
        if st.button("Sign out", type="secondary", use_container_width=True):
            logout_user(st.session_state)
            st.rerun()

# ──────────────────────────────────────────────────────────
# Main Content Area
# ──────────────────────────────────────────────────────────
if not st.session_state.vector_store:
    st.markdown(
        '<div style="max-width: 600px; margin: 4rem auto; text-align: center;">'
        '<h3 style="color: #0F1729; font-weight: 600; margin-bottom: 0.5rem;">Ready to analyze</h3>'
        '<p style="color: #5C6478; font-size: 0.875rem;">Select a PDF document from the sidebar to extract insights, query the text, or generate structured notes.</p>'
        '</div>',
        unsafe_allow_html=True
    )
    st.stop()

# Use Streamlit Tabs for different functionalities
tab_chat, tab_notes, tab_mcq, tab_interview = st.tabs([
    "Q&A Chat", 
    "Smart Notes", 
    "Generate MCQs", 
    "Interview Prep"
])

# ── TAB 1: Chatbot (Conversational RAG) ──────────────────────
with tab_chat:
    st.header("Document Q&A")
    st.caption("Ask questions. The AI will answer using only the document context.")
    
    # Helper to render sources in our custom citation block
    def _render_sources(sources_list):
        if not sources_list:
            return
        for i, source in enumerate(sources_list):
            st.markdown(
                f'<div class="citation-block">'
                f'<div class="citation-label">SOURCE {i+1}</div>'
                f'<div class="citation-text">{source}</div>'
                f'</div>',
                unsafe_allow_html=True
            )

    # Display chat history
    for msg in st.session_state.chat_display:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            _render_sources(msg.get("sources"))

    # Chat input
    if prompt := st.chat_input("Ask a question about the document..."):
        # Display user message
        st.session_state.chat_display.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Save user message to Firestore
        if st.session_state.active_session_id:
            save_message(st.session_state.active_session_id, "user", prompt)

        # Generate and display AI response
        with st.chat_message("assistant"):
            with st.spinner("Retrieving answers..."):
                try:
                    result = ask_question(st.session_state.qa_chain, prompt)
                    answer = result["answer"]
                    sources = result["sources"]
                    
                    st.markdown(answer)
                    _render_sources(sources)
                        
                    st.session_state.chat_display.append({
                        "role": "assistant", 
                        "content": answer,
                        "sources": sources
                    })

                    # Save AI message to Firestore
                    if st.session_state.active_session_id:
                        save_message(st.session_state.active_session_id, "assistant", answer)
                except Exception as e:
                    st.error(f"Error: {e}")

# ── TAB 2: Notes Generation ──────────────────────────────────
with tab_notes:
    st.header("Structured Study Notes")
    
    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("Generate Notes", type="primary"):
            with st.spinner("Analyzing document and generating structured notes..."):
                try:
                    notes_obj = generate_document_notes(st.session_state.raw_chunks)
                    st.session_state.generated_notes = notes_obj.to_display_text()
                except Exception as e:
                    st.error(f"Failed to generate notes: {e}")
    
    if st.session_state.generated_notes:
        st.markdown(st.session_state.generated_notes)
        st.download_button(
            label="Download Notes (.txt)",
            data=st.session_state.generated_notes,
            file_name="leximind_notes.txt",
            mime="text/plain"
        )

# ── TAB 3: MCQ Generation ────────────────────────────────────
with tab_mcq:
    st.header("Generate Multiple Choice Questions")
    
    topic = st.text_input("Specific topic to focus on (leave blank for general):", "")
    
    if st.button("Generate MCQs", type="primary"):
        with st.spinner("Crafting questions and distractors..."):
            try:
                # If topic is empty, ask for general questions
                query_topic = topic if topic else "Main concepts of the document"
                mcq_obj = generate_mcqs(st.session_state.raw_chunks, query_topic)
                st.session_state.generated_mcqs = mcq_obj.to_display_text()
            except Exception as e:
                st.error(f"Failed to generate MCQs: {e}")
                
    if st.session_state.generated_mcqs:
        st.markdown(st.session_state.generated_mcqs)
        st.download_button(
            label="Download MCQs (.txt)",
            data=st.session_state.generated_mcqs,
            file_name="leximind_mcqs.txt",
            mime="text/plain"
        )

# ── TAB 4: Interview Question Generation ─────────────────────
with tab_interview:
    st.header("Generate Interview Questions")
    
    role = st.text_input("Target Job Role:", value="Software Engineer")
    
    if st.button("Generate Interview Qs", type="primary"):
        with st.spinner(f"Preparing interview questions for {role}..."):
            try:
                iq_obj = generate_interview_questions(st.session_state.raw_chunks, role)
                st.session_state.generated_interview_qs = iq_obj.to_display_text()
            except Exception as e:
                st.error(f"Failed to generate interview questions: {e}")
                
    if st.session_state.generated_interview_qs:
        st.markdown(st.session_state.generated_interview_qs)
        st.download_button(
            label="Download Interview Prep (.txt)",
            data=st.session_state.generated_interview_qs,
            file_name="leximind_interview_prep.txt",
            mime="text/plain"
        )
