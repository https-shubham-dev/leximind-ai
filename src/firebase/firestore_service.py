"""
firestore_service.py — Database Management for LexiMind
=======================================================

PURPOSE:
    To manage all database operations (CRUD) for the LexiMind application 
    using Google Cloud Firestore. This ensures multi-tenant data isolation, 
    persistent chat histories, and scalable document tracking.

FIRESTORE VS RELATIONAL DATABASES (SQL):
    Firestore is a NoSQL document database. 
    Instead of Tables and Rows, it uses Collections and Documents.
    
    Java Analogy:
        SQL = List<List<Object>> (Rigid tabular data)
        Firestore = Map<String, Map<String, Object>> (Flexible nested JSON)
        
    Why we use it: Real-time sync, massive scalability, and native integration 
    with Firebase Auth.

COLLECTION ARCHITECTURE:
    1. users         → Tracks who signed up.
    2. documents     → Tracks metadata for uploaded PDFs (files stay on disk).
    3. chatSessions  → Tracks the start of a conversation about a specific PDF.
    4. messages      → Sub-collection or top-level collection tracking chat Q&A.

INTERVIEW Q & A (For HCL):
    Q: "How do you ensure a user cannot see another user's documents?"
    A: "In the backend Firestore queries, I strictly filter by `userId == current_uid`. 
       Since we are using the Admin SDK, security rules are bypassed, so the 
       backend Python code is responsible for multi-tenant data isolation."

EXECUTION FLOW:
    E.g., Saving a chat message:
    1. Streamlit receives user input.
    2. Calls `save_message(session_id, "user", content)`
    3. Admin SDK connects to Firestore.
    4. Creates a new Document in the `messages` collection.
    5. Returns the message ID.
"""

from google.cloud import firestore
from firebase_admin import firestore as firebase_firestore
from datetime import datetime, timezone
import uuid

from src.logger import get_logger

logger = get_logger(__name__)

# Initialize db client lazily so it doesn't break if imported before Firebase init
_db = None

def get_db() -> firestore.Client:
    """Returns the Firestore client singleton."""
    global _db
    if _db is None:
        _db = firebase_firestore.client()
    return _db

# ──────────────────────────────────────────────────────────
# Users Collection
# ──────────────────────────────────────────────────────────

def create_user_profile(uid: str, name: str, email: str) -> None:
    """
    Creates a user profile in Firestore after successful Auth registration.
    
    Args:
        uid: The Firebase Auth UID.
        name: User's display name.
        email: User's email address.
    """
    try:
        db = get_db()
        doc_ref = db.collection("users").document(uid)
        doc_ref.set({
            "uid": uid,
            "name": name,
            "email": email,
            "createdAt": firestore.SERVER_TIMESTAMP
        })
        logger.info(f"Firestore profile created for user: {uid}")
    except Exception as e:
        logger.error(f"Failed to create user profile in Firestore: {e}")
        raise RuntimeError(f"Database error while saving profile: {e}")

# ──────────────────────────────────────────────────────────
# Documents Collection
# ──────────────────────────────────────────────────────────

def create_document_record(user_id: str, file_name: str, file_path: str) -> str:
    """
    Saves metadata about an uploaded PDF into Firestore.
    
    Why: The actual PDF binary is saved to the local disk (or Cloud Storage),
    but we need Firestore to remember WHO owns it and WHERE it is.
    
    Args:
        user_id: The owner's UID.
        file_name: Original PDF name.
        file_path: Local path where the PDF is stored.
        
    Returns:
        str: The generated Document ID.
    """
    try:
        db = get_db()
        doc_id = str(uuid.uuid4())
        
        doc_ref = db.collection("documents").document(doc_id)
        doc_ref.set({
            "documentId": doc_id,
            "userId": user_id,
            "fileName": file_name,
            "filePath": file_path,
            "uploadedAt": firestore.SERVER_TIMESTAMP,
            "status": "PROCESSED"
        })
        
        logger.info(f"Document record {doc_id} created for user {user_id}")
        return doc_id
        
    except Exception as e:
        logger.error(f"Firestore error creating document record: {e}")
        raise RuntimeError("Failed to save document metadata.")


def get_documents_by_user(user_id: str) -> list:
    """
    Retrieves all documents belonging to a specific user.
    This enforces multi-tenant isolation.
    """
    try:
        db = get_db()
        # Querying with a strict equality filter acts as our security layer
        # Note: We sort in Python to avoid requiring a manual Firestore Composite Index
        docs = db.collection("documents").where("userId", "==", user_id).stream()
        
        doc_list = [doc.to_dict() for doc in docs]
        # Sort descending by uploadedAt
        doc_list.sort(key=lambda x: str(x.get("uploadedAt") or ""), reverse=True)
        return doc_list
    except Exception as e:
        logger.error(f"Error fetching documents for user {user_id}: {e}")
        # Return empty list on failure so UI doesn't completely crash, just shows no docs
        return []


def delete_document(document_id: str, user_id: str) -> bool:
    """
    Deletes a document record from Firestore.
    Validates ownership before deleting.
    """
    try:
        db = get_db()
        doc_ref = db.collection("documents").document(document_id)
        doc_snap = doc_ref.get()
        
        if not doc_snap.exists:
            raise ValueError("Document not found.")
            
        if doc_snap.to_dict().get("userId") != user_id:
            raise PermissionError("You do not have permission to delete this document.")
            
        doc_ref.delete()
        logger.info(f"Document {document_id} deleted successfully.")
        return True
    except Exception as e:
        logger.error(f"Failed to delete document {document_id}: {e}")
        raise

# ──────────────────────────────────────────────────────────
# Chat Sessions & Messages Collections
# ──────────────────────────────────────────────────────────

def create_chat_session(user_id: str, document_id: str) -> str:
    """
    Creates a new chat session when a user starts talking about a document.
    """
    try:
        db = get_db()
        session_id = str(uuid.uuid4())
        
        db.collection("chatSessions").document(session_id).set({
            "sessionId": session_id,
            "userId": user_id,
            "documentId": document_id,
            "createdAt": firestore.SERVER_TIMESTAMP
        })
        
        logger.info(f"Started new chat session {session_id} for doc {document_id}")
        return session_id
    except Exception as e:
        logger.error(f"Failed to create chat session: {e}")
        raise


def save_message(session_id: str, role: str, content: str) -> None:
    """
    Saves a single message (User or AI) to the Firestore session.
    
    Args:
        session_id: The active chat session ID.
        role: "user" or "assistant".
        content: The text content of the message.
    """
    try:
        db = get_db()
        msg_id = str(uuid.uuid4())
        
        # We store messages in a top-level collection linked by sessionId.
        # Alternatively, could be a sub-collection: chatSessions/{sessionId}/messages
        db.collection("messages").document(msg_id).set({
            "messageId": msg_id,
            "sessionId": session_id,
            "role": role,
            "content": content,
            "timestamp": firestore.SERVER_TIMESTAMP
        })
        logger.debug(f"Saved {role} message to session {session_id}")
    except Exception as e:
        logger.error(f"Failed to save message to Firestore: {e}")
        # We don't raise here; if a message fails to save, we shouldn't 
        # break the active Streamlit UI chat, just log the error.


def get_chat_history(session_id: str) -> list:
    """
    Retrieves the chronological chat history for a session.
    Used to rebuild the LangChain memory when resuming a chat.
    """
    try:
        db = get_db()
        # Order by timestamp ascending to rebuild conversation naturally
        # Note: Sorted in Python to bypass Firestore Composite Index requirement
        msgs = db.collection("messages").where("sessionId", "==", session_id).stream()
                 
        msg_list = [msg.to_dict() for msg in msgs]
        msg_list.sort(key=lambda x: str(x.get("timestamp") or ""))
        return msg_list
    except Exception as e:
        logger.error(f"Failed to retrieve chat history for {session_id}: {e}")
        return []
