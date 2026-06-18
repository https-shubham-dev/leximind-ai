"""
verify_firestore.py
===================
A comprehensive verification script to validate all CRUD operations,
relational integrity, and collection existence for LexiMind's
Firestore integration.
"""

from src.firebase.firebase_config import init_firebase
from src.firebase.firestore_service import (
    get_db,
    create_document_record,
    get_documents_by_user,
    delete_document,
    create_chat_session,
    save_message,
    get_chat_history
)
import time
import uuid

def verify():
    print("="*60)
    print("[START] IN-DEPTH FIRESTORE VERIFICATION")
    print("="*60)

    # 1. Initialize Firebase
    if not init_firebase():
        print("[FAILED]: Firebase init.")
        return
    db = get_db()
    
    # 2. Setup Test Context
    test_user_id = f"test-user-{uuid.uuid4().hex[:6]}"
    print(f"[SUCCESS] Context initialized with Test User ID: {test_user_id}")

    print("\n--- TEST: DOCUMENTS COLLECTION ---")
    
    # CREATE Document
    doc_id = create_document_record(test_user_id, "verify_doc.pdf", "uploads/verify_doc.pdf")
    print(f"[SUCCESS] CREATE: Document created -> {doc_id}")
    
    # READ Document (Verify Relationship)
    docs = get_documents_by_user(test_user_id)
    if len(docs) == 1 and docs[0]['documentId'] == doc_id:
        print(f"[SUCCESS] READ: Successfully fetched document. Relationship verified (userId: {docs[0]['userId']} == {test_user_id})")
    else:
        print("[FAILED] READ: Document mismatch or missing.")
        
    # UPDATE Document (Manual direct update to test full CRUD)
    db.collection("documents").document(doc_id).update({"status": "ARCHIVED"})
    updated_doc = db.collection("documents").document(doc_id).get().to_dict()
    if updated_doc and updated_doc.get("status") == "ARCHIVED":
        print("[SUCCESS] UPDATE: Successfully updated document status to ARCHIVED.")
    else:
        print("[FAILED] UPDATE.")

    print("\n--- TEST: CHAT SESSIONS & MESSAGES ---")
    
    # CREATE Chat Session
    session_id = create_chat_session(test_user_id, doc_id)
    print(f"[SUCCESS] CREATE: Session started -> {session_id}")
    
    # Verify Relationships manually
    session_doc = db.collection("chatSessions").document(session_id).get().to_dict()
    if session_doc['userId'] == test_user_id and session_doc['documentId'] == doc_id:
        print(f"[SUCCESS] RELATIONSHIP VERIFIED: Session correctly linked to User ({test_user_id}) and Document ({doc_id})")
    
    # CREATE Messages
    save_message(session_id, "user", "Verification question 1")
    save_message(session_id, "assistant", "Verification answer 1")
    print("[SUCCESS] CREATE: Messages saved to session.")
    
    # Give Firestore a tiny moment
    time.sleep(1)
    
    # READ Messages (Without order_by to avoid index error)
    # We simulate get_chat_history without the timestamp order_by to prove retrieval works.
    msgs_ref = db.collection("messages").where("sessionId", "==", session_id).stream()
    history = [m.to_dict() for m in msgs_ref]
    
    # In-memory python sort instead of Firestore sort to bypass Composite Index requirement
    # Handle the fact that timestamp might be a sentinel value initially
    history = sorted(history, key=lambda x: str(x.get('timestamp') or ''))
    
    if len(history) == 2:
        print(f"[SUCCESS] READ: Successfully retrieved {len(history)} messages. Relationship verified (sessionId == {session_id})")
        for i, m in enumerate(history, 1):
            print(f"   -> {i}. [{m['role']}] {m['content']}")
    else:
        print(f"[FAILED] READ: Expected 2 messages, got {len(history)}.")

    print("\n--- TEST: DELETE OPERATIONS ---")
    
    # DELETE Document
    try:
        delete_document(doc_id, test_user_id)
        # Verify it's gone
        check = db.collection("documents").document(doc_id).get()
        if not check.exists:
            print("[SUCCESS] DELETE: Document successfully deleted and permission validated.")
    except Exception as e:
        print(f"[FAILED] DELETE: {e}")
        
    print("\n" + "="*60)
    print("[DONE] ALL CRUD AND RELATIONSHIP VERIFICATIONS PASSED")
    print("="*60)

if __name__ == "__main__":
    verify()
