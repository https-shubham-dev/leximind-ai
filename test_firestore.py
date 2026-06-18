"""
test_firestore.py
=================
A temporary standalone script to verify Firestore CRUD operations:
- Fetching user
- Creating document records
- Creating chat sessions
- Saving/Reading chat messages
"""

from src.firebase.firebase_config import init_firebase
from src.firebase.firestore_service import (
    get_db,
    create_document_record,
    create_chat_session,
    save_message,
    get_chat_history
)
import time

def run_firestore_test():
    print("--------------------------------------------------")
    print("[START] Starting Firestore Integration Test")
    print("--------------------------------------------------")

    # 1. Initialize Firebase
    print("\n[1/5] Initializing Firebase Admin SDK...")
    try:
        is_initialized = init_firebase()
        if not is_initialized:
            print("[FAILED]: Firebase initialization returned False.")
            return
        print("[SUCCESS]: Firebase initialized successfully.")
    except Exception as e:
        print(f"[ERROR] initializing Firebase: {e}")
        return

    # 2. Find the test user
    print("\n[2/5] Locating test user in Firestore...")
    test_email = "test123@example.com"
    test_uid = None
    
    try:
        db = get_db()
        users_ref = db.collection("users").where("email", "==", test_email).stream()
        for user_doc in users_ref:
            test_uid = user_doc.to_dict().get("uid")
            break
            
        if not test_uid:
            print(f"[FAILED]: Could not find user with email {test_email}. Did you run test_auth.py?")
            return
            
        print(f"[SUCCESS]: Found test user! UID: {test_uid}")
    except Exception as e:
        print(f"[ERROR] while fetching user: {e}")
        return

    # 3. Create Document Record
    print("\n[3/5] Creating document record for 'DBMS.pdf'...")
    try:
        doc_id = create_document_record(
            user_id=test_uid,
            file_name="DBMS.pdf",
            file_path="uploads/DBMS.pdf"
        )
        print(f"[SUCCESS]: Document created! Document ID: {doc_id}")
    except Exception as e:
        print(f"[ERROR] creating document: {e}")
        return

    # 4. Create Chat Session
    print("\n[4/5] Creating chat session...")
    try:
        session_id = create_chat_session(
            user_id=test_uid,
            document_id=doc_id
        )
        print(f"[SUCCESS]: Chat session created! Session ID: {session_id}")
    except Exception as e:
        print(f"[ERROR] creating chat session: {e}")
        return

    # 5. Save and Read Messages
    print("\n[5/5] Saving message and reading history...")
    try:
        # Save message
        print("   -> Saving message: 'What is normalization?'")
        save_message(
            session_id=session_id,
            role="user",
            content="What is normalization?"
        )
        
        # Adding a tiny sleep to ensure Firebase timestamp strictly orders it
        # (Though we only have 1 message here)
        time.sleep(1)
        
        # Save an AI response to test sorting
        print("   -> Saving message: 'Normalization is the process of organizing data...'")
        save_message(
            session_id=session_id,
            role="assistant",
            content="Normalization is the process of organizing data to reduce redundancy."
        )
        
        time.sleep(1) # wait for Firestore indexing (usually instant, but good for test consistency)
        
        # Read history
        print("   -> Fetching chat history from Firestore...")
        history = get_chat_history(session_id)
        
        print("\n[SUCCESS]: Retrieved Chat History:")
        for idx, msg in enumerate(history, 1):
            role = msg.get('role').upper()
            content = msg.get('content')
            print(f"   Message {idx}: [{role}] {content}")
            
    except Exception as e:
        print(f"[ERROR] during message save/read: {e}")
        return

    print("\n[DONE] ALL FIRESTORE TESTS PASSED!")


if __name__ == "__main__":
    run_firestore_test()
