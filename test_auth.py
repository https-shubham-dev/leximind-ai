"""
test_auth.py
============
A temporary standalone script to verify Firebase Initialization,
Authentication (Admin SDK), and Firestore (profile creation)
are working securely and correctly.
"""

from src.firebase.firebase_config import init_firebase
from src.firebase.auth_service import create_user
from src.firebase.firestore_service import create_user_profile

def run_test():
    print("--------------------------------------------------")
    print("[START] Starting Firebase Authentication Test")
    print("--------------------------------------------------")

    # 1. Initialize Firebase Admin SDK
    print("\n[1/3] Initializing Firebase Admin SDK...")
    try:
        is_initialized = init_firebase()
        if not is_initialized:
            print("[FAILED]: Firebase initialization returned False.")
            return
        print("[SUCCESS]: Firebase initialized successfully.")
    except Exception as e:
        print(f"[ERROR] initializing Firebase: {e}")
        return

    # 2. Test Data
    test_name = "Test User"
    test_email = "test123@example.com"
    test_password = "Test@12345"
    uid = None

    # 3. Create User in Firebase Auth
    print(f"\n[2/3] Attempting to create user ({test_email})...")
    try:
        user_result = create_user(test_email, test_password, test_name)
        uid = user_result["uid"]
        
        print("[SUCCESS]: User created in Firebase Authentication!")
        print("   -> Name :", user_result["name"])
        print("   -> Email:", user_result["email"])
        print("   -> UID  :", uid)
        
    except ValueError as ve:
        # Gracefully handle the custom ValueError we throw in auth_service.py
        if "already registered" in str(ve).lower() or "email_exists" in str(ve).lower():
            print(f"[NOTICE]: {test_email} already exists in Firebase Auth.")
            print("   We will skip profile creation to prevent overwriting.")
            return
        else:
            print(f"[VALIDATION ERROR]: {ve}")
            return
    except Exception as e:
        print(f"[UNEXPECTED ERROR] during Auth: {e}")
        return

    # 4. Create User Profile in Firestore
    print("\n[3/3] Attempting to create Firestore profile...")
    if uid:
        try:
            create_user_profile(uid=uid, name=test_name, email=test_email)
            print("[SUCCESS]: Firestore profile created successfully!")
            
            print("\n[DONE] ALL TESTS PASSED! Firebase Auth & Firestore are fully connected.")
        except Exception as e:
            print(f"[ERROR] creating Firestore profile: {e}")

if __name__ == "__main__":
    run_test()
