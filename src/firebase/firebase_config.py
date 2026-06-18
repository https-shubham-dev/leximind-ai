"""
firebase_config.py — Firebase Admin SDK Initialization
======================================================

PURPOSE:
    To securely initialize the Firebase Admin SDK using the private
    key JSON file, enabling our Python backend to communicate with 
    Firebase Authentication and Firestore.

WHY FIREBASE ADMIN SDK?
    Firebase has two types of SDKs:
    1. Client SDKs (JavaScript, Android, iOS): Runs on the user's device.
    2. Admin SDKs (Python, Node.js, Java): Runs on a trusted server.
    
    Since Streamlit is a Python backend running on a server, we MUST
    use the Admin SDK. The Admin SDK bypasses client security rules
    and acts with full administrative privileges over the project.
    This is why `firebase-adminsdk.json` must NEVER be leaked.

HOW IT WORKS INTERNALLY (Singleton Pattern):
    Streamlit runs scripts from top to bottom on every user interaction.
    If we call `firebase_admin.initialize_app()` every time, Firebase
    will throw a `ValueError: The default Firebase app already exists`.
    
    To fix this, we check if the app exists first:
    `if not firebase_admin._apps:` 
    This acts as a Singleton pattern, ensuring Firebase only spins up once.

INTERVIEW Q & A (For HCL):
    Q: "Why did you use the Admin SDK instead of the Web SDK?"
    A: "Because Streamlit executes server-side Python. The Admin SDK 
       allows us to securely manage users and databases from our backend
       without exposing logic to the client. It also allows us to verify 
       auth tokens natively in Python."

EXECUTION FLOW:
    app.py (or any service) imports `init_firebase()`
        ↓
    Checks if `firebase-admin._apps` is empty
        ↓
    Loads credentials from `FIREBASE_CREDENTIALS_PATH` in `.env`
        ↓
    Initializes the Firebase App
        ↓
    Returns True (ready for Auth/Firestore services to use)
"""

import os
import firebase_admin
from firebase_admin import credentials
from dotenv import load_dotenv
from src.logger import get_logger

# Initialize logger
logger = get_logger(__name__)

# Load environment variables
load_dotenv()

def init_firebase() -> bool:
    """
    Initializes the Firebase Admin SDK singleton.
    
    Returns:
        bool: True if initialization succeeds or already exists, False otherwise.
        
    Raises:
        FileNotFoundError: If the credentials file is missing.
    """
    # 1. Singleton Check: Has Streamlit already initialized Firebase in a previous run?
    if firebase_admin._apps:
        logger.debug("Firebase App already initialized. Reusing existing instance.")
        return True

    # 2. Path Resolution
    cred_path = os.getenv("FIREBASE_CREDENTIALS_PATH")
    if not cred_path:
        logger.error("FIREBASE_CREDENTIALS_PATH not found in environment.")
        raise ValueError("Missing FIREBASE_CREDENTIALS_PATH in .env")

    # Ensure the path is absolute or resolves correctly relative to the project root
    if not os.path.exists(cred_path):
        logger.error(f"Firebase credentials file not found at: {cred_path}")
        raise FileNotFoundError(
            f"Could not find Firebase credentials at '{cred_path}'. "
            "Please ensure you downloaded the JSON key from Firebase Console."
        )

    try:
        # 3. Load Credentials
        logger.info(f"Loading Firebase credentials from {cred_path}...")
        cred = credentials.Certificate(cred_path)
        
        # 4. Initialize App
        firebase_admin.initialize_app(cred)
        logger.info("🔥 Firebase Admin SDK successfully initialized!")
        return True
        
    except Exception as e:
        logger.error(f"Failed to initialize Firebase Admin SDK: {e}", exc_info=True)
        return False
