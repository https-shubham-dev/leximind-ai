"""
auth_service.py — Firebase Authentication Service
=================================================

PURPOSE:
    To handle user registration, secure login, and session management 
    using Firebase Authentication.

THE "STREAMLIT + FIREBASE ADMIN" DILEMMA:
    Streamlit runs purely on the server. The Firebase Admin SDK is 
    designed to manage users (create, delete, verify tokens), but it 
    does NOT have a method to log a user in with Email and Password!
    (e.g., there is no `signInWithEmailAndPassword` in the Python Admin SDK).

    Why? Because "logging in" is a client-side concept. Servers shouldn't
    "log in" as a user; they verify tokens sent by clients.

THE SOLUTION (The REST API Hack):
    To achieve a full login flow entirely in Python, we must bypass the 
    Admin SDK for the actual "Login" action and instead make a direct 
    HTTP REST call to Google's Identity Toolkit API. 
    
    1. We send Email/Password to Google's REST endpoint.
    2. Google returns an ID Token and the User's UID.
    3. We store this UID in Streamlit's `st.session_state`.

HOW IT INTERACTS WITH OTHER FILES:
    - Depends on `firebase_config.py` (App must be initialized first).
    - `app.py` will import these functions to build the Login UI.

INTERVIEW Q & A (For HCL):
    Q: "How does Authentication work internally in your application?"
    A: "For registration, I use the Firebase Admin SDK to securely create 
       user records. For login, since the Admin SDK lacks a signIn method, 
       I implemented a direct REST API call to the Firebase Identity Toolkit 
       using the Web API Key. Upon success, the user's UID is cached in 
       Streamlit's session_state, creating a persistent session until logout."
"""

import os
import time
import requests
from firebase_admin import auth
from firebase_admin.exceptions import FirebaseError
from src.logger import get_logger

logger = get_logger(__name__)

# ──────────────────────────────────────────────────────────
# Login Attempt Rate Limiting
# ──────────────────────────────────────────────────────────
# Tracks failed login attempts per email.
# Structure: {email: [timestamp, timestamp, ...]}
# Resets on server restart — acceptable for a prototype.
# In production, store this in Redis or Firestore.
_login_attempts: dict[str, list[float]] = {}
_MAX_ATTEMPTS = 5
_WINDOW_SECONDS = 600    # 10 minutes
_LOCKOUT_SECONDS = 60    # 1 minute lockout


def _check_rate_limit(email: str) -> tuple[bool, int]:
    """Check if an email is currently rate-limited.
    Returns (is_locked, seconds_remaining)."""
    email = email.lower().strip()
    attempts = _login_attempts.get(email, [])
    now = time.time()

    # Clean old attempts outside the window
    attempts = [t for t in attempts if now - t < _WINDOW_SECONDS]
    _login_attempts[email] = attempts

    if len(attempts) >= _MAX_ATTEMPTS:
        most_recent = max(attempts)
        elapsed = now - most_recent
        if elapsed < _LOCKOUT_SECONDS:
            remaining = int(_LOCKOUT_SECONDS - elapsed)
            return True, remaining
        # Lockout expired, clear attempts
        _login_attempts[email] = []
    return False, 0


def _record_failed_attempt(email: str) -> None:
    """Record a failed login attempt for rate limiting."""
    email = email.lower().strip()
    if email not in _login_attempts:
        _login_attempts[email] = []
    _login_attempts[email].append(time.time())


def _clear_attempts(email: str) -> None:
    """Clear failed attempts after a successful login."""
    email = email.lower().strip()
    _login_attempts.pop(email, None)

def create_user(email: str, password: str, display_name: str) -> dict:
    """
    Registers a new user in Firebase Authentication.
    Email is normalized (lowercased, trimmed) before the call.
    """
    email = email.lower().strip()
    display_name = display_name.strip()

    try:
        user_record = auth.create_user(
            email=email,
            password=password,
            display_name=display_name
        )
        logger.info(f"New user created: {user_record.uid}")
        
        return {
            "success": True, 
            "uid": user_record.uid, 
            "email": email, 
            "name": display_name
        }
        
    except FirebaseError as e:
        logger.error(f"Registration failed for email (hashed): {hash(email)}")
        error_msg = str(e)
        if "EMAIL_EXISTS" in error_msg:
            raise ValueError("An account with this email already exists.")
        if "WEAK_PASSWORD" in error_msg:
            raise ValueError("Password is too weak. Use at least 6 characters.")
        raise ValueError(f"Registration failed. Please try again.")


def login_user(email: str, password: str) -> dict:
    """
    Authenticates via the Firebase Identity Toolkit REST API.
    Enforces rate limiting: 5 failed attempts per email in 10 minutes
    triggers a 60-second lockout.
    """
    email = email.lower().strip()

    # Rate limit check
    is_locked, remaining = _check_rate_limit(email)
    if is_locked:
        logger.warning(f"Rate-limited login attempt for: {hash(email)}")
        raise ValueError(f"Too many attempts. Try again in {remaining} seconds.")

    web_api_key = os.getenv("FIREBASE_WEB_API_KEY")
    if not web_api_key or web_api_key == "your_firebase_web_api_key_here":
        logger.error("FIREBASE_WEB_API_KEY not configured.")
        raise ValueError(
            "Server configuration error. Contact the administrator."
        )

    request_url = f"https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key={web_api_key}"
    payload = {
        "email": email,
        "password": password,
        "returnSecureToken": True
    }
    
    try:
        response = requests.post(request_url, json=payload)
        response.raise_for_status()
        
        data = response.json()
        uid = data.get("localId")
        id_token = data.get("idToken")
        
        admin_user_record = auth.get_user(uid)
        display_name = admin_user_record.display_name or email.split('@')[0]
        
        # Successful login — clear any tracked failed attempts
        _clear_attempts(email)
        logger.info(f"Login successful: {uid}")
        
        return {
            "success": True,
            "uid": uid,
            "id_token": id_token,
            "email": email,
            "name": display_name
        }
        
    except requests.exceptions.HTTPError:
        # Record the failed attempt for rate limiting
        _record_failed_attempt(email)
        logger.info(f"Failed login attempt for: {hash(email)}")

        try:
            error_details = response.json()
            error_message = error_details.get("error", {}).get("message", "")
            if error_message == "USER_DISABLED":
                raise ValueError("This account has been disabled.")
        except ValueError as ve:
            raise ve
        except Exception:
            pass

        # Generic message — never reveal whether the email exists
        raise ValueError("Email or password is incorrect.")
            
    except ValueError as ve:
        raise ve
    except Exception as e:
        logger.error(f"Unexpected login error: {type(e).__name__}")
        raise ValueError("Something went wrong. Please try again.")


def logout_user(session_state) -> None:
    """
    Clears the active session state to log the user out.
    
    Args:
        session_state: The Streamlit st.session_state object.
    """
    if "user" in session_state:
        del session_state["user"]
    logger.info("User logged out and session cleared.")


def get_current_user(session_state) -> dict:
    """
    Retrieves the currently logged-in user from Streamlit's session state.
    
    Args:
        session_state: The Streamlit st.session_state object.
        
    Returns:
        dict: The user object if logged in, None otherwise.
    """
    return session_state.get("user", None)
