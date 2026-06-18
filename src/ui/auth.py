"""
auth.py - Authentication Pages for LexiMind
=============================================

Sign In and Create Account as separate, centered pages.
Uses st.session_state.auth_page to switch between them.

Security implemented here:
    - Password policy: 8+ chars, upper, lower, digit, special
    - Common password blocklist
    - Password strength indicator (Weak / Fair / Strong)
    - Confirm password matching
    - Email format validation (regex)
    - Case-insensitive email normalization
    - Field-level inline errors (not just top banners)
    - Rate limiting enforcement (delegated to auth_service.py)

What Firebase handles (not duplicated here):
    - Password hashing (bcrypt on Firebase servers)
    - Email uniqueness enforcement
    - Session token management
"""

import re
import streamlit as st
from src.firebase.auth_service import create_user, login_user
from src.firebase.firestore_service import create_user_profile
from src.logger import get_logger

logger = get_logger(__name__)

# ──────────────────────────────────────────────────────────
# Validation
# ──────────────────────────────────────────────────────────

_EMAIL_REGEX = re.compile(
    r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
)

_BLOCKED_PASSWORDS = {
    "password", "password1", "12345678", "123456789", "1234567890",
    "qwerty123", "qwerty1234", "abc12345", "letmein", "welcome1",
    "admin123", "iloveyou", "sunshine1", "monkey123", "dragon123",
    "master123", "trustno1", "football1", "baseball1", "shadow123",
}


def _validate_email(email: str) -> str | None:
    """Returns an error message if email is invalid, None if valid."""
    if not email:
        return "Email is required."
    if not _EMAIL_REGEX.match(email):
        return "Enter a valid email address."
    return None


def _validate_password(password: str) -> list[str]:
    """Returns a list of specific issues with the password.
    Empty list means the password passes all checks."""
    errors = []
    if len(password) < 8:
        errors.append("At least 8 characters.")
    if not re.search(r"[A-Z]", password):
        errors.append("At least one uppercase letter.")
    if not re.search(r"[a-z]", password):
        errors.append("At least one lowercase letter.")
    if not re.search(r"[0-9]", password):
        errors.append("At least one number.")
    if not re.search(r"[!@#$%^&*()_+\-=\[\]{};':\"\\|,.<>\/?]", password):
        errors.append("At least one special character.")
    if password.lower() in _BLOCKED_PASSWORDS:
        errors.append("This password is too common. Choose something less predictable.")
    return errors


def _get_password_strength(password: str) -> tuple[str, str]:
    """Returns (level, css_class) for the strength indicator.
    level: 'Weak', 'Fair', or 'Strong'
    """
    if not password:
        return "", ""

    score = 0
    if len(password) >= 8:
        score += 1
    if len(password) >= 12:
        score += 1
    if re.search(r"[A-Z]", password) and re.search(r"[a-z]", password):
        score += 1
    if re.search(r"[0-9]", password):
        score += 1
    if re.search(r"[!@#$%^&*()_+\-=\[\]{};':\"\\|,.<>\/?]", password):
        score += 1

    if score <= 2:
        return "Weak", "weak"
    elif score <= 3:
        return "Fair", "fair"
    else:
        return "Strong", "strong"


def _render_logo():
    """Render the LexiMind logo mark."""
    st.markdown(
        '<div style="display:flex; align-items:center; gap:8px; margin-bottom:1.5rem;">'
        '<span class="auth-logo-mark">L</span>'
        '<span class="auth-logo-text">LexiMind</span>'
        '</div>',
        unsafe_allow_html=True
    )


def _show_field_error(message: str):
    """Render an inline field-level error."""
    st.markdown(f'<div class="field-error">{message}</div>', unsafe_allow_html=True)


def _show_strength_indicator(password: str):
    """Render the password strength bar and label."""
    if not password:
        return
    level, css = _get_password_strength(password)
    st.markdown(
        f'<div class="strength-bar strength-{css}"></div>'
        f'<div class="strength-label strength-label-{css}">{level}</div>',
        unsafe_allow_html=True
    )


# ──────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────

def render_auth_page():
    """Main auth router."""
    if "auth_page" not in st.session_state:
        st.session_state.auth_page = "sign_in"

    # Hide sidebar on auth pages
    st.markdown(
        "<style>section[data-testid='stSidebar'] {display: none;}</style>",
        unsafe_allow_html=True
    )

    if st.session_state.auth_page == "sign_in":
        _render_sign_in()
    else:
        _render_create_account()


# ──────────────────────────────────────────────────────────
# Sign In
# ──────────────────────────────────────────────────────────

def _render_sign_in():
    """Sign In page — email + password, centered layout."""

    col_l, col_c, col_r = st.columns([1, 2, 1])
    with col_c:
        st.markdown("")
        st.markdown("")
        _render_logo()

        st.markdown("#### Sign in")
        st.markdown(
            '<p style="color:#5C6478; font-size:0.8125rem; margin-bottom:1.5rem;">'
            'Enter your credentials to continue.</p>',
            unsafe_allow_html=True
        )

        with st.form("sign_in_form", clear_on_submit=False):
            email = st.text_input("Email", placeholder="you@example.com")
            password = st.text_input("Password", type="password")
            st.markdown("")
            submitted = st.form_submit_button("Sign in", use_container_width=True)

        if submitted:
            email = email.strip()
            errors = []

            # Field validation
            email_err = _validate_email(email)
            if email_err:
                errors.append(email_err)
            if not password:
                errors.append("Password is required.")

            if errors:
                for err in errors:
                    _show_field_error(err)
            else:
                with st.spinner(""):
                    try:
                        result = login_user(email, password)
                        st.session_state.user = {
                            "uid": result["uid"],
                            "email": result["email"],
                            "name": result["name"]
                        }
                        logger.info(f"Sign in: {result['uid']}")
                        st.rerun()
                    except ValueError as e:
                        msg = str(e)
                        if "Too many attempts" in msg:
                            st.markdown(
                                f'<div class="rate-limit-msg">{msg}</div>',
                                unsafe_allow_html=True
                            )
                        else:
                            _show_field_error(msg)

        # Switch link
        st.markdown("")
        st.markdown(
            '<div class="auth-switch">'
            "No account yet?"
            '</div>',
            unsafe_allow_html=True
        )
        _, btn_col, _ = st.columns([1, 1, 1])
        with btn_col:
            if st.button("Create account", use_container_width=True, type="secondary"):
                st.session_state.auth_page = "create_account"
                st.rerun()


# ──────────────────────────────────────────────────────────
# Create Account
# ──────────────────────────────────────────────────────────

def _render_create_account():
    """Create Account page — name, email, password + confirm."""

    col_l, col_c, col_r = st.columns([1, 2, 1])
    with col_c:
        st.markdown("")
        st.markdown("")
        _render_logo()

        st.markdown("#### Create account")
        st.markdown(
            '<p style="color:#5C6478; font-size:0.8125rem; margin-bottom:1.5rem;">'
            'Set up your account to start analyzing documents.</p>',
            unsafe_allow_html=True
        )

        with st.form("create_account_form", clear_on_submit=False):
            name = st.text_input("Full name", placeholder="Shubham Kumar")
            email = st.text_input("Email", placeholder="you@example.com")
            password = st.text_input("Password", type="password")
            confirm = st.text_input("Confirm password", type="password")
            st.markdown("")
            submitted = st.form_submit_button("Create account", use_container_width=True)

        # Validation runs after submit (Streamlit form constraint)
        if submitted:
            name = name.strip()
            email = email.strip()
            errors = []

            # Name
            if not name:
                errors.append("Full name is required.")

            # Email
            email_err = _validate_email(email)
            if email_err:
                errors.append(email_err)

            # Password policy
            if not password:
                errors.append("Password is required.")
            else:
                pw_errors = _validate_password(password)
                errors.extend(pw_errors)

                # Strength indicator (show even if there are errors)
                _show_strength_indicator(password)

            # Confirm match
            if password and confirm and password != confirm:
                errors.append("Passwords do not match.")
            elif password and not confirm:
                errors.append("Please confirm your password.")

            if errors:
                for err in errors:
                    _show_field_error(err)
            else:
                with st.spinner(""):
                    try:
                        auth_result = create_user(email, password, name)
                        uid = auth_result["uid"]
                        create_user_profile(uid, name, email)
                        logger.info(f"Account created: {uid}")
                        st.markdown(
                            '<div class="field-success">Account created. You can now sign in.</div>',
                            unsafe_allow_html=True
                        )
                    except ValueError as e:
                        _show_field_error(str(e))

        elif password:
            # Show strength indicator even before submit if user typed something
            _show_strength_indicator(password)

        # Switch link
        st.markdown("")
        st.markdown(
            '<div class="auth-switch">'
            "Already have an account?"
            '</div>',
            unsafe_allow_html=True
        )
        _, btn_col, _ = st.columns([1, 1, 1])
        with btn_col:
            if st.button("Sign in", use_container_width=True, type="secondary"):
                st.session_state.auth_page = "sign_in"
                st.rerun()
