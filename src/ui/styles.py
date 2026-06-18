"""
styles.py - LexiMind Design Token System
==========================================

Injects the global stylesheet built on the token system:
    bg:        #F5F6F8   (cool paper-white)
    surface:   #FFFFFF   (cards, inputs)
    ink:       #0F1729   (primary text, dark navy)
    secondary: #5C6478   (metadata, captions)
    accent:    #3451B2   (deep ultramarine, fountain-pen ink)
    border:    #E1E4EA   (subtle dividers)
    cite-bg:   #F0F3FF   (source citation blocks)
    error:     #C4320A   (burnt orange-red)
    success:   #18794E   (forest green)

Typography:
    Body/Display: Inter (Google Fonts)
    Mono/Data:    IBM Plex Mono (Google Fonts)
"""

import streamlit as st

_CSS = """
<style>
    /* --- Font imports --- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

    /* --- Base --- */
    html, body, .stApp {
        background-color: #F5F6F8;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* --- Hide Streamlit chrome --- */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {
        background-color: #F5F6F8;
    }

    /* --- Typography defaults --- */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Inter', sans-serif !important;
        color: #0F1729 !important;
    }
    p, li, label, .stMarkdown {
        font-family: 'Inter', sans-serif;
        color: #0F1729;
    }

    /* --- Sidebar --- */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E1E4EA;
    }
    section[data-testid="stSidebar"] .stMarkdown p {
        color: #0F1729;
        font-size: 0.8125rem;
        line-height: 1.5;
    }

    /* --- Text inputs --- */
    .stTextInput > div > div > input {
        background-color: #FFFFFF;
        border: 1px solid #E1E4EA;
        border-radius: 6px;
        color: #0F1729;
        font-family: 'Inter', sans-serif;
        font-size: 0.875rem;
        padding: 0.5rem 0.75rem;
    }
    .stTextInput > div > div > input:focus {
        border-color: #3451B2;
        box-shadow: 0 0 0 2px rgba(52, 81, 178, 0.15);
        outline: none;
    }
    .stTextInput > label {
        font-family: 'Inter', sans-serif;
        font-size: 0.8125rem;
        font-weight: 500;
        color: #0F1729;
    }

    /* --- Form submit buttons --- */
    .stFormSubmitButton > button {
        background-color: #3451B2;
        color: #FFFFFF;
        border: none;
        border-radius: 6px;
        padding: 0.5rem 1rem;
        font-family: 'Inter', sans-serif;
        font-weight: 500;
        font-size: 0.875rem;
        width: 100%;
        cursor: pointer;
        transition: background-color 0.15s ease;
    }
    .stFormSubmitButton > button:hover {
        background-color: #2A4199;
    }
    .stFormSubmitButton > button:focus-visible {
        outline: 2px solid #3451B2;
        outline-offset: 2px;
    }

    /* --- Regular buttons --- */
    .stButton > button {
        font-family: 'Inter', sans-serif;
        font-size: 0.8125rem;
        font-weight: 500;
        border-radius: 6px;
        padding: 0.375rem 0.75rem;
        cursor: pointer;
        transition: background-color 0.15s ease;
    }
    .stButton > button[kind="primary"] {
        background-color: #3451B2;
        color: #FFFFFF;
        border: none;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #2A4199;
    }
    .stButton > button[kind="secondary"] {
        background-color: #FFFFFF;
        color: #3451B2;
        border: 1px solid #E1E4EA;
    }
    .stButton > button[kind="secondary"]:hover {
        background-color: #F5F6F8;
    }
    .stButton > button:focus-visible {
        outline: 2px solid #3451B2;
        outline-offset: 2px;
    }

    /* --- File uploader --- */
    .stFileUploader > div {
        border: 1px dashed #E1E4EA;
        border-radius: 6px;
        background-color: #FFFFFF;
    }
    .stFileUploader > div:hover {
        border-color: #3451B2;
    }

    /* --- Tabs --- */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0;
        border-bottom: 1px solid #E1E4EA;
    }
    .stTabs [data-baseweb="tab"] {
        font-family: 'Inter', sans-serif;
        font-size: 0.8125rem;
        font-weight: 500;
        color: #5C6478;
        border-bottom: 2px solid transparent;
        padding: 0.5rem 1rem;
    }
    .stTabs [aria-selected="true"] {
        color: #3451B2 !important;
        border-bottom-color: #3451B2 !important;
    }

    /* --- Chat messages --- */
    .stChatMessage {
        font-family: 'Inter', sans-serif;
        font-size: 0.875rem;
        line-height: 1.6;
    }

    /* --- Dividers --- */
    hr {
        border: none;
        border-top: 1px solid #E1E4EA;
    }

    /* --- Captions --- */
    .stCaption, .stMarkdown small {
        color: #5C6478;
        font-size: 0.75rem;
    }

    /* --- Auth page layout --- */
    .auth-page {
        max-width: 380px;
        margin: 3rem auto 0 auto;
    }
    .auth-logo {
        display: flex;
        align-items: center;
        gap: 8px;
        margin-bottom: 2rem;
    }
    .auth-logo-mark {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 28px;
        height: 28px;
        background-color: #3451B2;
        border-radius: 5px;
        color: #FFFFFF;
        font-family: 'Inter', sans-serif;
        font-weight: 600;
        font-size: 0.875rem;
    }
    .auth-logo-text {
        font-family: 'Inter', sans-serif;
        font-weight: 600;
        font-size: 1rem;
        color: #0F1729;
    }
    .auth-switch {
        text-align: center;
        margin-top: 1.5rem;
        font-size: 0.8125rem;
        color: #5C6478;
    }

    /* --- Validation errors (inline) --- */
    .field-error {
        color: #C4320A;
        font-size: 0.75rem;
        font-family: 'Inter', sans-serif;
        margin-top: 0.25rem;
        margin-bottom: 0.5rem;
    }
    .field-success {
        color: #18794E;
        font-size: 0.75rem;
        font-family: 'Inter', sans-serif;
        margin-top: 0.25rem;
    }

    /* --- Password strength bar --- */
    .strength-bar {
        height: 3px;
        border-radius: 2px;
        margin-top: 0.375rem;
        margin-bottom: 0.125rem;
        transition: width 0.2s ease;
    }
    .strength-weak { background-color: #C4320A; width: 33%; }
    .strength-fair { background-color: #CA8A04; width: 66%; }
    .strength-strong { background-color: #18794E; width: 100%; }
    .strength-label {
        font-size: 0.6875rem;
        font-family: 'Inter', sans-serif;
        margin-bottom: 0.5rem;
    }
    .strength-label-weak { color: #C4320A; }
    .strength-label-fair { color: #CA8A04; }
    .strength-label-strong { color: #18794E; }

    /* --- Citation blocks (signature element) --- */
    .citation-block {
        background-color: #F0F3FF;
        border-left: 3px solid #3451B2;
        padding: 0.625rem 0.75rem;
        margin-top: 0.5rem;
        margin-bottom: 0.5rem;
        border-radius: 0 4px 4px 0;
    }
    .citation-label {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.6875rem;
        font-weight: 500;
        color: #3451B2;
        margin-bottom: 0.25rem;
    }
    .citation-text {
        font-family: 'Inter', sans-serif;
        font-size: 0.8125rem;
        color: #5C6478;
        line-height: 1.5;
        font-style: italic;
    }

    /* --- Data / metadata text --- */
    .mono {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.75rem;
        color: #5C6478;
    }

    /* --- Sidebar logo --- */
    .sidebar-logo {
        display: flex;
        align-items: center;
        gap: 8px;
        padding: 0.5rem 0;
        margin-bottom: 0.5rem;
    }
    .sidebar-section {
        font-family: 'Inter', sans-serif;
        font-size: 0.6875rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #5C6478;
        margin-top: 1.25rem;
        margin-bottom: 0.375rem;
    }
    .sidebar-doc-item {
        font-size: 0.8125rem;
        color: #0F1729;
        padding: 0.375rem 0;
        display: flex;
        justify-content: space-between;
    }
    .sidebar-doc-meta {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.6875rem;
        color: #5C6478;
    }
    .sidebar-user {
        font-size: 0.75rem;
        color: #5C6478;
        padding-top: 0.5rem;
        border-top: 1px solid #E1E4EA;
    }

    /* --- Rate limit warning --- */
    .rate-limit-msg {
        background-color: #FEF3CD;
        border: 1px solid #E1E4EA;
        border-radius: 6px;
        padding: 0.625rem 0.75rem;
        font-size: 0.8125rem;
        color: #0F1729;
        margin-bottom: 1rem;
    }
</style>
"""


def inject_custom_css():
    """Inject the global stylesheet once per page render."""
    st.markdown(_CSS, unsafe_allow_html=True)
