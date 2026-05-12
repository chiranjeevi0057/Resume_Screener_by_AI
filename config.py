import os

try:
    # Running on Streamlit Cloud — read from st.secrets
    import streamlit as st
    GROQ_API_KEY     = st.secrets["GROQ_API_KEY"]
    PINECONE_API_KEY = st.secrets["PINECONE_API_KEY"]
except Exception:
    # Running locally — read hardcoded keys
    GROQ_API_KEY     = "gsk_your-real-groq-key-here"
    PINECONE_API_KEY = "pcsk_your-real-pinecone-key-here"

# ── Groq Settings ─────────────────────────────────────────
LLM_MODEL       = "llama-3.3-70b-versatile"
LLM_TEMPERATURE = 0.0
MAX_TOKENS      = 1500

# ── Pinecone Settings ─────────────────────────────────────
PINECONE_INDEX_NAME = "resume-screener"
PINECONE_DIMENSION  = 384
PINECONE_METRIC     = "cosine"

# ── Embedding ─────────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# ── Chunking ──────────────────────────────────────────────
CHUNK_SIZE    = 500
CHUNK_OVERLAP = 50
TOP_K_RESULTS = 5