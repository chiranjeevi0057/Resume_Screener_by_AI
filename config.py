import streamlit as st

try:
    GROQ_API_KEY     = st.secrets["GROQ_API_KEY"]
    PINECONE_API_KEY = st.secrets["PINECONE_API_KEY"]
except Exception:
    GROQ_API_KEY     = ""
    PINECONE_API_KEY = ""

LLM_MODEL        = "llama-3.3-70b-versatile"
LLM_TEMPERATURE  = 0.0
MAX_TOKENS       = 1500
PINECONE_INDEX_NAME = "resume-screener"
PINECONE_DIMENSION  = 384
PINECONE_METRIC     = "cosine"
EMBEDDING_MODEL  = "all-MiniLM-L6-v2"
CHUNK_SIZE       = 500
CHUNK_OVERLAP    = 50
TOP_K_RESULTS    = 5