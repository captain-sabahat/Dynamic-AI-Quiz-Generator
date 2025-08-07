# backend/config.py

import os
from dotenv import load_dotenv

load_dotenv()

# --- LLM and API Configuration ---
# Use an environment variable for the LLM model name, with a default fallback.
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") # Corrected: Now explicitly loaded

# --- LangSmith Configuration ---
# These variables enable and configure tracing.
LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2", "true")
LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY")
LANGCHAIN_PROJECT = os.getenv("LANGCHAIN_PROJECT", "Quiz Generator")

# --- RAG Configuration ---
# Parameters for text splitting when initializing the vector store.
RAG_CHUNK_SIZE = 1000
RAG_CHUNK_OVERLAP = 200

# --- Quiz Agent Configuration ---
# The maximum number of times to retry quiz generation if the format is invalid.
MAX_RETRIES = 3

# Make sure all required environment variables are set.
if not LANGCHAIN_API_KEY:
    print("Warning: LANGCHAIN_API_KEY not found. LangSmith tracing will be disabled.")

if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("Google Gemini API Key not found. Please set GOOGLE_API_KEY in your .env file.")
