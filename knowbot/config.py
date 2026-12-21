"""Settings, overridable through environment variables or a .env file."""
import os

from dotenv import load_dotenv

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
# Used when the main model fails, for example because it is overloaded.
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

# MiniLM reads at most 256 tokens, so ~800 characters usually fits untruncated.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

TOP_K = 4
# Minimum cosine similarity for a chunk to count as relevant. Kept low on
# purpose: it removes clearly unrelated chunks, and the LLM makes the final call.
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "0.15"))

# Number of earlier chat messages used to interpret follow-up questions.
HISTORY_MESSAGES = 6
