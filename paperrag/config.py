"""Central settings. Edit these to change scope, models, or retrieval behaviour."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PDF_DIR = DATA_DIR / "pdfs"
DB_PATH = DATA_DIR / "papers.db"

# --- arXiv crawl scope -------------------------------------------------------
# arXiv query syntax: https://info.arxiv.org/help/api/user-manual.html#query_details
ARXIV_QUERY = (
    '(cat:cs.CL OR cat:cs.LG OR cat:cs.AI) AND '
    '(ti:"small language model" OR ti:"small language models" OR abs:"small language model" '
    'OR abs:"small language models" OR ti:"tiny language model" OR ti:"on-device language model")'
)
MAX_PAPERS = 300
ARXIV_DELAY_SECONDS = 3.0  # arXiv asks for ~1 request every 3 seconds

# --- Local models (Ollama) ---------------------------------------------------
# Override any of these with environment variables, e.g. PAPERRAG_LLM_MODEL=llama3.1:8b
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
if not OLLAMA_URL.startswith("http"):
    OLLAMA_URL = f"http://{OLLAMA_URL}"
EMBED_MODEL = os.environ.get("PAPERRAG_EMBED_MODEL", "nomic-embed-text")
LLM_MODEL = os.environ.get("PAPERRAG_LLM_MODEL", "qwen3.5:4b")
LLM_CONTEXT = int(os.environ.get("PAPERRAG_LLM_CONTEXT", "8192"))

# --- Chunking ----------------------------------------------------------------
CHUNK_WORDS = 350
CHUNK_OVERLAP_WORDS = 50
EMBED_BATCH = 32

# --- Retrieval ---------------------------------------------------------------
VECTOR_CANDIDATES = 40
KEYWORD_CANDIDATES = 40
FINAL_CHUNKS = 6
MAX_CHUNKS_PER_PAPER = 2
RRF_K = 60

# --- Reranking ---------------------------------------------------------------
# A cross-encoder re-scores the top fused chunks against the question.
# Set PAPERRAG_RERANK=0 to skip it and rank by RRF alone. The `ask` and `chat`
# commands also take --no-rerank, --rerank-model and --rerank-candidates.
RERANK = os.environ.get("PAPERRAG_RERANK", "1") != "0"
RERANK_MODEL = os.environ.get("PAPERRAG_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
RERANK_CANDIDATES = int(os.environ.get("PAPERRAG_RERANK_CANDIDATES", "20"))
