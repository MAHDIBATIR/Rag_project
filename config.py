from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data" / "documents"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

# Text Splitting
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Ollama Models
EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3"

# ChromaDB
COLLECTION_NAME = "technical_documents"

# Retrieval
TOP_K = 4
