from langchain_ollama import OllamaEmbeddings

import sys
sys.path.append(str(__file__).rsplit("src", 1)[0])
from config import EMBEDDING_MODEL


def get_embeddings():
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    return embeddings


def test_embeddings():
    embeddings = get_embeddings()
    test_text = "This is a test sentence for embedding."
    result = embeddings.embed_query(test_text)
    print(f"Embedding dimension: {len(result)}")
    return result
