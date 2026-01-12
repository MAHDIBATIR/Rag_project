from typing import List
from pathlib import Path
from langchain_core.documents import Document
from langchain_chroma import Chroma

import sys
sys.path.append(str(__file__).rsplit("src", 1)[0])
from config import CHROMA_DIR, COLLECTION_NAME, TOP_K
from src.embeddings import get_embeddings


def create_vector_store(documents: List[Document]) -> Chroma:
    embeddings = get_embeddings()
    
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR)
    )
    
    print(f"Created vector store with {len(documents)} documents")
    print(f"Persisted to: {CHROMA_DIR}")
    return vector_store


def load_vector_store() -> Chroma:
    embeddings = get_embeddings()
    
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR)
    )
    
    return vector_store


def similarity_search(query: str, k: int = TOP_K) -> List[Document]:
    vector_store = load_vector_store()
    results = vector_store.similarity_search(query, k=k)
    return results


def similarity_search_with_scores(query: str, k: int = TOP_K):
    vector_store = load_vector_store()
    results = vector_store.similarity_search_with_score(query, k=k)
    return results
