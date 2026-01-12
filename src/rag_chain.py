from typing import List
from langchain_core.documents import Document
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

import sys
sys.path.append(str(__file__).rsplit("src", 1)[0])
from config import LLM_MODEL, TOP_K
from src.vector_store import load_vector_store


PROMPT_TEMPLATE = """You are a helpful assistant that answers questions based on the provided context.
Use ONLY the following context to answer the question. If the answer is not in the context, say "I don't have enough information to answer this question."

Context:
{context}

Question: {question}

Provide a clear and concise answer. Include references to the source documents when relevant."""


def format_docs(docs: List[Document]) -> str:
    formatted = []
    for doc in docs:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "?")
        formatted.append(f"[Source: {source}, Page {page}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


def get_rag_chain():
    vector_store = load_vector_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})
    
    llm = ChatOllama(model=LLM_MODEL, temperature=0)
    
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return chain


def query_with_sources(question: str):
    vector_store = load_vector_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})
    
    docs = retriever.invoke(question)
    
    llm = ChatOllama(model=LLM_MODEL, temperature=0)
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    
    context = format_docs(docs)
    
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    
    sources = []
    for doc in docs:
        sources.append({
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", "?"),
            "content_preview": doc.page_content[:200] + "..."
        })
    
    return {
        "answer": answer,
        "sources": sources
    }
