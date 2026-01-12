import streamlit as st
from pathlib import Path
import shutil
import os

os.chdir(Path(__file__).parent)

from config import DATA_DIR, CHROMA_DIR
from src.pdf_loader import load_pdf, load_pdfs_from_directory
from src.text_splitter import split_documents
from src.vector_store import create_vector_store
from src.rag_chain import query_with_sources

DATA_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="",
    layout="wide",
)

st.markdown("""
<style>
    .block-container { padding-top: 2rem; max-width: 1100px; }
    
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1e293b;
        margin-bottom: 0.25rem;
    }
    
    .main-subtitle {
        font-size: 1rem;
        color: #64748b;
        margin-bottom: 1.5rem;
    }
    
    .tech-badges {
        display: flex;
        gap: 8px;
        margin-bottom: 2rem;
    }
    
    .tech-badge {
        background: #f1f5f9;
        color: #475569;
        padding: 4px 12px;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 500;
    }
    
    .section-header {
        font-size: 1rem;
        font-weight: 600;
        color: #334155;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #e2e8f0;
    }
    
    .info-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }
    
    .pipeline-text {
        font-size: 0.9rem;
        color: #64748b;
        line-height: 1.6;
    }
</style>
""", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []

st.markdown('<div class="main-title">RAG Document Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="main-subtitle">Intelligent document analysis powered by Llama LLM and vector embeddings</div>', unsafe_allow_html=True)

st.markdown("""
<div class="tech-badges">
    <span class="tech-badge">PyPDF</span>
    <span class="tech-badge">LangChain</span>
    <span class="tech-badge">ChromaDB</span>
    <span class="tech-badge">Ollama</span>
    <span class="tech-badge">Llama 3</span>
</div>
""", unsafe_allow_html=True)

col_main, col_side = st.columns([3, 1])

with col_side:
    st.markdown('<div class="section-header">Document Upload</div>', unsafe_allow_html=True)
    
    uploaded_files = st.file_uploader(
        "Select PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_uploader",
        label_visibility="collapsed"
    )
    
    if st.button("Process Documents", type="primary", use_container_width=True):
        if uploaded_files:
            with st.spinner("Processing..."):
                all_documents = []
                for uploaded_file in uploaded_files:
                    dest_path = DATA_DIR / uploaded_file.name
                    with open(dest_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    docs = load_pdf(dest_path)
                    all_documents.extend(docs)
                    st.success(f"{uploaded_file.name}: {len(docs)} pages")
                
                if all_documents:
                    chunks = split_documents(all_documents)
                    create_vector_store(chunks)
                    st.success(f"Created {len(chunks)} chunks")
        else:
            st.warning("Select PDF files first")
    
    st.markdown("---")
    st.markdown('<div class="section-header">System Status</div>', unsafe_allow_html=True)
    
    pdf_count = len(list(DATA_DIR.glob("*.pdf")))
    chroma_exists = CHROMA_DIR.exists()
    
    st.metric("Documents Indexed", pdf_count)
    st.metric("Vector Store", "Active" if chroma_exists else "Not Ready")
    
    if st.button("Rebuild Index", use_container_width=True):
        with st.spinner("Rebuilding..."):
            documents = load_pdfs_from_directory(DATA_DIR)
            if documents:
                chunks = split_documents(documents)
                create_vector_store(chunks)
                st.success(f"Rebuilt: {len(chunks)} chunks")
            else:
                st.warning("No documents found")
    
    st.markdown("---")
    st.markdown('<div class="section-header">Pipeline Architecture</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="pipeline-text">
    <strong>1.</strong> PDF Text Extraction<br>
    <strong>2.</strong> Recursive Text Chunking<br>
    <strong>3.</strong> Vector Embeddings<br>
    <strong>4.</strong> Similarity Search<br>
    <strong>5.</strong> LLM Response Generation
    </div>
    """, unsafe_allow_html=True)

with col_main:
    st.markdown('<div class="section-header">Query Interface</div>', unsafe_allow_html=True)
    
    chat_container = st.container(height=420)
    
    with chat_container:
        if not st.session_state.messages:
            st.markdown("""
            <div class="info-card">
                <strong>Getting Started</strong><br>
                <span class="pipeline-text">
                1. Upload PDF documents using the panel on the right<br>
                2. Click "Process Documents" to index them<br>
                3. Ask questions about your documents below
                </span>
            </div>
            """, unsafe_allow_html=True)
        
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
    
    prompt = st.chat_input("Ask a question about your documents...")
    
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 4])
    with col_btn1:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with chat_container:
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            with st.spinner("Analyzing..."):
                try:
                    result = query_with_sources(prompt)
                    
                    response = result["answer"]
                    response += "\n\n---\n\n**Sources:**\n"
                    for src in result["sources"]:
                        response += f"- {src['source']} (Page {src['page']})\n"
                    
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                
                except Exception as e:
                    error_msg = f"Error: {str(e)}\n\nPlease ensure documents have been processed first."
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})
