# RAG Document Assistant

Intelligent document analysis system powered by Llama LLM and vector embeddings. Extract structured information from technical PDF documents with full source traceability.

![RAG Document Assistant](docs/screenshot.png)

## Architecture

```
PDF Documents → PyPDF Extraction → LangChain Chunking → Ollama Embeddings → ChromaDB → Llama LLM → Response
```

## Tech Stack

| Component | Technology |
|-----------|------------|
| PDF Processing | PyPDF |
| Text Splitting | LangChain |
| Vector Database | ChromaDB |
| Embeddings | Ollama (nomic-embed-text) |
| LLM | Llama 3 via Ollama |
| Web Interface | Streamlit |

## Installation

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.ai) installed and running

### Setup

```bash
# Clone the repository
git clone https://github.com/MAHDIBATIR/Rag_project.git
cd Rag_project

# Install dependencies
pip install -r requirements.txt

# Pull required Ollama models
ollama pull llama3
ollama pull nomic-embed-text
```

## Usage

### Web Interface

```bash
streamlit run app.py
```
Opens at http://localhost:8501

### Command Line

```bash
# Ingest PDF documents
python main.py ingest --path data/documents/

# Query the knowledge base
python main.py query --question "Your question here"

# Interactive mode
python main.py interactive
```

## Project Structure

```
├── app.py                 # Streamlit web interface
├── main.py                # CLI entry point
├── config.py              # Configuration settings
├── requirements.txt       # Dependencies
├── src/
│   ├── pdf_loader.py      # PDF text extraction
│   ├── text_splitter.py   # Document chunking
│   ├── embeddings.py      # Vector embeddings
│   ├── vector_store.py    # ChromaDB operations
│   └── rag_chain.py       # RAG query chain
├── data/
│   └── documents/         # Place PDF files here
└── chroma_db/             # Vector store (auto-generated)
```

## Configuration

Edit `config.py` to customize:

```python
CHUNK_SIZE = 1000          # Characters per chunk
CHUNK_OVERLAP = 200        # Overlap between chunks
EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3"
TOP_K = 4                  # Number of similar chunks to retrieve
```

## License

MIT License
