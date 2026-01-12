import argparse
from pathlib import Path

from config import DATA_DIR
from src.pdf_loader import load_pdfs_from_directory
from src.text_splitter import split_documents
from src.vector_store import create_vector_store, load_vector_store
from src.rag_chain import query_with_sources


def ingest(path: str = None):
    doc_path = Path(path) if path else DATA_DIR
    
    if not doc_path.exists():
        print(f"Error: Path {doc_path} does not exist")
        return
    
    print("=" * 50)
    print("RAG Pipeline - Document Ingestion")
    print("=" * 50)
    
    print("\n[1/3] Loading PDF documents...")
    if doc_path.is_file():
        from src.pdf_loader import load_pdf
        documents = load_pdf(doc_path)
    else:
        documents = load_pdfs_from_directory(doc_path)
    
    if not documents:
        print("No documents to process. Exiting.")
        return
    
    print("\n[2/3] Splitting documents into chunks...")
    chunks = split_documents(documents)
    
    print("\n[3/3] Creating vector store...")
    create_vector_store(chunks)
    
    print("\n" + "=" * 50)
    print("Ingestion complete!")
    print("=" * 50)


def query(question: str):
    print("\n" + "=" * 50)
    print("RAG Pipeline - Query")
    print("=" * 50)
    
    print(f"\nQuestion: {question}")
    print("\nSearching for relevant documents...")
    
    result = query_with_sources(question)
    
    print("\n" + "-" * 50)
    print("ANSWER:")
    print("-" * 50)
    print(result["answer"])
    
    print("\n" + "-" * 50)
    print("SOURCES:")
    print("-" * 50)
    for i, src in enumerate(result["sources"], 1):
        print(f"\n[{i}] {src['source']} (Page {src['page']})")
        print(f"    Preview: {src['content_preview'][:100]}...")


def interactive():
    print("\n" + "=" * 50)
    print("RAG Pipeline - Interactive Mode")
    print("=" * 50)
    print("Type your questions (or 'exit' to quit)\n")
    
    while True:
        question = input("\nYour question: ").strip()
        if question.lower() in ['exit', 'quit', 'q']:
            print("Goodbye!")
            break
        if not question:
            continue
        query(question)


def main():
    parser = argparse.ArgumentParser(description="RAG Pipeline for Technical Documents")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    ingest_parser = subparsers.add_parser("ingest", help="Ingest PDF documents")
    ingest_parser.add_argument("--path", type=str, help="Path to PDF file or directory")
    
    query_parser = subparsers.add_parser("query", help="Query the knowledge base")
    query_parser.add_argument("--question", "-q", type=str, required=True, help="Question to ask")
    
    subparsers.add_parser("interactive", help="Start interactive query mode")
    
    args = parser.parse_args()
    
    if args.command == "ingest":
        ingest(args.path)
    elif args.command == "query":
        query(args.question)
    elif args.command == "interactive":
        interactive()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
