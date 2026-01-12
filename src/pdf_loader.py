from pathlib import Path
from typing import List
from pypdf import PdfReader
from langchain_core.documents import Document


def load_pdf(file_path: Path) -> List[Document]:
    reader = PdfReader(file_path)
    documents = []
    
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text and text.strip():
            doc = Document(
                page_content=text,
                metadata={
                    "source": file_path.name,
                    "page": page_num,
                    "total_pages": len(reader.pages)
                }
            )
            documents.append(doc)
    
    return documents


def load_pdfs_from_directory(directory: Path) -> List[Document]:
    all_documents = []
    pdf_files = list(directory.glob("*.pdf"))
    
    if not pdf_files:
        print(f"No PDF files found in {directory}")
        return []
    
    for pdf_file in pdf_files:
        print(f"Loading: {pdf_file.name}")
        docs = load_pdf(pdf_file)
        all_documents.extend(docs)
        print(f"  -> Extracted {len(docs)} pages")
    
    print(f"\nTotal documents loaded: {len(all_documents)}")
    return all_documents
