from pathlib import Path
import hashlib

import pymupdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
PDF_DIR = BASE_DIR / "data" / "pdfs"
DB_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "university_documents"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"


def load_pdfs():
    documents = []

    pdf_files = sorted(PDF_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found in:", PDF_DIR)
        return documents

    for pdf_path in pdf_files:
        print("Loading:", pdf_path.name)

        with pymupdf.open(pdf_path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text().strip()

                if not text:
                    continue

                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": pdf_path.name,
                            "page": page_number
                        }
                    )
                )

    return documents


def ingest_documents():
    print("Starting PDF ingestion...")

    # Load PDF text
    documents = load_pdfs()

    if not documents:
        print("No extractable PDF text available.")
        return

    print("Loaded pages:", len(documents))

    # Split documents into smaller text chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(documents)

    print("Total chunks:", len(chunks))

    # Initialize Ollama embedding model
    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL
    )

    # Initialize persistent ChromaDB
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(DB_DIR)
    )

    # Generate stable identifiers for chunks
    chunk_ids = [
        hashlib.sha256(
            (
                chunk.metadata["source"]
                + str(chunk.metadata["page"])
                + chunk.page_content
            ).encode("utf-8")
        ).hexdigest()
        for chunk in chunks
    ]

    # Add documents and their embeddings
    vector_store.add_documents(
        documents=chunks,
        ids=chunk_ids
    )

    print("Documents stored successfully in ChromaDB!")
    print("Database location:", DB_DIR)
    print("Collection:", COLLECTION_NAME)


if __name__ == "__main__":
    ingest_documents()


