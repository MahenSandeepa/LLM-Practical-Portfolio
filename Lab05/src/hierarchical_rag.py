from pathlib import Path
import hashlib
import re

import pymupdf

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
PDF_DIR = BASE_DIR / "data" / "pdfs"
DB_DIR = BASE_DIR / "chroma_db"

PDF_NAME = "COMPUTING AWARD HANDBOOK_MOHE (2).pdf"

EMBEDDING_MODEL = "qwen3-embedding:0.6b"
SECTION_COLLECTION = "university_sections"


# Programme boundaries in the NSBM handbook
# Page numbers refer to the actual PDF pages
PROGRAMMES = [
    (6, 8, "Management Information Systems"),
    (9, 11, "Software Engineering"),
    (12, 14, "Computer Science"),
    (15, 17, "Computer Networks"),
    (18, 19, "Multimedia"),
]


def get_programme(page_number):
    for start, end, programme in PROGRAMMES:
        if start <= page_number <= end:
            return programme

    return "General Handbook Information"


def extract_sections():
    pdf_path = PDF_DIR / PDF_NAME

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    section_documents = []

    # Detect academic year headings
    year_pattern = re.compile(
        r"(?im)^\s*YEAR\s+0?([1-4])\s*$"
    )

    with pymupdf.open(pdf_path) as pdf:
        print("Total PDF pages:", len(pdf))

        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            if not text:
                continue

            programme = get_programme(page_number)

            # Split by Year 1, Year 2, etc.
            parts = year_pattern.split(text)

            if len(parts) == 1:
                sections = [
                    ("Programme Overview", text)
                ]
            else:
                sections = []

                introduction = parts[0].strip()

                if introduction:
                    sections.append(
                        ("Section Introduction", introduction)
                    )

                for i in range(1, len(parts), 2):
                    year_number = int(parts[i])
                    section_text = parts[i + 1].strip()

                    sections.append(
                        (f"Year {year_number}", section_text)
                    )

            for section_name, section_text in sections:
                if len(section_text) < 30:
                    continue

                # Keep programme and section context
                content = (
                    f"Programme: {programme}\n"
                    f"Section: {section_name}\n\n"
                    f"{section_text}"
                )

                section_documents.append(
                    Document(
                        page_content=content,
                        metadata={
                            "source": PDF_NAME,
                            "page": page_number,
                            "programme": programme,
                            "section": section_name,
                        }
                    )
                )

    return section_documents


def build_section_index():
    print("Starting section-based ingestion...")

    sections = extract_sections()

    print("Academic sections extracted:", len(sections))

    # Preserve section boundaries.
    # Split only sections exceeding the size limit.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2200,
        chunk_overlap=120
    )

    chunks = splitter.split_documents(sections)

    print("Total section chunks:", len(chunks))

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL
    )

    vector_store = Chroma(
        collection_name=SECTION_COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(DB_DIR)
    )

    # Create stable IDs
    chunk_ids = [
        hashlib.sha256(
            (
                str(chunk.metadata)
                + chunk.page_content
            ).encode("utf-8")
        ).hexdigest()
        for chunk in chunks
    ]

    # Avoid duplicating existing chunks
    existing_ids = set(
        vector_store.get(
            ids=chunk_ids,
            include=[]
        )["ids"]
    )

    new_chunks = [
        chunk
        for chunk, chunk_id in zip(chunks, chunk_ids)
        if chunk_id not in existing_ids
    ]

    new_ids = [
        chunk_id
        for chunk_id in chunk_ids
        if chunk_id not in existing_ids
    ]

    if new_chunks:
        vector_store.add_documents(
            documents=new_chunks,
            ids=new_ids
        )

    print("New chunks stored:", len(new_chunks))
    print("Collection:", SECTION_COLLECTION)
    print("Section-based indexing completed!")

    return vector_store


if __name__ == "__main__":
    build_section_index()


