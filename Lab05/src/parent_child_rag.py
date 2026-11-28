from pathlib import Path
import hashlib
import json

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

from hierarchical_rag import extract_sections


BASE_DIR = Path(__file__).resolve().parent.parent
DB_DIR = BASE_DIR / "chroma_db"
RESULTS_DIR = BASE_DIR / "results"

EMBEDDING_MODEL = "qwen3-embedding:0.6b"
CHILD_COLLECTION = "university_child_chunks"
PARENT_FILE = RESULTS_DIR / "parent_sections.json"


def build_parent_child_index():

    print("Starting parent-child indexing...")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Extract academic sections as parent documents
    parent_documents = extract_sections()

    print("Parent sections:", len(parent_documents))

    # Smaller child chunks are used for searching
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )

    child_documents = []
    child_ids = []
    parent_store = {}

    for parent in parent_documents:

        parent_id = hashlib.sha256(
            (
                json.dumps(parent.metadata, sort_keys=True)
                + parent.page_content
            ).encode("utf-8")
        ).hexdigest()

        # Store full parent document
        parent_store[parent_id] = {
            "content": parent.page_content,
            "metadata": parent.metadata
        }

        children = child_splitter.split_documents([parent])

        for index, child in enumerate(children):

            child.metadata["parent_id"] = parent_id

            child_id = hashlib.sha256(
                f"{parent_id}:{index}".encode("utf-8")
            ).hexdigest()

            child_documents.append(child)
            child_ids.append(child_id)

    print("Total child chunks:", len(child_documents))

    # Save parent documents
    with open(PARENT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            parent_store,
            file,
            indent=2,
            ensure_ascii=False
        )

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL
    )

    vector_store = Chroma(
        collection_name=CHILD_COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(DB_DIR)
    )

    existing_ids = set(
        vector_store.get(
            ids=child_ids,
            include=[]
        )["ids"]
    )

    new_documents = [
        document
        for document, child_id in zip(child_documents, child_ids)
        if child_id not in existing_ids
    ]

    new_ids = [
        child_id
        for child_id in child_ids
        if child_id not in existing_ids
    ]

    if new_documents:
        vector_store.add_documents(
            documents=new_documents,
            ids=new_ids
        )

    print("New child chunks stored:", len(new_documents))
    print("Collection:", CHILD_COLLECTION)
    print("Parent-child indexing completed!")


def search_parent_child(question, k=4):

    with open(PARENT_FILE, "r", encoding="utf-8") as file:
        parent_store = json.load(file)

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL
    )

    vector_store = Chroma(
        collection_name=CHILD_COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(DB_DIR)
    )

    # Search small child chunks
    child_results = vector_store.similarity_search(
        question,
        k=k
    )

    # Retrieve the associated larger parent sections
    parent_results = []
    seen_parents = set()

    for child in child_results:

        parent_id = child.metadata["parent_id"]

        if parent_id in seen_parents:
            continue

        seen_parents.add(parent_id)

        parent_data = parent_store[parent_id]

        parent_results.append(
            Document(
                page_content=parent_data["content"],
                metadata=parent_data["metadata"]
            )
        )

    return parent_results


if __name__ == "__main__":
    build_parent_child_index()
