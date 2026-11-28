from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

from hierarchical_rag import (
    DB_DIR,
    EMBEDDING_MODEL,
    SECTION_COLLECTION
)

embeddings = OllamaEmbeddings(
    model=EMBEDDING_MODEL
)

vector_store = Chroma(
    collection_name=SECTION_COLLECTION,
    embedding_function=embeddings,
    persist_directory=str(DB_DIR)
)

question = "What is the Artificial Intelligence module code?"

results = vector_store.similarity_search(
    question,
    k=4
)

print("Question:", question)
print("Retrieved sections:", len(results))

for i, document in enumerate(results, start=1):
    print("\nResult:", i)
    print("Programme:", document.metadata.get("programme"))
    print("Section:", document.metadata.get("section"))
    print("Page:", document.metadata.get("page"))
    print("Text preview:", document.page_content[:250])


