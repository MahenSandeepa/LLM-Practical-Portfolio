from pathlib import Path

from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DB_DIR = BASE_DIR / "chroma_db"

# Model settings
LLM_MODEL = "llama3.2:3b"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"
COLLECTION_NAME = "university_documents"


def build_rag():
    # Load embedding model
    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL
    )

    # Connect to the existing ChromaDB collection
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(DB_DIR)
    )

    # Retrieve the most relevant document chunks
    retriever = vector_store.as_retriever(
        search_kwargs={"k": 4}
    )

    # Load the local language model
    llm = OllamaLLM(
        model=LLM_MODEL,
        temperature=0
    )

    return retriever, llm


def answer_question(question, retriever, llm):
    # Retrieve relevant document passages
    documents = retriever.invoke(question)

    if not documents:
        return "No relevant information was found.", []

    # Combine retrieved passages
    context = "\n\n".join(
        f"Source: {doc.metadata.get('source', 'Unknown')}, "
        f"Page: {doc.metadata.get('page', 'Unknown')}\n"
        f"{doc.page_content}"
        for doc in documents
    )

    # Create a document-grounded prompt
    prompt = f"""
You are a helpful University AI Assistant.

Answer the question using only the provided context.
If the answer is not available in the context, say:
"I could not find that information in the provided documents."

Do not invent academic information.

Context:
{context}

Question:
{question}

Answer:
"""

    # Generate the answer
    response = llm.invoke(prompt)

    return response, documents


def main():
    print("University RAG Assistant")
    print("Type 'exit' to stop.\n")

    retriever, llm = build_rag()

    while True:
        question = input("Ask a university question (or exit): ")

        if question.lower().strip() == "exit":
            print("Goodbye!")
            break

        if not question.strip():
            continue

        try:
            answer, sources = answer_question(
                question, retriever, llm
            )

            print("\nAnswer:")
            print(answer)

            print("\nRetrieved Sources:")
            for doc in sources:
                print(
                    f"- {doc.metadata.get('source', 'Unknown')}, "
                    f"Page {doc.metadata.get('page', 'Unknown')}"
                )

            print("\n" + "-" * 60 + "\n")

        except Exception as error:
            print("Error:", error)


if __name__ == "__main__":
    main()
