from pathlib import Path
import chromadb

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.tools import tool
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage,
)

# Reuse Lab 06 Part A and B tools
from memory_agent import (
    calculator,
    save_memory,
    search_memory,
    normalize_arguments,
)


# --------------------------------------------------
# Step 1: Configure Lab 05 Knowledge Base
# --------------------------------------------------

LAB06_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = LAB06_DIR.parent

CHROMA_PATH = PROJECT_ROOT / "Lab05" / "chroma_db"

COLLECTION_NAME = "university_documents"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"


# --------------------------------------------------
# Step 2: Load Existing ChromaDB
# --------------------------------------------------

def load_knowledge_base():
    """Load the university document collection from Lab 05."""

    if not CHROMA_PATH.is_dir():
        raise FileNotFoundError(
            f"Lab 05 ChromaDB directory not found: {CHROMA_PATH}"
        )

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    # Do not create a new collection if one is missing
    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    document_count = collection.count()

    if document_count == 0:
        raise RuntimeError(
            "The university knowledge base is empty."
        )

    print(f"Knowledge base loaded: {document_count} chunks")

    return collection


collection = load_knowledge_base()


# --------------------------------------------------
# Step 3: Initialize Embedding Model
# --------------------------------------------------

embeddings = OllamaEmbeddings(
    model=EMBEDDING_MODEL
)


# --------------------------------------------------
# Step 4: RAG Search Tool
# --------------------------------------------------

@tool
def rag_search(question: str) -> str:
    """Search university information from the Lab 05 knowledge base."""

    question = question.strip()

    if not question:
        return "Please provide a university-related question."

    query_vector = embeddings.embed_query(question)

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(4, collection.count()),
        include=["documents", "metadatas"],
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    if not documents:
        return "No relevant university information was found."

    sections = []

    for index, document in enumerate(documents):

        metadata = metadatas[index] or {}

        source = metadata.get(
            "source",
            "University handbook"
        )

        page = metadata.get(
            "page",
            "Unknown"
        )

        sections.append(
            f"Source {index + 1}\n"
            f"Document: {Path(str(source)).name}\n"
            f"Page index: {page}\n"
            f"Content:\n{document[:1200]}"
        )

    return "\n\n".join(sections)


# --------------------------------------------------
# Step 5: Register All Tools
# --------------------------------------------------

tools = [
    calculator,
    save_memory,
    search_memory,
    rag_search,
]

tool_map = {
    registered_tool.name: registered_tool
    for registered_tool in tools
}


# --------------------------------------------------
# Step 6: Initialize Ollama
# --------------------------------------------------

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0,
)

agent = llm.bind_tools(tools)


# --------------------------------------------------
# Step 7: Route Common Personal Memory Questions
# --------------------------------------------------

def route_memory_question(question):
    """
    Retrieve common personal facts directly from SQLite.

    This prevents the LLM from using the university
    handbook for personal-memory questions.
    """

    normalized_question = question.lower().strip().rstrip("?.! ")

    memory_questions = {
        "what is my name": "name",
        "what's my name": "name",
        "tell me my name": "name",
        "do you remember my name": "name",

        "what is my university": "university",
        "what's my university": "university",
        "which university do i attend": "university",
        "do you remember my university": "university",
    }

    key = memory_questions.get(normalized_question)

    if key is None:
        return False

    arguments = {"key": key}

    try:
        result = search_memory.invoke(arguments)

        print("\nTool: search_memory")
        print("Arguments:", arguments)
        print("Tool Result:", result)
        print("\nAgent:", result)

    except Exception as error:
        print("\nMemory Search Error:", error)

    return True


# --------------------------------------------------
# Step 8: Agent Execution Loop
# --------------------------------------------------

def run_agent(question):

    # FIX: Check personal memory questions first.
    # If the question matches, use SQLite directly.
    if route_memory_question(question):
        return

    messages = [
        SystemMessage(
            content=(
                "You are an intelligent university assistant. "
                "You have access to calculator, save_memory, "
                "search_memory, and rag_search tools. "

                "For university handbook questions, use rag_search. "

                "For personal information previously stored by "
                "the user, use search_memory. "

                "When the user explicitly asks you to remember "
                "information, use save_memory. "

                "For mathematical calculations, use calculator. "

                "Never use university handbook documents to "
                "answer questions about the user's personal "
                "stored information. "

                "Answer university questions using retrieved "
                "document evidence. "

                "If retrieved documents do not support an answer, "
                "say you cannot verify the answer. "

                "Do not invent personal details. "
                "Do not claim tools succeeded when they failed."
            )
        ),
        HumanMessage(content=question),
    ]

    for _ in range(5):

        response = agent.invoke(messages)
        messages.append(response)

        # If no tools were requested, print the response
        if not response.tool_calls:
            print("\nAgent:", response.content)
            return

        # Execute requested tools
        for call in response.tool_calls:

            name = call["name"]

            # Normalize nested Ollama arguments
            arguments = normalize_arguments(
                call["args"]
            )

            print("\nTool:", name)
            print("Arguments:", arguments)

            selected_tool = tool_map.get(name)

            if selected_tool is None:
                result = f"Unknown tool: {name}"

            else:
                try:
                    result = selected_tool.invoke(
                        arguments
                    )

                except Exception as error:
                    result = f"Tool error: {error}"

            print("Tool Result:", result)

            # Return successful SQLite memory retrieval
            # directly to avoid contradictory LLM responses.
            if (
                name == "search_memory"
                and not str(result).startswith(
                    ("No stored memory", "Tool error:")
                )
            ):
                print("\nAgent:", result)
                return

            # Confirm successful memory storage directly
            if (
                name == "save_memory"
                and str(result).startswith(
                    "Successfully saved"
                )
            ):
                print("\nAgent:", result)
                return

            # Send other tool results back to Ollama
            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=call["id"],
                )
            )

    print(
        "\nAgent stopped after reaching "
        "the tool-call limit."
    )


# --------------------------------------------------
# Step 9: Main Program
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 55)
    print("LAB 06 - RAG POWERED AI AGENT")
    print("LLM: llama3.2:3b")
    print("Embedding Model:", EMBEDDING_MODEL)
    print("Chroma Collection:", COLLECTION_NAME)
    print("Tools:", ", ".join(tool_map.keys()))
    print("Type 'exit' to quit.")
    print("=" * 55)

    while True:

        question = input("\nYou: ").strip()

        if question.lower() == "exit":
            print("\nAgent stopped.")
            break

        if question:
            try:
                run_agent(question)

            except Exception as error:
                print(
                    "\nAgent Execution Error:",
                    error
                )
                

