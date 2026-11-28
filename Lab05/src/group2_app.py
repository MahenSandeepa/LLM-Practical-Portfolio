
import csv
import json
import time
from pathlib import Path

import streamlit as st

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_core.documents import Document


# ---------------------------------------
# Configuration
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DB_DIR = BASE_DIR / "chroma_db"
PARENT_FILE = BASE_DIR / "results" / "parent_sections.json"
SUMMARY_FILE = (
    BASE_DIR / "results" / "retrieval_comparison_summary.csv"
)

EMBEDDING_MODEL = "qwen3-embedding:0.6b"
LLM_MODEL = "llama3.2:3b"

COLLECTIONS = {
    "Fixed-Size": "university_documents",
    "Section-Based": "university_sections",
    "Parent-Child": "university_child_chunks",
}


# ---------------------------------------
# Load models and vector databases
# ---------------------------------------

@st.cache_resource
def load_resources():

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL
    )

    llm = OllamaLLM(
        model=LLM_MODEL,
        temperature=0
    )

    stores = {}

    for method, collection in COLLECTIONS.items():
        stores[method] = Chroma(
            collection_name=collection,
            embedding_function=embeddings,
            persist_directory=str(DB_DIR)
        )

    return llm, stores


# ---------------------------------------
# Retrieve documents
# ---------------------------------------

def retrieve_documents(method, question, stores):

    source_filter = {
        "source": "COMPUTING AWARD HANDBOOK_MOHE (2).pdf"
    }

    results = stores[method].similarity_search(
        question,
        k=4,
        filter=source_filter
    )

    if method != "Parent-Child":
        return results

    # Match child passages to larger parent sections
    with open(PARENT_FILE, "r", encoding="utf-8") as file:
        parents = json.load(file)

    parent_results = []
    seen = set()

    for child in results:

        parent_id = child.metadata.get("parent_id")

        if not parent_id or parent_id in seen:
            continue

        parent = parents.get(parent_id)

        if parent is None:
            continue

        seen.add(parent_id)

        parent_results.append(
            Document(
                page_content=parent["content"],
                metadata=parent["metadata"]
            )
        )

    return parent_results


# ---------------------------------------
# Generate an answer using retrieved text
# ---------------------------------------

def generate_answer(question, documents, llm):

    if not documents:
        return (
            "I could not find relevant information "
            "in the university handbook."
        )

    context_parts = []

    for i, doc in enumerate(documents, start=1):
        context_parts.append(
            f"Source {i}\n"
            f"Document: {doc.metadata.get('source', 'Unknown')}\n"
            f"Page: {doc.metadata.get('page', 'Unknown')}\n"
            f"Content:\n{doc.page_content}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are a university academic information assistant.

Answer the question using ONLY the provided context.

Rules:
- Do not invent academic details.
- If the answer is missing, say:
  "I could not find that information in the handbook."
- Keep your answer clear and concise.
- Include a supporting document page when possible.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    return llm.invoke(prompt)


# ---------------------------------------
# Streamlit interface
# ---------------------------------------

st.set_page_config(
    page_title="Group 2 - Advanced University RAG",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 University Knowledge Assistant")
st.subheader("Group 2 – Context-Aware / Hierarchical RAG")

st.write(
    "Compare Fixed-Size Chunking, Section-Based Chunking, "
    "and Parent-Child Retrieval using university handbook data."
)

llm, stores = load_resources()

with st.sidebar:

    st.header("Retrieval Settings")

    selected_method = st.radio(
        "Choose a retrieval method",
        list(COLLECTIONS.keys()),
        index=1
    )

    st.info(f"Active method: {selected_method}")

    st.caption(
        "This comparison interface uses the indexed "
        "NSBM Computing Awards Handbook."
    )

    st.divider()

    st.header("Experimental Results")

    if SUMMARY_FILE.exists():
        with open(
            SUMMARY_FILE,
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:
            summary = list(csv.DictReader(file))

        st.dataframe(
            [
                {
                    "Method": row["method"],
                    "Hit@4 (%)": row["hit_at_4_percent"],
                    "MRR@4": row["mrr_at_4"]
                }
                for row in summary
            ],
            hide_index=True
        )
    else:
        st.warning("Run compare_retrieval.py first.")


st.divider()

question = st.text_input(
    "Ask a question about the university handbook",
    placeholder="What is the Artificial Intelligence module code?"
)

if st.button("Get Answer", type="primary"):

    if not question.strip():
        st.warning("Please enter a question.")

    else:
        with st.spinner(
            f"Searching with {selected_method} retrieval..."
        ):

            retrieval_start = time.perf_counter()

            documents = retrieve_documents(
                selected_method,
                question,
                stores
            )

            retrieval_time = (
                time.perf_counter() - retrieval_start
            )

            answer_start = time.perf_counter()

            answer = generate_answer(
                question,
                documents,
                llm
            )

            answer_time = (
                time.perf_counter() - answer_start
            )

        st.success("Answer generated successfully!")

        st.markdown("### AI Answer")
        st.write(answer)

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Retrieved Sections",
            len(documents)
        )

        col2.metric(
            "Retrieval Time",
            f"{retrieval_time:.3f} s"
        )

        col3.metric(
            "Answer Generation Time",
            f"{answer_time:.2f} s"
        )

        st.markdown("### Retrieved Sources")

        for i, doc in enumerate(documents, start=1):

            programme = doc.metadata.get(
                "programme", "Not specified"
            )

            section = doc.metadata.get(
                "section", "Not specified"
            )

            page = doc.metadata.get(
                "page", "Unknown"
            )

            with st.expander(
                f"Source {i} – Page {page}"
            ):

                st.write("**Programme:**", programme)
                st.write("**Section:**", section)
                st.write(
                    "**Document:**",
                    doc.metadata.get("source", "Unknown")
                )

                st.text(doc.page_content[:2000])


st.divider()
st.caption(
    "PUSL 3205 – Lab 05 | "
    "Group 2: Context-Aware / Hierarchical RAG"
)

