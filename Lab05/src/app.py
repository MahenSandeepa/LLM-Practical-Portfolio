import hashlib

import pymupdf
import streamlit as st

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from rag_pipeline import (
    build_rag,
    answer_question,
    DB_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL
)


# Configure Streamlit page
st.set_page_config(
    page_title="University RAG Assistant",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 University RAG Assistant")

st.write(
    "Ask questions about university documents. "
    "You can also upload additional PDF files."
)


# Load the existing RAG pipeline
@st.cache_resource
def load_rag_pipeline():
    return build_rag()


retriever, llm = load_rag_pipeline()


# Function to process uploaded PDF documents
def process_uploaded_pdfs(uploaded_files):

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL
    )

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(DB_DIR)
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    total_chunks = 0
    processed_files = 0

    for uploaded_file in uploaded_files:

        file_bytes = uploaded_file.getvalue()
        file_hash = hashlib.sha256(file_bytes).hexdigest()

        documents = []

        # Extract text from the uploaded PDF
        with pymupdf.open(
            stream=file_bytes,
            filetype="pdf"
        ) as pdf:

            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text().strip()

                if not text:
                    continue

                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": uploaded_file.name,
                            "page": page_number
                        }
                    )
                )

        if not documents:
            st.warning(
                f"No extractable text found in {uploaded_file.name}"
            )
            continue

        # Split PDF text into chunks
        chunks = splitter.split_documents(documents)

        # Stable IDs help prevent duplicate indexing
        chunk_ids = [
            hashlib.sha256(
                f"{file_hash}:{i}".encode("utf-8")
            ).hexdigest()
            for i in range(len(chunks))
        ]

        # Identify chunks that are not already indexed
        existing_ids = set(
            vector_store.get(
                ids=chunk_ids,
                include=[]
            )["ids"]
        )

        new_documents = [
            chunk
            for chunk, chunk_id in zip(chunks, chunk_ids)
            if chunk_id not in existing_ids
        ]

        new_ids = [
            chunk_id
            for chunk_id in chunk_ids
            if chunk_id not in existing_ids
        ]

        if new_documents:
            vector_store.add_documents(
                documents=new_documents,
                ids=new_ids
            )

        processed_files += 1
        total_chunks += len(new_documents)

    return processed_files, total_chunks


# PDF upload section
st.subheader("📄 Upload PDF Documents")

uploaded_files = st.file_uploader(
    "Choose one or more PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button("Process Uploaded PDFs"):

    if uploaded_files:

        with st.spinner("Processing PDF documents..."):

            try:
                file_count, chunk_count = process_uploaded_pdfs(
                    uploaded_files
                )

                st.success(
                    f"Processed {file_count} PDF(s). "
                    f"Added {chunk_count} new text chunks."
                )

            except Exception as error:
                st.error(f"PDF processing failed: {error}")

    else:
        st.warning("Please select at least one PDF file.")


# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous chat messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Chat input
if question := st.chat_input("Ask a university question..."):

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Searching university documents..."):

            try:
                answer, sources = answer_question(
                    question,
                    retriever,
                    llm
                )

                st.markdown(answer)

                if sources:
                    with st.expander("Retrieved Sources"):

                        for doc in sources:
                            st.write(
                                f"Document: "
                                f"{doc.metadata.get('source', 'Unknown')}"
                            )

                            st.write(
                                f"Page: "
                                f"{doc.metadata.get('page', 'Unknown')}"
                            )

                            st.divider()

            except Exception as error:
                answer = f"An error occurred: {error}"
                st.error(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })


