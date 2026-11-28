
# Lab 05 – Retrieval-Augmented Generation (RAG)

**Module:** PUSL3205 – Large Language Models and Generative AI

**Advanced RAG Group:** Group 2 – Context-Aware / Hierarchical RAG

## 1. Overview

This laboratory focuses on developing a Retrieval-Augmented Generation (RAG) application using local large language models, vector embeddings, and document retrieval.

The laboratory includes two main components:

1. **Basic RAG Implementation:** Building a university knowledge assistant that retrieves information from PDF documents and generates answers.
2. **Advanced RAG – Group 2:** Comparing fixed-size chunking, section-based chunking, and parent-child retrieval to investigate how document structure and context affect retrieval performance and answer correctness.

The application uses Ollama, LangChain, ChromaDB, and Streamlit.

## 2. Objectives

- Understand the architecture and workflow of a RAG system.
- Set up a local development environment.
- Run local language and embedding models using Ollama.
- Extract and process information from PDF documents.
- Store document embeddings in ChromaDB.
- Retrieve relevant information for user questions.
- Build a Streamlit-based university knowledge assistant.
- Implement support for user-uploaded PDF documents.
- Develop section-based and parent-child retrieval methods.
- Compare retrieval quality, answer correctness, and execution time.
- Document experimental findings and limitations.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.12 | Main programming language |
| LangChain | RAG pipeline development |
| Ollama | Local model execution |
| Llama 3.2 3B | Answer generation |
| qwen3-embedding:0.6b | Text embedding generation |
| ChromaDB | Vector storage and similarity search |
| PyMuPDF | PDF text extraction |
| Streamlit | Web-based application interface |
| Sentence Transformers | Installed as part of the RAG environment |
| Visual Studio Code | Development environment |
| Git and GitHub | Version control and portfolio management |

## 4. Basic RAG Implementation

### Task 1 – Environment Setup

A Python 3.12 virtual environment named `rag_env` was created.

The required libraries were installed, and ChromaDB installation was verified.

Installed dependencies were recorded in `requirements.txt`.

**Evidence:**

- [Environment Setup](screenshots/Task01_Environment_Setup.png)
- [ChromaDB Verification](screenshots/Task01_ChromaDB_Verification.png)
- [Requirements File](screenshots/Task01_Requirements.png)

### Task 2 – Ollama Installation and Model Setup

Ollama was installed to run language models locally.

The following models were configured:

- `llama3.2:3b` – Language model for generating answers.
- `qwen3-embedding:0.6b` – Embedding model for document retrieval.

**Evidence:**

- [Downloaded Models](screenshots/Task02_Ollama_Models.png)

### Task 3 – PDF Ingestion and Vector Database

The NSBM Computing Awards Handbook was selected as the initial academic document.

The ingestion pipeline:

1. Extracted text using PyMuPDF.
2. Converted PDF content into LangChain documents.
3. Divided content into fixed-size text chunks.
4. Generated embeddings using Ollama.
5. Stored embeddings in ChromaDB.

**Implementation:** `src/ingest.py`

**Results:**

- PDF pages processed: 20
- Text chunks created: 49
- ChromaDB collection: `university_documents`
- Chunk size: 800 characters
- Chunk overlap: 100 characters

**Evidence:**

- [Ingestion Code – Part 1](screenshots/Task03_Ingestion_Code_01.png)
- [Ingestion Code – Part 2](screenshots/Task03_Ingestion_Code_02.png)
- [Ingestion Output](screenshots/Task03_Ingestion_Output.png)

### Task 4 – RAG Question-Answering Pipeline

A question-answering pipeline was implemented using LangChain, Ollama, and ChromaDB.

The system:

1. Accepts a user question.
2. Retrieves relevant document chunks.
3. Provides retrieved context to the language model.
4. Generates an answer based on the retrieved information.
5. Displays supporting document sources.

**Implementation:** `src/rag_pipeline.py`

The system was tested using questions about degree durations, module codes, and career prospects.

**Evidence:**

- [RAG Pipeline Code – Part 1](screenshots/Task04_RAG_Pipeline_01.png)
- [RAG Pipeline Code – Part 2](screenshots/Task04_RAG_Pipeline_02.png)
- [Terminal Question-Answering Results](screenshots/Task04_RAG_Results.png)

### Task 5 – Streamlit Chat Interface

A Streamlit interface was developed to make the RAG assistant accessible through a web browser.

Main features:

- User-friendly question input
- AI-generated academic answers
- Display of retrieved document sources
- Integration with the existing RAG pipeline

**Implementation:** `src/app.py`

The application was tested using questions about the NSBM handbook.

**Evidence:**

- [Streamlit Code – Part 1](screenshots/Task05_Streamlit_Code_01.png)
- [Streamlit Code – Part 2](screenshots/Task05_Streamlit_Code_02.png)
- [Streamlit Interface](screenshots/Task05_Streamlit_Interface.png)
- [Streamlit Question-Answering Results](screenshots/Task05_Streamlit_Results.png)

### Task 6 – User-Uploaded PDF Support

The Streamlit application was enhanced with PDF upload and processing functionality.

The updated implementation supports:

- Selecting multiple PDF documents.
- Extracting text from uploaded documents.
- Splitting extracted text into chunks.
- Generating embeddings.
- Adding new document chunks to ChromaDB.
- Answering questions using the indexed content.

The upload functionality was tested using `Week 1.pdf`.

**Test question:** What is NLP?

The system generated an answer explaining Natural Language Processing and displayed `Week 1.pdf`, page 5, as a retrieved source.

**Implementation:** Updated `src/app.py`

**Evidence:**

- [PDF Upload Code – Part 1](screenshots/Task06_PDF_Upload_Code_01.png)
- [PDF Upload Code – Part 2](screenshots/Task06_PDF_Upload_Code_02.png)
- [PDF Upload Code – Part 3](screenshots/Task06_PDF_Upload_Code_03.png)
- [PDF Upload Results](screenshots/Task06_PDF_Upload_Results.png)

---

## 5. Advanced RAG – Group 2

### Context-Aware / Hierarchical RAG

The Group 2 activity investigates the effectiveness of different document chunking and retrieval approaches for academic handbooks.

Three retrieval methods were implemented and compared.

### Method 1 – Fixed-Size Chunking

The baseline method splits PDF content into chunks of 800 characters with a 100-character overlap.

The resulting embeddings are stored in the `university_documents` collection.

This method does not explicitly preserve academic section boundaries.

### Method 2 – Section-Based Chunking

The section-based approach groups document content using degree programme information and academic year headings.

Metadata such as programme name, section, and page number is preserved.

**Implementation:** `src/hierarchical_rag.py`

**Results:**

- Academic sections extracted: 35
- Section chunks indexed: 37
- ChromaDB collection: `university_sections`

**Evidence:**

- [Section-Based Code – Part 1](screenshots/Group02_Section_Chunking_Code_01.png)
- [Section-Based Code – Part 2](screenshots/Group02_Section_Chunking_Code_02.png)
- [Section-Based Code – Part 3](screenshots/Group02_Section_Chunking_Code_03.png)
- [Section Indexing Output](screenshots/Group02_Section_Indexing_Output.png)
- [Section Retrieval Results](screenshots/Group02_Section_Retrieval_Results.png)

### Method 3 – Parent-Child Retrieval

The parent-child method divides larger academic sections into smaller child chunks for retrieval.

When a child chunk matches a question, the corresponding parent section is returned as context.

**Implementation:** `src/parent_child_rag.py`

**Results:**

- Parent sections: 35
- Child chunks indexed: 155
- Child chunk size: 300 characters
- Child chunk overlap: 50 characters
- ChromaDB collection: `university_child_chunks`

Parent documents are stored in `results/parent_sections.json`.

**Evidence:**

- [Parent-Child Code – Part 1](screenshots/Group02_Parent_Child_Code_01.png)
- [Parent-Child Code – Part 2](screenshots/Group02_Parent_Child_Code_02.png)
- [Parent-Child Code – Part 3](screenshots/Group02_Parent_Child_Code_03.png)
- [Parent-Child Indexing](screenshots/Group02_Parent_Child_Indexing.png)
- [Parent-Child Retrieval Results](screenshots/Group02_Parent_Child_Retrieval.png)

## 6. Evaluation Dataset

An evaluation dataset containing 15 academic questions was prepared using the NSBM Computing Awards Handbook.

Each entry contains:

- Question ID
- Question
- Reference answer
- Source document
- Supporting PDF page numbers
- Question category

All 15 reference answers were checked against extracted handbook text.

**Dataset:** `data/evaluation/rag_evaluation.json`

**Verification script:** `src/verify_evaluation.py`

**Verification output:** `results/evaluation_verification.txt`

**Evidence:**

- [Evaluation Dataset](screenshots/Group02_Evaluation_Dataset.png)
- [Reference Verification Code](screenshots/Group02_Verification_Code.png)
- [Reference Verification – Part 1](screenshots/Group02_Verification_Results_01.png)
- [Reference Verification – Part 2](screenshots/Group02_Verification_Results_02.png)

## 7. Retrieval Comparison

The three retrieval methods were evaluated using the same 15 questions.

The evaluation measured:

- **Hit@4:** Whether an expected supporting page was retrieved.
- **MRR@4:** The average reciprocal rank of the first retrieved passage from an expected supporting page.
- **Average Retrieval Time:** Time required to retrieve context.

**Implementation:** `src/compare_retrieval.py`

### Retrieval Results

| Retrieval Method | Hit@4 | MRR@4 | Average Retrieval Time |
|---|---:|---:|---:|
| Fixed-Size | 80.00% | 0.7333 | 0.3434 s |
| Section-Based | 100.00% | 0.8556 | 0.2052 s |
| Parent-Child | 100.00% | 0.6333 | 0.1916 s |

Both enhanced retrieval methods achieved higher supporting-page coverage than the baseline.

Section-based retrieval achieved the highest MRR@4.

Parent-child retrieval recorded the lowest average retrieval time in this experiment.

**Results:**

- `results/retrieval_detailed_results.csv`
- `results/retrieval_comparison_summary.csv`
- `results/retrieval_comparison_summary.json`

**Evidence:**

- [Comparison Results](screenshots/Group02_Comparison_Results.png)
- [Comparison CSV](screenshots/Group02_Comparison_CSV.png)

## 8. Enhanced Streamlit Application

A separate Streamlit application was developed to demonstrate all three retrieval methods.

**Implementation:** `src/group2_app.py`

Features include:

- Retrieval method selection
- Academic question answering
- Display of retrieved handbook passages
- Programme, section, and page metadata
- Retrieval and answer-generation timing
- Experimental comparison results

The original `src/app.py` remains available for the basic RAG application with PDF upload support.

**Evidence:**

- [Enhanced Streamlit Interface](screenshots/Group02_Streamlit_Interface.png)
- [Fixed-Size Retrieval](screenshots/Group02_Streamlit_Fixed_Size.png)
- [Section-Based Retrieval](screenshots/Group02_Streamlit_Section_Based.png)
- [Parent-Child Retrieval](screenshots/Group02_Streamlit_Parent_Child.png)

## 9. AI Answer Correctness Evaluation

A separate evaluation script generated answers for all 15 questions using each retrieval approach.

**Implementation:** `src/evaluate_answers.py`

A total of 45 answer-generation tests were completed.

The generated answers were reviewed against the verified reference answers.

An answer was considered correct only if it provided the requested factual information for the specified academic programme.

### Answer Accuracy Results

| Retrieval Method | Correct Answers | Accuracy |
|---|---:|---:|
| Fixed-Size | 12/15 | 80.00% |
| Section-Based | 13/15 | 86.67% |
| Parent-Child | 15/15 | 100.00% |

Parent-child retrieval achieved the highest answer correctness on this evaluation dataset.

Although section-based retrieval achieved the strongest supporting-page ranking performance, parent-child retrieval produced the most accurate generated answers.

**Results:**

- `results/answer_evaluation.csv`
- `results/Group02_Answer_Evaluation_Reviewed.csv`
- `results/Group02_Answer_Accuracy_Summary.csv`

**Evidence:**

- [Answer Evaluation Output](screenshots/Group02_Answer_Evaluation_Output.png)
- [Answer Evaluation CSV](screenshots/Group02_Answer_Evaluation_CSV.png)
- [Answer Accuracy Summary](screenshots/Group02_Answer_Accuracy_Summary.png)

## 10. System Architecture

The advanced RAG architecture includes:

1. PDF extraction
2. Three chunking strategies
3. Ollama embeddings
4. Separate ChromaDB collections
5. Parent document storage
6. Retrieval method selection
7. Local LLM answer generation
8. Experimental evaluation

**Architecture diagram:** [Group 2 Architecture](diagrams/group2_architecture.md)

**Evidence:** [Architecture Diagram Screenshot](screenshots/Group02_Architecture_Diagram.png)

## 11. Observations

- The baseline RAG system successfully retrieved academic information from PDF documents.
- PDF upload functionality enabled the application to incorporate additional documents.
- Section-based chunking preserved programme and year metadata.
- Parent-child retrieval provided larger contextual sections after searching smaller passages.
- Both enhanced retrieval methods improved supporting-page coverage in the evaluation.
- Section-based retrieval produced the highest MRR@4.
- Parent-child retrieval produced the highest generated-answer correctness.
- Retrieval accuracy and final answer correctness were not identical.
- Evaluation results were affected by the retrieval strategy and the context provided to the language model.

## 12. Limitations

- The advanced comparison used one 20-page academic handbook.
- The evaluation dataset contained 15 factual questions.
- Section detection was tailored to the handbook structure.
- The reported retrieval timings reflect local execution conditions.
- Supporting-page retrieval does not guarantee the answer is present in the retrieved text.
- Parent-child retrieval may return fewer unique parent sections than the number of searched child chunks.
- Further experiments are needed to establish performance on longer and more varied university documents.

## 13. Learning Outcomes

Through this laboratory, I learned how to:

- Develop a local RAG application using LangChain and Ollama.
- Extract text from PDF documents and create vector embeddings.
- Store and retrieve document chunks using ChromaDB.
- Build interactive AI applications using Streamlit.
- Process user-uploaded PDF documents.
- Implement context-aware and hierarchical retrieval strategies.
- Design an evaluation dataset with verified reference answers.
- Measure retrieval performance using Hit@4 and MRR@4.
- Evaluate AI-generated answer correctness.
- Interpret experimental results and explain implementation limitations.

## 14. How to Run the Project

### Prerequisites

- Python 3.12
- Ollama installed
- Required Ollama models downloaded

### Step 1 – Create the virtual environment

From inside `Lab05`:

```powershell
py -3.12 -m venv rag_env
```

Activate it in PowerShell:

```powershell
.\rag_env\Scripts\Activate.ps1
```

### Step 2 – Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### Step 3 – Download Ollama models

```powershell
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
```

Ensure Ollama is running.

### Step 4 – Build the baseline vector database

Place the NSBM handbook PDF in `data/pdfs/`.

```powershell
python src/ingest.py
```

### Step 5 – Build the advanced retrieval indexes

```powershell
python src/hierarchical_rag.py
python src/parent_child_rag.py
```

### Step 6 – Run the basic RAG application

```powershell
python -m streamlit run src/app.py
```

### Step 7 – Run the Group 2 advanced application

```powershell
python -m streamlit run src/group2_app.py
```

### Step 8 – Run the retrieval comparison

```powershell
python src/compare_retrieval.py
```

### Step 9 – Run the answer-generation evaluation

```powershell
python src/evaluate_answers.py
```

The evaluation outputs will be saved in the `results` folder.

## 15. Technical Report

A detailed technical report covering the methodology, retrieval methods, evaluation results, discussion, limitations, and conclusion is available here:

[Group 2 – Technical Report](report/Group02_Technical_Report.md)

**Evidence:**

- [Technical Report – Introduction](screenshots/Group02_Technical_Report_01.png)
- [Technical Report – Experimental Results](screenshots/Group02_Technical_Report_Results.png)

## 16. Conclusion

This laboratory successfully demonstrated the implementation of basic and advanced Retrieval-Augmented Generation.

The basic application retrieved information from academic PDF documents and supported user-uploaded PDFs.

The Group 2 activity compared fixed-size, section-based, and parent-child retrieval methods using a verified 15-question evaluation dataset.

Section-based retrieval achieved the highest supporting-page ranking score, while parent-child retrieval achieved the highest answer accuracy in the evaluated test cases.

The results demonstrate the importance of preserving context and evaluating both retrieval performance and final answer correctness when developing RAG applications.
