
# Group 2 – Context-Aware / Hierarchical RAG

## PUSL3205 – Large Language Models and Generative AI
### Lab 05: Advanced Retrieval-Augmented Generation

---

## 1. Introduction

Retrieval-Augmented Generation (RAG) combines information retrieval with large language models to answer questions using external knowledge sources.

Traditional RAG implementations commonly divide documents into fixed-size text chunks. However, this approach may separate related academic information or remove important context from retrieved passages.

This project investigates whether context-aware and hierarchical retrieval strategies improve the performance of a university knowledge assistant.

Three approaches were implemented and compared:

1. Fixed-Size Chunking
2. Section-Based Chunking
3. Parent-Child Retrieval

The system uses the NSBM Computing Awards Handbook as its academic knowledge source.

## 2. Objectives

- Develop a baseline RAG system using fixed-size document chunks.
- Implement section-aware chunking that preserves academic programme and year information.
- Implement parent-child retrieval using smaller searchable chunks linked to larger sections.
- Compare retrieval effectiveness across the three methods.
- Evaluate the correctness of AI-generated answers.
- Demonstrate the approaches through a Streamlit interface.

## 3. Technologies Used

- Python 3.12
- LangChain
- ChromaDB
- Ollama
- Llama 3.2 3B
- qwen3-embedding:0.6b
- PyMuPDF
- Streamlit
- Visual Studio Code

## 4. Dataset and Knowledge Source

The NSBM Computing Awards Handbook was used as the primary document.

The handbook contains 20 PDF pages covering degree programmes, academic structures, module codes, internships, project requirements, and career prospects.

A manually prepared evaluation dataset contains 15 questions, reference answers, and supporting PDF page numbers.

The reference answers were subsequently verified against extracted handbook text.

## 5. System Architecture

The architecture includes:

1. PDF document extraction using PyMuPDF.
2. Document chunking using three strategies.
3. Vector embedding generation using Ollama.
4. Storage and similarity search using ChromaDB.
5. Retrieval of supporting handbook passages.
6. Answer generation using Llama 3.2 3B.
7. A Streamlit interface for comparing the retrieval methods.

The architecture diagram is available at:

`diagrams/group2_architecture.md`

## 6. Retrieval Methods

### 6.1 Fixed-Size Chunking

The baseline implementation divides extracted PDF text into chunks of 800 characters with an overlap of 100 characters.

The chunks are stored in the `university_documents` ChromaDB collection.

This approach is straightforward but does not explicitly preserve academic section boundaries.

### 6.2 Section-Based Chunking

The section-based implementation uses programme page ranges and academic year headings to organize handbook content.

Programme and section metadata are added to the retrieved documents.

Long sections may be divided into smaller passages while preserving their metadata.

The implementation extracted 35 academic sections and indexed 37 section chunks.

The collection is named `university_sections`.

### 6.3 Parent-Child Retrieval

Parent-child retrieval uses larger academic sections as parent documents.

Each parent is divided into smaller child chunks of 300 characters with 50 characters of overlap.

The smaller child chunks are embedded and searched using ChromaDB.

When a child matches a query, its associated parent section is retrieved and provided as context to the language model.

The implementation generated:

- 35 parent sections
- 155 child chunks

Child embeddings are stored in the `university_child_chunks` collection.

Parent document content and metadata are stored separately in `results/parent_sections.json`.

## 7. Experimental Methodology

The three methods were evaluated using the same 15 academic questions and the same embedding model.

The retrieval experiment used four initial search results per question.

The following metrics were recorded:

**Hit@4:** Whether an expected supporting PDF page appeared among the returned passages.

**MRR@4:** The reciprocal rank of the first passage from an expected supporting page, averaged over all questions.

**Average Retrieval Time:** Mean time required to retrieve relevant context, excluding language model generation.

A separate answer-generation experiment produced 45 responses:

15 questions × 3 retrieval methods.

Generated answers were reviewed against the verified reference answers.

Answer correctness was scored using a strict criterion: responses had to provide the correct requested information for the specified academic programme. Incorrect, missing, or ambiguous answers were not counted as correct.

## 8. Retrieval Evaluation Results

| Method | Hit@4 | MRR@4 | Average Retrieval Time |
|---|---:|---:|---:|
| Fixed-Size | 80.00% | 0.7333 | 0.3434 s |
| Section-Based | 100.00% | 0.8556 | 0.2052 s |
| Parent-Child | 100.00% | 0.6333 | 0.1916 s |

Both enhanced methods achieved higher supporting-page coverage than the fixed-size baseline.

Section-based chunking achieved the highest MRR@4, indicating better placement of relevant pages within the retrieved results.

Parent-child retrieval recorded the lowest average retrieval time in this run.

## 9. AI-Generated Answer Correctness

| Method | Correct Answers | Accuracy |
|---|---:|---:|
| Fixed-Size | 12/15 | 80.00% |
| Section-Based | 13/15 | 86.67% |
| Parent-Child | 15/15 | 100.00% |

Parent-child retrieval achieved the highest answer accuracy on the evaluation dataset.

The fixed-size implementation produced incorrect or ambiguous responses for questions involving the Computer Science internship year and certain honours project codes.

Section-based retrieval produced incorrect or missing answers for two honours project code questions.

Parent-child retrieval answered all 15 questions correctly in this experiment.

## 10. Discussion

The experiment demonstrates that retrieval quality and answer correctness are related but not identical.

Section-based retrieval achieved the strongest page-ranking performance, while parent-child retrieval achieved the highest generated-answer correctness.

A possible explanation is that parent-child retrieval supplies larger contextual sections after identifying relevant smaller passages. This can help the language model distinguish between similar academic module codes.

However, the current experiment does not isolate context size as the sole cause of the observed difference.

The findings support the usefulness of evaluating both retrieval metrics and final answers instead of relying on a single metric.

## 11. Limitations

- The evaluation used one academic handbook containing 20 PDF pages.
- Only 15 evaluation questions were tested.
- The evaluation questions primarily concern factual academic information.
- Section detection depends on handbook-specific programme page ranges and recognizable year headings.
- The baseline database may contain previously uploaded documents, although the comparison filters retrieval by the evaluated handbook.
- Parent-child retrieval can return fewer than four distinct parent sections when multiple matching child chunks share the same parent.
- Supporting-page retrieval does not guarantee that the exact answer appears in the retrieved passage.
- Retrieval timings were collected from local executions and may vary with system conditions.
- The results do not establish performance across all university documents or longer handbooks.

## 12. Conclusion

The project successfully implemented and compared fixed-size, section-based, and parent-child retrieval for a university knowledge assistant.

Both enhanced approaches achieved 100% supporting-page Hit@4 in the 15-question evaluation.

Section-based retrieval provided the strongest ranking performance, with an MRR@4 of 0.8556.

Parent-child retrieval achieved the highest generated-answer accuracy, correctly answering all 15 questions.

These findings suggest that preserving academic context can improve RAG performance for structured university handbook questions.

Further evaluation using larger handbooks, more diverse questions, and repeated experiments is recommended.

## 13. Supporting Project Files

- `src/ingest.py` – Baseline PDF ingestion
- `src/rag_pipeline.py` – Basic RAG pipeline
- `src/hierarchical_rag.py` – Section-based chunking
- `src/parent_child_rag.py` – Parent-child retrieval
- `src/compare_retrieval.py` – Retrieval comparison
- `src/evaluate_answers.py` – Answer-generation evaluation
- `src/group2_app.py` – Enhanced Streamlit interface
- `data/evaluation/rag_evaluation.json` – Evaluation dataset
- `results/retrieval_comparison_summary.csv` – Retrieval summary
- `results/answer_evaluation.csv` – Original generated answers
- `results/Group02_Answer_Evaluation_Reviewed.csv` – Reviewed answers
- `results/Group02_Answer_Accuracy_Summary.csv` – Accuracy summary
- `diagrams/group2_architecture.md` – Architecture diagram

## 14. Future Improvements

Future work could include:

- Testing longer university handbooks.
- Expanding the evaluation question set.
- Improving automatic heading and section detection.
- Evaluating questions requiring information from multiple sections.
- Measuring repeated-run variability in accuracy and latency.
- Exploring more advanced hierarchical retrieval and reranking approaches.
