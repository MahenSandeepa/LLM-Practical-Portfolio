import csv
import time
from pathlib import Path

from langchain_ollama import OllamaLLM

from compare_retrieval import (
    load_evaluation_dataset,
    initialize_retrievers,
    retrieve_documents,
    COLLECTIONS,
    RESULTS_DIR,
)


BASE_DIR = Path(__file__).resolve().parent.parent

LLM_MODEL = "llama3.2:3b"

OUTPUT_FILE = RESULTS_DIR / "answer_evaluation.csv"


def generate_answer(question, documents, llm):
    if not documents:
        return "I could not find relevant information in the handbook."

    context_parts = []

    for index, document in enumerate(documents, start=1):
        context_parts.append(
            f"Source {index}\n"
            f"Document: {document.metadata.get('source', 'Unknown')}\n"
            f"Page: {document.metadata.get('page', 'Unknown')}\n"
            f"Content:\n{document.page_content}"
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


def save_results(rows):
    fieldnames = [
        "question_id",
        "question",
        "method",
        "reference_answer",
        "generated_answer",
        "retrieved_pages",
        "retrieval_time_seconds",
        "generation_time_seconds",
        "correctness",
        "review_notes",
    ]

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    questions = load_evaluation_dataset()
    stores, parent_store = initialize_retrievers()

    llm = OllamaLLM(
        model=LLM_MODEL,
        temperature=0
    )

    results = []

    total_tests = len(questions) * len(COLLECTIONS)

    print("=" * 65)
    print("GROUP 2 - AI ANSWER CORRECTNESS EVALUATION")
    print("=" * 65)
    print("Questions:", len(questions))
    print("Retrieval methods:", len(COLLECTIONS))
    print("Total tests:", total_tests)

    test_number = 0

    for item in questions:
        question = item["question"]
        reference_answer = item["reference_answer"]

        for method in COLLECTIONS:
            test_number += 1

            print(
                f"\n[{test_number}/{total_tests}] "
                f"Question {item['id']} - {method}",
                flush=True
            )

            try:
                start_retrieval = time.perf_counter()

                documents = retrieve_documents(
                    method,
                    question,
                    item["source_document"],
                    stores,
                    parent_store
                )

                retrieval_time = (
                    time.perf_counter() - start_retrieval
                )

                start_generation = time.perf_counter()

                answer = generate_answer(
                    question,
                    documents,
                    llm
                )

                generation_time = (
                    time.perf_counter() - start_generation
                )

                retrieved_pages = [
                    document.metadata.get("page")
                    for document in documents
                ]

                print("Reference:", reference_answer)
                print("Generated:", answer.replace("\n", " ")[:250])
                print(
                    f"Retrieval: {retrieval_time:.3f}s | "
                    f"Generation: {generation_time:.3f}s",
                    flush=True
                )

                review_notes = ""

            except Exception as error:
                answer = ""
                retrieved_pages = []
                retrieval_time = 0
                generation_time = 0
                review_notes = f"Execution error: {error}"

                print("ERROR:", error, flush=True)

            results.append({
                "question_id": item["id"],
                "question": question,
                "method": method,
                "reference_answer": reference_answer,
                "generated_answer": answer,
                "retrieved_pages": str(retrieved_pages),
                "retrieval_time_seconds": round(
                    retrieval_time, 4
                ),
                "generation_time_seconds": round(
                    generation_time, 4
                ),
                "correctness": "",
                "review_notes": review_notes,
            })

            # Save after every test to preserve progress
            save_results(results)

    print("\n" + "=" * 65)
    print("ANSWER GENERATION COMPLETED")
    print("=" * 65)

    print("Total test records:", len(results))
    print("Results saved to:", OUTPUT_FILE)
    print(
        "Next: Review generated answers against "
        "the verified reference answers."
    )


if __name__ == "__main__":
    main()

