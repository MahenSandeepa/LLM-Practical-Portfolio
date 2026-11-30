import csv
import json
import time
from pathlib import Path

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

# Project configuration

BASE_DIR = Path(__file__).resolve().parent.parent

DB_DIR = BASE_DIR / "chroma_db"

EVALUATION_FILE = (
    BASE_DIR / "data" / "evaluation" / "rag_evaluation.json"
)

PARENT_FILE = BASE_DIR / "results" / "parent_sections.json"

RESULTS_DIR = BASE_DIR / "results"

EMBEDDING_MODEL = "qwen3-embedding:0.6b"

TOP_K = 4

COLLECTIONS = {
    "Fixed-Size": "university_documents",
    "Section-Based": "university_sections",
    "Parent-Child": "university_child_chunks",
}

# Load evaluation questions


def load_evaluation_dataset():

    with open(EVALUATION_FILE, "r", encoding="utf-8") as file:
        questions = json.load(file)

    print("Evaluation questions loaded:", len(questions))

    return questions


# Initialize vector stores once

def initialize_retrievers():

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL
    )

    stores = {}

    for method, collection in COLLECTIONS.items():

        stores[method] = Chroma(
            collection_name=collection,
            embedding_function=embeddings,
            persist_directory=str(DB_DIR)
        )

    with open(PARENT_FILE, "r", encoding="utf-8") as file:
        parent_store = json.load(file)

    return stores, parent_store


# Retrieve context using each method

def retrieve_documents(
    method,
    question,
    source_document,
    stores,
    parent_store
):

    # Restrict retrieval to the evaluated handbook.
    # This prevents previously uploaded PDFs in the baseline collection from affecting the test.

    source_filter = {
        "source": source_document
    }

    documents = stores[method].similarity_search(
        question,
        k=TOP_K,
        filter=source_filter
    )

    if method != "Parent-Child":
        return documents

    # Parent-child method:
    # Search child chunks, return their full parents.

    parent_results = []
    seen_parent_ids = set()

    for child in documents:

        parent_id = child.metadata.get("parent_id")

        if not parent_id or parent_id in seen_parent_ids:
            continue

        seen_parent_ids.add(parent_id)

        parent_data = parent_store.get(parent_id)

        if parent_data is None:
            continue

        parent_results.append(
            Document(
                page_content=parent_data["content"],
                metadata=parent_data["metadata"]
            )
        )

    return parent_results


# Score retrieved document pages

def evaluate_retrieval(documents, expected_pages, source_document):

    expected_pages = set(expected_pages)

    first_correct_rank = None
    retrieved_pages = []

    for rank, document in enumerate(documents, start=1):

        page = document.metadata.get("page")
        source = document.metadata.get("source")

        retrieved_pages.append(page)

        if (
            first_correct_rank is None
            and source == source_document
            and page in expected_pages
        ):
            first_correct_rank = rank

    hit = 1 if first_correct_rank is not None else 0

    reciprocal_rank = (
        1 / first_correct_rank
        if first_correct_rank is not None
        else 0
    )

    return {
        "hit_at_4": hit,
        "reciprocal_rank": reciprocal_rank,
        "first_correct_rank": first_correct_rank,
        "retrieved_pages": retrieved_pages
    }

# Run evaluation

def run_evaluation():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    questions = load_evaluation_dataset()

    stores, parent_store = initialize_retrievers()

    detailed_results = []

    print("\nStarting Group 2 retrieval comparison...")
    print("Methods:", ", ".join(COLLECTIONS))
    print("Top K:", TOP_K)

    for item in questions:

        question_id = item["id"]
        question = item["question"]
        expected_pages = item["source_pages"]
        source_document = item["source_document"]

        print(f"\nQuestion {question_id}: {question}")

        for method in COLLECTIONS:

            start_time = time.perf_counter()

            documents = retrieve_documents(
                method,
                question,
                source_document,
                stores,
                parent_store
            )

            elapsed = time.perf_counter() - start_time

            metrics = evaluate_retrieval(
                documents,
                expected_pages,
                source_document
            )

            row = {
                "question_id": question_id,
                "question": question,
                "category": item["category"],
                "method": method,
                "expected_pages": str(expected_pages),
                "retrieved_pages": str(
                    metrics["retrieved_pages"]
                ),
                "hit_at_4": metrics["hit_at_4"],
                "reciprocal_rank": metrics["reciprocal_rank"],
                "first_correct_rank": metrics[
                    "first_correct_rank"
                ],
                "retrieval_time_seconds": round(elapsed, 4)
            }

            detailed_results.append(row)

            print(
                f"  {method}: "
                f"Hit={metrics['hit_at_4']} | "
                f"Rank={metrics['first_correct_rank']} | "
                f"Time={elapsed:.3f}s"
            )

    return detailed_results


# Calculate summary metrics

def summarize_results(results):

    summary = []

    for method in COLLECTIONS:

        method_results = [
            row for row in results
            if row["method"] == method
        ]

        total = len(method_results)

        hits = sum(
            row["hit_at_4"]
            for row in method_results
        )

        mrr = sum(
            row["reciprocal_rank"]
            for row in method_results
        ) / total

        avg_time = sum(
            row["retrieval_time_seconds"]
            for row in method_results
        ) / total

        summary.append({
            "method": method,
            "questions": total,
            "hits": hits,
            "hit_at_4_percent": round(
                hits / total * 100, 2
            ),
            "mrr_at_4": round(mrr, 4),
            "avg_retrieval_seconds": round(
                avg_time, 4
            )
        })

    return summary


# Save evaluation results

def save_csv(path, rows):

    if not rows:
        return

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    detailed_results = run_evaluation()

    summary = summarize_results(detailed_results)

    save_csv(
        RESULTS_DIR / "retrieval_detailed_results.csv",
        detailed_results
    )

    save_csv(
        RESULTS_DIR / "retrieval_comparison_summary.csv",
        summary
    )

    with open(
        RESULTS_DIR / "retrieval_comparison_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=2)

    print("\n" + "=" * 75)
    print("GROUP 2 - RETRIEVAL COMPARISON SUMMARY")
    print("=" * 75)

    print(
        f"{'Method':<18}"
        f"{'Hit@4 (%)':<14}"
        f"{'MRR@4':<12}"
        f"{'Avg Time (s)':<14}"
    )

    print("-" * 75)

    for row in summary:

        print(
            f"{row['method']:<18}"
            f"{row['hit_at_4_percent']:<14.2f}"
            f"{row['mrr_at_4']:<12.4f}"
            f"{row['avg_retrieval_seconds']:<14.4f}"
        )

    print("\nResults saved in:", RESULTS_DIR)
    print("Comparison completed!")


if __name__ == "__main__":
    main()


