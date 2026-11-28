
import json
from pathlib import Path
import pymupdf

BASE_DIR = Path(__file__).resolve().parent.parent

EVALUATION_FILE = (
    BASE_DIR / "data" / "evaluation" / "rag_evaluation.json"
)

PDF_DIR = BASE_DIR / "data" / "pdfs"


with open(EVALUATION_FILE, "r", encoding="utf-8") as file:
    questions = json.load(file)

print("Total evaluation questions:", len(questions))

for item in questions:
    pdf_path = PDF_DIR / item["source_document"]

    print("\n" + "=" * 60)
    print("Question ID:", item["id"])
    print("Question:", item["question"])
    print("Reference answer:", item["reference_answer"])
    print("Expected pages:", item["source_pages"])

    with pymupdf.open(pdf_path) as pdf:
        for page_number in item["source_pages"]:
            if not 1 <= page_number <= len(pdf):
                print("INVALID PAGE NUMBER:", page_number)
                continue

            text = pdf[page_number - 1].get_text("text")

            print(f"\n--- PDF Page {page_number} ---")
            print(text[:2500])

print("\nVerification text extraction completed.")
print("Review the extracted pages against the reference answers.")

