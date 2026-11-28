
from parent_child_rag import search_parent_child


question = "What is the Artificial Intelligence module code?"

results = search_parent_child(question, k=4)

print("Question:", question)
print("Retrieved parent sections:", len(results))

for i, document in enumerate(results, start=1):
    print("\nResult:", i)
    print("Programme:", document.metadata.get("programme"))
    print("Section:", document.metadata.get("section"))
    print("Page:", document.metadata.get("page"))
    print("Text preview:", document.page_content[:250])







