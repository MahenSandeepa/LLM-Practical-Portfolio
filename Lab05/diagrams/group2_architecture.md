
# Group 2 – Context-Aware / Hierarchical RAG Architecture

```mermaid
flowchart TD
    A["NSBM Computing Awards Handbook"] --> B["PDF Text Extraction"]

    B --> C{"Chunking Strategy"}

    C --> D["Fixed-Size Chunking (800 characters)"]
    C --> E["Section-Based Chunking (Programme and Year)"]
    C --> F["Parent-Child Chunking (300-character children)"]

    D --> G["ChromaDB: university_documents"]
    E --> H["ChromaDB: university_sections"]
    F --> I["ChromaDB: university_child_chunks"]

    F --> J["Parent Section Store (JSON)"]

    K["User Question"] --> L["Streamlit Method Selector"]
    L --> M["Query Embedding: Ollama"]

    M --> G
    M --> H
    M --> I

    G --> N["Retrieved Context"]
    H --> N

    I --> O["Find Matching Parent Sections"]
    J --> O
    O --> N

    N --> P["Llama 3.2 3B"]
    P --> Q["Generated Answer and Supporting Sources"]

    R["15-Question Evaluation Dataset"] --> S["Hit@4, MRR@4, Retrieval Time"]
    G -.-> S
    H -.-> S
    I -.-> S
```
