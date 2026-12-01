# Final Reflection

**Module:** PUSL3205 – Large Language Models and Generative AI

## 1. Overview

Throughout this module, I developed practical knowledge of machine learning, large language models (LLMs), prompt engineering, Transformer architectures, fine-tuning, Retrieval-Augmented Generation (RAG), and AI agents.

The six laboratory activities helped me understand how these techniques can be implemented, evaluated, and applied to real-world problems. Each practical provided opportunities to develop technical skills, investigate challenges, and understand the capabilities and limitations of generative AI systems.

## 2. Reflection on Laboratory Activities

### Lab 01 – Sentiment Analysis Using Traditional Machine Learning

This laboratory introduced me to text preprocessing, feature extraction, model training, sentiment classification, and performance evaluation.

I learned how traditional machine learning techniques can be used to classify textual data and how preprocessing influences model performance. This activity established a foundation for understanding natural language processing before exploring more advanced language models.

### Lab 02 – AI in Everyday Challenges

In this group activity, we used ChatGPT as a product-development partner to develop SpendWise AI, a proposed budgeting application for university students.

I gained experience in prompt engineering, product conceptualisation, collaborative problem-solving, and AI-generated visual prototyping. I learned that clearly structured prompts can improve the relevance and usefulness of generated responses.

However, a generated product concept and visual prototype do not guarantee that the proposed application is technically feasible or effective without further implementation and testing.

### Lab 03 – Developing a Tiny Transformer Language Model

This laboratory provided practical experience in developing and training a character-level Transformer using PyTorch and the TinyStories dataset.

I gained a better understanding of tokenisation, embeddings, positional embeddings, causal attention, training loss, validation loss, and perplexity.

Comparing two-head and four-head attention configurations helped me understand how architectural decisions can influence model performance. I also learned that decreasing training loss does not necessarily guarantee meaningful or coherent text generation.

### Lab 04 – Fine-Tuning an LLM using LoRA

In this laboratory, I fine-tuned the SmolLM2-360M-Instruct model using Low-Rank Adaptation (LoRA) and a custom customer-support dataset for a fictional computer shop.

I gained practical knowledge of dataset preparation, instruction formatting, parameter-efficient fine-tuning, GPU-based training, model evaluation, and adapter storage.

This activity demonstrated how a pretrained language model can be adapted to a specific domain without updating all its parameters. I also recognised that small training datasets and limited evaluation questions restrict the conclusions that can be drawn about model performance.

### Lab 05 – Retrieval-Augmented Generation (RAG)

This laboratory introduced me to document ingestion, text chunking, embeddings, vector databases, semantic retrieval, and context-aware answer generation.

Using Ollama, ChromaDB, LangChain, and Streamlit, I developed a document-based question-answering system.

As part of the Group 2 activity, I compared fixed-size, section-based, and parent-child retrieval approaches. The evaluation demonstrated that stronger retrieval performance does not necessarily produce the highest answer accuracy.

This activity helped me understand the importance of evaluating both retrieval quality and generated answers when developing reliable RAG systems.

### Lab 06 – AI Agents and Workflow Automation

This laboratory provided practical experience in developing AI agents with tool-calling capabilities, persistent memory, retrieval-based knowledge, and external application integration.

I implemented Python-based agents and developed n8n workflows integrating Ollama, Google Calendar, Google Sheets, Google Docs, and Gmail.

I learned how AI agents can perform actions beyond text generation. Implementing human approval for selected operations demonstrated the importance of maintaining user control when automated systems perform consequential actions.

## 3. Challenges and Problem-Solving

Several technical challenges were encountered throughout the practical activities, including:

- Python dependency and library compatibility issues.
- Limited local computational resources for model training.
- LoRA configuration and fine-tuning errors.
- Irrelevant document retrieval and inaccurate generated answers.
- Incorrect AI agent tool selection and argument formatting.
- Google OAuth authentication and API integration issues.
- Configuration challenges involving Docker and n8n.

These challenges improved my troubleshooting skills and encouraged me to investigate errors, adjust configurations, verify outputs, and evaluate alternative approaches.

## 4. Technical Skills Developed

Through completing the laboratory activities, I developed practical skills in:

- Python programming and natural language processing.
- Prompt engineering and LLM interaction.
- Transformer architecture and language model training.
- Parameter-efficient fine-tuning using LoRA.
- Embeddings, vector databases, and semantic search.
- RAG implementation and evaluation.
- AI agent development and tool integration.
- Workflow automation using n8n.
- Google API integration and OAuth authentication.
- Experimental evaluation and technical documentation.
- Git and GitHub version control.

## 5. Responsible Use and Limitations of AI

The practical activities demonstrated that AI-generated responses should not automatically be considered accurate or reliable.

Language models can generate incorrect information, misunderstand instructions, retrieve irrelevant documents, and select inappropriate tools.

I learned the importance of evaluating generated outputs, protecting sensitive information, securing API credentials, and implementing human oversight where necessary.

These considerations are particularly important when developing AI systems for real-world applications involving personal information or automated decision-making.

## 6. Future Applications

As a Data Science undergraduate, the knowledge gained from this module provides a valuable foundation for future academic research and practical AI development.

I intend to further explore language model evaluation, domain-specific fine-tuning, advanced retrieval techniques, and intelligent AI agents.

Future improvements could include using larger and more representative evaluation datasets, improving retrieval accuracy, implementing stronger validation mechanisms, and developing more reliable and responsible AI applications.

## 7. Conclusion

Completing the six laboratory activities has strengthened my practical understanding of large language models and generative AI, from fundamental natural language processing techniques to advanced language model development and intelligent workflow automation.

Throughout this module, I developed not only technical implementation skills but also the ability to evaluate different AI approaches, identify their limitations, resolve technical challenges, and select appropriate techniques for specific application requirements.

One of the most valuable lessons was understanding that the effectiveness of an AI system depends on more than its ability to generate responses. Data quality, model architecture, retrieval accuracy, evaluation methods, security, and human oversight all contribute to its reliability and practical usefulness.

Maintaining this portfolio also improved my technical documentation, experimental evaluation, problem-solving, and version control skills. As a Data Science undergraduate, the knowledge and experience gained throughout this module provide a strong foundation for future academic research, professional development, and the design of reliable, innovative, and responsible AI solutions. 