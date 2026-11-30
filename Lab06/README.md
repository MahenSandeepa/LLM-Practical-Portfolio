
# Lab 06 – AI Agents and Workflow Automation

**Module:** PUSL3205 – Large Language Models and Generative AI  
**Practical:** Lab 06  
**Tools:** Python, Ollama, n8n, Docker, Google APIs

## 1. Overview

This practical explores the development of AI agents using Python,
local large language models, tool integration, persistent memory,
retrieval-augmented generation (RAG), and workflow automation.

The practical includes an Intelligent University Assistant
prototype integrating Google Calendar, Google Sheets,
Google Docs, and Gmail.

## 2. Technologies Used

- Python
- Ollama and Llama 3.2
- n8n
- Docker Desktop
- Google Calendar API
- Google Sheets API
- Google Docs API
- Gmail API
- SQLite
- ChromaDB

## 3. Practical Tasks

### Task 01 – Environment Setup

Configured the Python environment, installed required
libraries, and verified local Ollama installation.

![Environment Setup](screenshots/Task01_Environment_Setup.png)
![Ollama Verification](screenshots/Task01_Ollama_Verification.png.png)

### Task 02 – Calculator Agent

Developed a Python calculator agent capable of processing
arithmetic requests.

Source: `src/calculator_agent.py`

![Calculator Agent Code](screenshots/Task02_Calculator_Agent_Code.png)
![Calculator Agent Output](screenshots/Task02_Calculator_Agent_Output.png)

### Task 03 – Multi-Tool Agent

Implemented an agent with multiple tool capabilities,
including file operations, date/time retrieval, Notepad
interaction, and system information retrieval.

Source: `src/multi_tool_agent.py`

![Multi-Tool Agent](screenshots/Task03_Multi_Tool_Code.png)
![File Creation](screenshots/Task03_File_Creation.png)
![Date and Time](screenshots/Task03_Date_Time.png)

### Task 04 – Memory Agent

Created a memory-enabled agent using SQLite to retain
information between interactions.

Source: `src/memory_agent.py`

![Memory Storage](screenshots/Task04_Memory_Storage.png)
![Memory Retrieval](screenshots/Task04_Memory_Retrieval.png)
![Memory Persistence](screenshots/Task04_Memory_Persistence.png)

### Task 05 – RAG Agent

Implemented a retrieval-augmented generation agent
capable of retrieving information from university
reference documents before generating responses.

Source: `src/rag_agent.py`

![RAG Setup](screenshots/Task05_RAG_Setup.png)
![RAG Search](screenshots/Task05_RAG_Search.png)
![RAG Memory](screenshots/Task05_RAG_Memory.png)

### Task 06 – Google Calendar Agent

Integrated Google Calendar OAuth authentication
and implemented schedule retrieval and event creation
using Python.

Source: `src/calendar_agent.py`

![Calendar Authentication](screenshots/Task06_Calendar_Authentication.png)
![Calendar Schedule](screenshots/Task06_Calendar_Schedule.png)
![Calendar Event Creation](screenshots/Task06_Calendar_Event_Creation.png)
![Calendar Code 01](screenshots/Task06_Calendar_Code_01.png)
![Calendar Code 02](screenshots/Task06_Calendar_Code_02.png)

### Task 07 – Docker and n8n Setup

Installed Docker Desktop and configured n8n
using a Docker container.

![Docker Verification](screenshots/Task07_Docker_Verification.png)
![n8n Dashboard](screenshots/Task07_n8n_Dashboard.png)

### Task 08 – Basic n8n Workflow

Created and executed a basic n8n workflow
using a manual trigger and Edit Fields node.

![Basic Workflow](screenshots/Task08_Basic_n8n_Workflow.png)
![Workflow Execution](screenshots/Task08_Basic_n8n_Execution.png)

### Task 09 – Ollama AI Agent in n8n

Integrated Ollama with n8n and configured
conversation memory for the AI Agent.

![Ollama Workflow](screenshots/Task09_Ollama_Workflow.png)
![Ollama Chat](screenshots/Task09_Ollama_Chat.png)
![Ollama Memory](screenshots/Task09_Ollama_Memory.png)

### Task 10 – Google Calendar AI Tool

Configured Google Calendar as an AI tool
for retrieving calendar events.

![Calendar AI Setup](screenshots/Task10_Google_Calendar_AI_Setup.png)
![Calendar Get Events](screenshots/Task10_Google_Calendar_Get_Events.png)

### Task 11 – Human Review for Calendar Actions

Configured a Human Review approval mechanism
for Google Calendar event creation.

Tested approved and rejected requests.

![Human Review](screenshots/Task11_Calendar_Human_Review.png)
![Approval Rejected](screenshots/Task11_Calendar_Approval_Rejected.png)
![Approval Approved](screenshots/Task11_Calendar_Approval_Approved.png)

### Task 12 – Export n8n Workflows

Exported the n8n workflows as JSON files
for reproducibility and submission.

![Workflow Exports](screenshots/Task12_n8n_Workflow_Exports.png)

### Task 13 – Google Sheets Student Records

Created a sample student-record spreadsheet
containing fictional student information.

![Student Records](screenshots/Task13_Google_Sheets_Student_Records.png)

### Task 14 – Student Lookup

Integrated Google Sheets retrieval with the AI Agent
and tested student lookup by Student_ID.

![Student Lookup](screenshots/Task14_Google_Sheets_Student_Lookup.png)

### Task 15 – Calendar Approval Verification

Retested the Google Calendar Human Review mechanism.

![Calendar Approval](screenshots/Task15_Calendar_Approval_Verification.png)

### Task 16 – Google Sheets Update Rejection

Configured approval-protected student-record
updates and tested rejection.

![Update Rejected](screenshots/Task16_Google_Sheets_Update_Rejected.png)

### Task 17 – Google Sheets Update Approval

Tested an approved student status update.

![Update Approved](screenshots/Task17_Google_Sheets_Update_Approved.png)

### Task 18 – Google Docs Creation

Created a student report document using n8n
and Google Docs.

![Google Docs Created](screenshots/Task18_Google_Docs_Created.png)

### Task 19 – Google Docs Content Insertion

Used a Google Docs update operation to insert
a sample student enrollment report.

![Document Updated](screenshots/Task19_Google_Docs_Content_Inserted.png)

### Task 20 – Gmail Notification

Configured a Gmail node and tested
sending a student-report notification email.

![Gmail Notification](screenshots/Task20_Gmail_Notification_Sent.png)

### Task 21 – Final Workflow Export

Exported the Intelligent University Assistant
workflow for portfolio documentation.

![Final Workflow Export](screenshots/Task21_Final_Workflow_Export.png)

## 4. Implemented Features

The practical demonstrates:

- Tool-using Python AI agents
- Local LLM integration using Ollama
- Persistent memory with SQLite
- University-document RAG
- Google Calendar integration
- Human approval for protected actions
- Google Sheets record retrieval and updates
- Google Docs document creation and content insertion
- Gmail notification sending
- Workflow automation using n8n

The Google Docs update and Gmail notification
were also tested through n8n nodes.
These operations should not be interpreted as
fully autonomous AI Agent actions.

## 5. Workflow Exports

The exported n8n workflows are available in:

`workflows/`

Files:

- `Lab06_Basic_Workflow.json`
- `Lab06_Ollama_AI_Agent.json`
- `Lab06_Final_Intelligent_University_Assistant.json`

## 6. Security Considerations

OAuth credentials, access tokens, local databases,
and Python virtual environments are excluded
from version control.

Exported workflows must be checked for
private data before publication.

## 7. Learning Outcomes

Through this practical, I gained experience in:

- Designing tool-using AI agents
- Integrating locally hosted language models
- Managing agent memory
- Using retrieval-augmented generation
- Building automated workflows in n8n
- Authenticating Google APIs using OAuth2
- Implementing human approval for sensitive operations
- Testing and documenting multi-tool systems

## 8. Conclusion

Lab 06 demonstrates how AI agents can interact
with external tools, retrieve relevant information,
maintain memory, and support workflow automation.

The Intelligent University Assistant prototype
demonstrates practical integrations for student-record
management, calendar operations, document generation,
and email notifications.
