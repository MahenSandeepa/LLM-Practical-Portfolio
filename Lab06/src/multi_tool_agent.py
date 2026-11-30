import os
import platform
import subprocess
import time
from pathlib import Path
from datetime import datetime

import pyautogui
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama

# Reuse the calculator tool from Part A
from calculator_agent import calculator


# --------------------------------------------------
# Project directories
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"


# --------------------------------------------------
# Tool 2: Date and Time
# --------------------------------------------------

@tool
def get_date_time() -> str:
    """Return the current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# --------------------------------------------------
# Tool 3: Windows Notepad
# --------------------------------------------------

@tool
def open_notepad(text: str) -> str:
    """Open Windows Notepad and type the provided text."""

    subprocess.Popen(["notepad.exe"])
    time.sleep(3)

    pyautogui.write(text, interval=0.06)

    return f"Opened Notepad and typed: {text}"


# --------------------------------------------------
# Tool 4: File Search
# --------------------------------------------------

@tool
def search_files(extension: str) -> str:
    """Search for files by extension inside the Lab06 project."""

    ext = extension.strip().lower().lstrip(".")

    if not ext.isalnum():
        return "Invalid file extension."

    matches = []

    for root, dirs, files in os.walk(BASE_DIR):
        # Exclude the virtual environment
        dirs[:] = [
            directory
            for directory in dirs
            if directory != "agent_env"
        ]

        for filename in files:
            if filename.lower().endswith(f".{ext}"):
                path = Path(root) / filename
                matches.append(str(path.relative_to(BASE_DIR)))

                if len(matches) >= 30:
                    break

        if len(matches) >= 30:
            break

    return (
        "\n".join(matches)
        if matches
        else "No matching files found."
    )


# --------------------------------------------------
# Tool 5: Text File Creation
# --------------------------------------------------

@tool
def create_text_file(filename: str, content: str) -> str:
    """Create a text file inside the Lab06/results directory."""

    if (
        Path(filename).name != filename
        or not filename.endswith(".txt")
        or filename in {".", ".."}
    ):
        return "Only simple .txt filenames are allowed."

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    path = RESULTS_DIR / filename

    if path.exists():
        return f"File already exists: {path}"

    path.write_text(content, encoding="utf-8")

    return f"Created file: {path}"


# --------------------------------------------------
# Tool 6: System Information
# --------------------------------------------------

@tool
def system_information() -> str:
    """Return operating system, processor, CPU core count, and RAM."""

    import ctypes

    memory_gb = "Unavailable"

    if platform.system() == "Windows":

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(status)

        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            memory_gb = (
                f"{status.ullTotalPhys / (1024 ** 3):.2f} GB"
            )

    return (
        f"Operating System: {platform.platform()}\n"
        f"Processor: {platform.processor()}\n"
        f"Logical CPU Cores: {os.cpu_count()}\n"
        f"RAM: {memory_gb}"
    )


# --------------------------------------------------
# Register all six tools
# --------------------------------------------------

tools = [
    calculator,
    get_date_time,
    open_notepad,
    search_files,
    create_text_file,
    system_information,
]

tool_map = {registered_tool.name: registered_tool for registered_tool in tools}


# --------------------------------------------------
# Initialize Ollama and bind the tools
# --------------------------------------------------

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

agent = llm.bind_tools(tools)


# --------------------------------------------------
# Normalize tool arguments
# --------------------------------------------------

def normalize_tool_arguments(arguments):
    """
    Handle both standard LangChain tool arguments
    and nested arguments sometimes returned by Ollama.
    """

    if not isinstance(arguments, dict):
        return arguments

    # Example:
    # {
    #   "type": "function",
    #   "function": "open_notepad",
    #   "parameters": {"text": "Hello Students"}
    # }

    if isinstance(arguments.get("parameters"), dict):
        return arguments["parameters"]

    # Some models return arguments inside a function object
    function_data = arguments.get("function")

    if isinstance(function_data, dict):
        nested_arguments = function_data.get("arguments")

        if isinstance(nested_arguments, dict):
            return nested_arguments

    return arguments


# --------------------------------------------------
# Agent execution loop
# --------------------------------------------------

def run_agent(question):

    messages = [
        SystemMessage(
            content=(
                "You are a helpful Windows desktop AI assistant. "
                "Use the registered tools to complete user requests. "
                "For calculations, use the calculator tool. "
                "For dates and times, use get_date_time. "
                "For Notepad requests, use open_notepad. "
                "For file searches, use search_files. "
                "For file creation, use create_text_file. "
                "For computer specifications, use system_information. "
                "All file searches are restricted to the Lab06 folder. "
                "All file creation is restricted to Lab06/results. "
                "Do not claim an action succeeded if the tool failed. "
                "Always use the result returned by the tool."
            )
        ),
        HumanMessage(content=question),
    ]

    for _ in range(5):

        response = agent.invoke(messages)
        messages.append(response)

        # If there are no tool calls, display the answer
        if not response.tool_calls:
            print("\nAgent:", response.content)
            return

        # Execute requested tools
        for call in response.tool_calls:

            name = call["name"]

            print("\nTool:", name)
            print("Raw Arguments:", call["args"])

            # FIX: normalize nested Ollama arguments
            arguments = normalize_tool_arguments(call["args"])

            print("Normalized Arguments:", arguments)

            selected_tool = tool_map.get(name)

            if selected_tool is None:
                result = f"Unknown tool: {name}"

            else:
                try:
                    result = selected_tool.invoke(arguments)

                except Exception as error:
                    result = f"Tool error: {error}"

            print("Tool Result:", result)

            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=call["id"]
                )
            )

    print("\nAgent stopped after reaching the tool-call limit.")


# --------------------------------------------------
# Main program
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 50)
    print("LAB 06 - MULTI-TOOL AI AGENT")
    print("Model: llama3.2:3b")
    print("Available tools:", ", ".join(tool_map.keys()))
    print("Type 'exit' to quit.")
    print("=" * 50)

    while True:

        question = input("\nYou: ").strip()

        if question.lower() == "exit":
            print("\nAgent stopped.")
            break

        if question:
            try:
                run_agent(question)
            except Exception as error:
                print(f"\nAgent execution error: {error}")

