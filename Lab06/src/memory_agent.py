import sqlite3
from pathlib import Path

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage,
)

from calculator_agent import calculator


# --------------------------------------------------
# Step 1: SQLite Database Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATABASE_PATH = BASE_DIR / "results" / "agent_memory.db"

DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)


def initialize_database():
    """Create the memory table if it does not already exist."""

    with sqlite3.connect(DATABASE_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)


# --------------------------------------------------
# Step 2: Memory Storage Tool
# --------------------------------------------------

@tool
def save_memory(key: str, value: str) -> str:
    """Save a user fact under a key, such as name or university."""

    key = key.strip().lower()
    value = value.strip()

    if not key or not value:
        return "Memory key and value must not be empty."

    with sqlite3.connect(DATABASE_PATH) as conn:
        conn.execute(
            """
            INSERT INTO memories (key, value)
            VALUES (?, ?)
            ON CONFLICT(key)
            DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )

    return f"Successfully saved {key}: {value}"


# --------------------------------------------------
# Step 3: Memory Search Tool
# --------------------------------------------------

@tool
def search_memory(key: str) -> str:
    """Retrieve a previously stored user fact by its key."""

    key = key.strip().lower()

    with sqlite3.connect(DATABASE_PATH) as conn:
        row = conn.execute(
            "SELECT value FROM memories WHERE key = ?",
            (key,),
        ).fetchone()

    if row:
        return f"{key}: {row[0]}"

    return f"No stored memory found for {key}."


# --------------------------------------------------
# Step 4: Initialize Database
# --------------------------------------------------

initialize_database()


# --------------------------------------------------
# Step 5: Register Tools
# --------------------------------------------------

tools = [
    calculator,
    save_memory,
    search_memory,
]

tool_map = {registered_tool.name: registered_tool for registered_tool in tools}


# --------------------------------------------------
# Step 6: Initialize Ollama
# --------------------------------------------------

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0,
)

agent = llm.bind_tools(tools)


# --------------------------------------------------
# Step 7: Normalize Ollama Tool Arguments
# --------------------------------------------------

def normalize_arguments(arguments):
    """
    Handle both regular LangChain arguments
    and nested arguments returned by Ollama.
    """

    if not isinstance(arguments, dict):
        return arguments

    # Nested parameters format
    if isinstance(arguments.get("parameters"), dict):
        return arguments["parameters"]

    # Alternative nested function format
    function_data = arguments.get("function")

    if isinstance(function_data, dict):
        nested = function_data.get("arguments")

        if isinstance(nested, dict):
            return nested

    return arguments


# --------------------------------------------------
# Step 8: Agent Execution Loop
# --------------------------------------------------

def run_agent(question):

    messages = [
        SystemMessage(
            content=(
                "You are a helpful AI assistant with persistent SQLite memory. "
                "When the user asks you to remember information, "
                "call save_memory with an appropriate key and value. "
                "When the user asks about previously stored information, "
                "call search_memory using the appropriate key. "
                "For mathematical calculations, call calculator. "
                "Never invent stored information. "
                "Never claim that a tool succeeded if it failed. "
                "Always respect the tool result."
            )
        ),
        HumanMessage(content=question),
    ]

    for _ in range(5):

        response = agent.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            print("\nAgent:", response.content)
            return

        for call in response.tool_calls:

            name = call["name"]
            arguments = normalize_arguments(call["args"])

            print("\nTool:", name)
            print("Arguments:", arguments)

            selected_tool = tool_map.get(name)

            if selected_tool is None:
                result = f"Unknown tool: {name}"

            else:
                try:
                    result = selected_tool.invoke(arguments)

                except Exception as error:
                    result = f"Tool error: {error}"

            print("Result:", result)

            # --------------------------------------------------
            # FIX: Return successful memory retrievals directly
            # --------------------------------------------------

            if (
                name == "search_memory"
                and not str(result).startswith("No stored memory")
                and not str(result).startswith("Tool error:")
            ):
                print("\nAgent:", result)
                return

            # Also acknowledge successful memory saves directly
            if (
                name == "save_memory"
                and str(result).startswith("Successfully saved")
            ):
                print("\nAgent:", result)
                return

            # Send other tool results back to the LLM
            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=call["id"],
                )
            )

    print("\nAgent stopped after reaching the tool-call limit.")


# --------------------------------------------------
# Step 9: Main Program
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 55)
    print("LAB 06 - SQLITE MEMORY AI AGENT")
    print("Model: llama3.2:3b")
    print("Database:", DATABASE_PATH)
    print("Available Tools:", ", ".join(tool_map.keys()))
    print("Type 'exit' to quit.")
    print("=" * 55)

    while True:

        question = input("\nYou: ").strip()

        if question.lower() == "exit":
            print("\nAgent stopped.")
            break

        if question:
            try:
                run_agent(question)

            except Exception as error:
                print("\nAgent execution error:", error)



