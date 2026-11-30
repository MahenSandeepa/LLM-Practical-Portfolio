import re
import time
import subprocess
from decimal import Decimal
import pyautogui

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage


# Step 1: Initialize the local LLM
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# Step 2: Create the calculator tool
@tool
def calculator(expression: str) -> str:
    """Open Windows Calculator and calculate a simple expression such as 25*4."""

    pattern = r"^\s*(-?\d+(?:\.\d+)?)\s*([+\-*/])\s*(-?\d+(?:\.\d+)?)\s*$"
    match = re.fullmatch(pattern, expression)

    if not match:
        return "Please provide two numbers with +, -, * or /."

    first, operator, second = match.groups()
    a, b = Decimal(first), Decimal(second)

    if operator == "+":
        result = a + b
    elif operator == "-":
        result = a - b
    elif operator == "*":
        result = a * b
    else:
        if b == 0:
            return "Cannot divide by zero."
        result = a / b

    # Open Windows Calculator and enter the expression
    subprocess.Popen(["calc.exe"])
    time.sleep(3)

    pyautogui.hotkey("alt", "1")
    pyautogui.press("esc")
    pyautogui.write(f"{first}{operator}{second}", interval=0.15)
    pyautogui.press("enter")

    return f"Calculation: {expression} = {result}"


# Step 3: Register the tool with the LLM
tools = [calculator]
tool_map = {tool.name: tool for tool in tools}
agent = llm.bind_tools(tools)


# Step 4: Implement the agent execution loop
def run_agent(question):
    messages = [
        SystemMessage(
            content=(
                "You are a helpful calculator assistant. "
                "For mathematical calculations, always call the calculator tool. "
                "Use expressions such as 25*4."
            )
        ),
        HumanMessage(content=question)
    ]

    for _ in range(5):
        response = agent.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            print("\nAgent:", response.content)
            return

        for tool_call in response.tool_calls:
            name = tool_call["name"]
            arguments = tool_call["args"]

            print(f"\nCalling tool: {name}")
            print("Arguments:", arguments)

            selected_tool = tool_map.get(name)

            if selected_tool is None:
                result = f"Unknown tool: {name}"
            else:
                try:
                    result = selected_tool.invoke(arguments)
                except Exception as error:
                    result = f"Tool error: {error}"

            print("Tool result:", result)

            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=tool_call["id"]
                )
            )

    print("Agent stopped after reaching the tool-call limit.")


# Step 5: Test the agent
if __name__ == "__main__":
    run_agent("Calculate 25 multiplied by 4")
