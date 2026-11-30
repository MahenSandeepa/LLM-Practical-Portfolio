from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage,
)


# --------------------------------------------------
# Step 1: Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

CREDENTIALS = BASE_DIR / "credentials" / "credentials.json"
TOKEN = BASE_DIR / "credentials" / "token.json"

TIMEZONE = ZoneInfo("Asia/Colombo")

SCOPES = [
    "https://www.googleapis.com/auth/calendar.events"
]


# --------------------------------------------------
# Step 2: Google OAuth Authentication
# --------------------------------------------------

def authenticate_google():
    """Authenticate the user with Google Calendar OAuth."""

    creds = None

    if TOKEN.exists():
        creds = Credentials.from_authorized_user_file(
            str(TOKEN),
            SCOPES
        )

    if not creds or not creds.valid:

        if creds and creds.expired and creds.refresh_token:
            try:
                print("Refreshing Google OAuth token...")
                creds.refresh(Request())

            except Exception as error:
                print("Token refresh failed:", error)
                creds = None

        if not creds or not creds.valid:

            if not CREDENTIALS.exists():
                raise FileNotFoundError(
                    f"Google credentials not found: {CREDENTIALS}"
                )

            print("=" * 55)
            print("GOOGLE CALENDAR AUTHENTICATION")
            print("=" * 55)

            print("Starting Google OAuth authorization...")
            print("The authorization URL will appear below.")
            print(
                "Copy the URL into a Chrome Incognito window."
            )
            print(
                "Do not share the URL or authorization codes."
            )

            flow = InstalledAppFlow.from_client_secrets_file(
                str(CREDENTIALS),
                SCOPES
            )

            # FIX: Do not automatically open the browser.
            # Instead, display the authorization URL.
            creds = flow.run_local_server(
                host="localhost",
                port=0,
                open_browser=False,
                prompt="consent"
            )

        TOKEN.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        TOKEN.write_text(
            creds.to_json(),
            encoding="utf-8"
        )

    print("\nGoogle Calendar authentication successful!")

    return build(
        "calendar",
        "v3",
        credentials=creds
    )


# --------------------------------------------------
# Step 3: Initialize Google Calendar Service
# --------------------------------------------------

service = authenticate_google()


# --------------------------------------------------
# Step 4: Check Calendar Schedule Tool
# --------------------------------------------------

@tool
def check_schedule(date: str) -> str:
    """
    Retrieve Google Calendar events for a particular date.
    Date format: YYYY-MM-DD.
    """

    try:

        selected_date = datetime.strptime(
            date,
            "%Y-%m-%d"
        ).date()

        start = datetime.combine(
            selected_date,
            datetime.min.time(),
            tzinfo=TIMEZONE
        )

        end = start + timedelta(days=1)

        result = service.events().list(
            calendarId="primary",
            timeMin=start.isoformat(),
            timeMax=end.isoformat(),
            singleEvents=True,
            orderBy="startTime",
            maxResults=50
        ).execute()

        events = result.get("items", [])

        if not events:
            return f"No events found on {date}."

        lines = [
            f"Google Calendar schedule for {date}:"
        ]

        for event in events:

            event_start = event["start"].get(
                "dateTime",
                event["start"].get("date", "")
            )

            event_title = event.get(
                "summary",
                "Untitled Event"
            )

            lines.append(
                f"{event_start} - {event_title}"
            )

        return "\n".join(lines)

    except Exception as error:
        return f"Calendar search failed: {error}"


# --------------------------------------------------
# Step 5: Create Calendar Event Tool
# --------------------------------------------------

@tool
def create_calendar_event(
    title: str,
    start_time: str,
    end_time: str
) -> str:
    """
    Create a Google Calendar event after user approval.

    Date format: YYYY-MM-DD HH:MM
    Timezone: Asia/Colombo
    """

    try:

        start = datetime.strptime(
            start_time,
            "%Y-%m-%d %H:%M"
        ).replace(tzinfo=TIMEZONE)

        end = datetime.strptime(
            end_time,
            "%Y-%m-%d %H:%M"
        ).replace(tzinfo=TIMEZONE)

        # Validate event information
        if not title.strip():
            return "Event title cannot be empty."

        if end <= start:
            return "Event end time must be after start time."

        if start <= datetime.now(TIMEZONE):
            return "Please provide a future event start time."

        if end - start > timedelta(hours=12):
            return "Event duration must not exceed 12 hours."

        # Ask for explicit user approval
        print("\n" + "=" * 55)
        print("GOOGLE CALENDAR EVENT APPROVAL")
        print("=" * 55)

        print("Title:", title)
        print("Start:", start.isoformat())
        print("End:", end.isoformat())
        print("Calendar: Primary")
        print("=" * 55)

        approval = input(
            "\nCreate this event? Type YES to confirm: "
        ).strip()

        if approval != "YES":
            return "Event creation cancelled by user."

        event_body = {
            "summary": title,
            "start": {
                "dateTime": start.isoformat(),
                "timeZone": "Asia/Colombo"
            },
            "end": {
                "dateTime": end.isoformat(),
                "timeZone": "Asia/Colombo"
            }
        }

        # Create the event in Google Calendar
        created = service.events().insert(
            calendarId="primary",
            body=event_body
        ).execute()

        return (
            "Event created successfully!\n"
            f"Title: {created.get('summary')}\n"
            f"Event ID: {created.get('id')}\n"
            f"Google Calendar Link: {created.get('htmlLink')}"
        )

    except Exception as error:
        return f"Event creation failed: {error}"


# --------------------------------------------------
# Step 6: Register Google Calendar Tools
# --------------------------------------------------

tools = [
    check_schedule,
    create_calendar_event
]

tool_map = {
    registered_tool.name: registered_tool
    for registered_tool in tools
}


# --------------------------------------------------
# Step 7: Initialize Local Ollama LLM
# --------------------------------------------------

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

agent = llm.bind_tools(tools)


# --------------------------------------------------
# Step 8: Normalize Tool Arguments
# --------------------------------------------------

def normalize_arguments(arguments):
    """Handle normal and nested Ollama tool arguments."""

    if not isinstance(arguments, dict):
        return arguments

    if isinstance(arguments.get("parameters"), dict):
        return arguments["parameters"]

    function_data = arguments.get("function")

    if isinstance(function_data, dict):

        nested = function_data.get("arguments")

        if isinstance(nested, dict):
            return nested

    return arguments


# --------------------------------------------------
# Step 9: Agent Execution Loop
# --------------------------------------------------

def run_agent(question):

    today = datetime.now(
        TIMEZONE
    ).strftime("%Y-%m-%d")

    messages = [
        SystemMessage(
            content=(
                "You are an intelligent Google Calendar assistant. "
                f"Today's date in Asia/Colombo is {today}. "

                "You have two tools: "
                "check_schedule and create_calendar_event. "

                "For questions about the user's schedule, "
                "use check_schedule. "

                "For creating calendar events, "
                "use create_calendar_event. "

                "Dates must use YYYY-MM-DD. "
                "Event times must use YYYY-MM-DD HH:MM. "

                "Use the Asia/Colombo timezone. "

                "Never invent missing event dates or times. "

                "Always require the user to approve an event "
                "before creating it. "

                "Never claim an event was created "
                "when the tool reports failure."
            )
        ),
        HumanMessage(
            content=question
        )
    ]

    for _ in range(5):

        response = agent.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            print("\nAgent:", response.content)
            return

        for call in response.tool_calls:

            name = call["name"]

            arguments = normalize_arguments(
                call["args"]
            )

            print("\nTool:", name)
            print("Arguments:", arguments)

            selected_tool = tool_map.get(name)

            if selected_tool is None:
                result = f"Unknown tool: {name}"

            else:
                try:
                    result = selected_tool.invoke(
                        arguments
                    )

                except Exception as error:
                    result = f"Tool error: {error}"

            print("\nTool Result:", result)

            # Display the actual API result directly
            print("\nAgent:", result)

            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=call["id"]
                )
            )

            return

    print("\nAgent stopped after reaching tool limit.")


# --------------------------------------------------
# Step 10: Main Program
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 55)
    print("LAB 06 - GOOGLE CALENDAR AI AGENT")
    print("Model: llama3.2:3b")
    print("Timezone: Asia/Colombo")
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
                print("\nAgent Error:", error)

