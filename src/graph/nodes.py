import json
from pydantic import BaseModel
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

from src.graph.state import AgentState
from src.tools.registry import TOOLS, get_tool, get_tool_schema
from src.safety.approval import approval_gate, should_approve

TOOL_DESCRIPTIONS = {
    "open_app": 'open_app(app_name: str) — Launch an application on Hyprland via hyprctl. Example: {"app_name": "firefox"}',
    "list_processes": "list_processes() — List top processes by CPU usage. No arguments needed.",
    "read_file": 'read_file(path: str) — Read a file and return its contents. Size limit 100KB. Example: {"path": "~/notes.txt"}',
    "web_search": 'web_search(query: str) — Search the web via DuckDuckGo. Example: {"query": "python asyncio tutorial"}',
    "kill_process": 'kill_process(process_name: str) — Kill all processes matching the given name. DESTRUCTIVE. Example: {"process_name": "firefox"}',
    "delete_file": 'delete_file(path: str) — Delete a file permanently. DESTRUCTIVE. Example: {"path": "~/temp.txt"}',
    "run_script": 'run_script(script_path: str, args: str = "") — Execute a script file with optional arguments. DESTRUCTIVE. Example: {"script_path": "~/scripts/backup.sh", "args": "--force"}',
}

SYSTEM_PROMPT = f"""You are a voice assistant. The user speaks to you and you decide what to do.

Available tools (respond with exactly ONE tool call, or a direct answer if no tool is needed):

{json.dumps(TOOL_DESCRIPTIONS, indent=2)}

RULES:
- If the user wants to open an app, use open_app with the app name as the argument. Example: tool_name="open_app", tool_args={{"app_name": "firefox"}}
- If the user asks about processes/system info, use list_processes. Example: tool_name="list_processes", tool_args={{}}
- If the user wants to read a file, use read_file with the path. Example: tool_name="read_file", tool_args={{"path": "~/notes.txt"}}
- If the user wants to search the web, use web_search with the query. Example: tool_name="web_search", tool_args={{"query": "python asyncio tutorial"}}
- If the user wants to kill a process, use kill_process with the process_name. CRITICAL: The argument MUST be named "process_name" exactly. Example: tool_name="kill_process", tool_args={{"process_name": "firefox"}}
- If the user wants to delete a file, use delete_file with the path. CRITICAL: The argument MUST be named "path" exactly. Example: tool_name="delete_file", tool_args={{"path": "~/temp.txt"}}
- If the user wants to run a script, use run_script with the script_path. CRITICAL: The argument MUST be named "script_path" exactly. Example: tool_name="run_script", tool_args={{"script_path": "~/scripts/backup.sh", "args": "--force"}}
- If the user asks a question you can answer from knowledge, set tool_name to "none" and put your answer in response_if_no_tool.
- For anything else, set tool_name to "none" and respond directly.
- tool_args MUST be a dict with the EXACT parameter names shown above. ALWAYS include required parameters - missing arguments will cause the action to fail.
- Keep response_if_no_tool brief and suitable for text-to-speech (no markdown, no bullet points).
"""


class ToolCallPlan(BaseModel):
    tool_name: str
    tool_args: dict = {}
    intent: str
    plan: list[str]
    response_if_no_tool: str = ""


def planner(state: AgentState, llm: ChatOllama) -> dict:
    transcript = state["transcript"]

    structured_llm = llm.with_structured_output(ToolCallPlan)

    # Retry up to 3 times for missing required arguments (LLM non-determinism)
    for attempt in range(3):
        result = structured_llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=transcript),
        ])

        if result.tool_name == "none" or result.tool_name not in TOOLS:
            return {
                "intent": result.intent,
                "plan": result.plan,
                "tool_call": None,
                "response_text": result.response_if_no_tool or "I'm not sure how to help with that.",
            }

        # Validate required arguments
        schema = get_tool_schema(result.tool_name)
        required = schema.get("required", [])
        missing = [arg for arg in required if arg not in result.tool_args]
        if not missing:
            tool_info = TOOLS[result.tool_name]
            return {
                "intent": result.intent,
                "plan": result.plan,
                "tool_call": {
                    "name": result.tool_name,
                    "args": result.tool_args,
                    "risk": tool_info["risk"],
                },
            }

        # If missing args and this is the last attempt, return error
        if attempt == 2:
            return {
                "intent": result.intent,
                "plan": result.plan,
                "tool_call": None,
                "response_text": f"Missing required arguments for {result.tool_name}: {', '.join(missing)}. Please try again.",
            }

        # Otherwise, retry with a more explicit prompt
        # Add a reminder about required arguments to the human message
        pass

    # Fallback (shouldn't reach here)
    return {
        "intent": "error",
        "plan": [],
        "tool_call": None,
        "response_text": "Failed to generate valid tool call after retries.",
    }


def executor(state: AgentState) -> dict:
    tool_call = state.get("tool_call")
    if not tool_call:
        return {}

    # Check if a destructive tool was rejected
    approval_status = state.get("approval_status")
    if approval_status == "rejected":
        return {
            "tool_result": "Action cancelled by user.",
            "response_text": "Action cancelled.",
        }

    tool = get_tool(tool_call["name"])
    if not tool:
        return {
            "tool_result": f"Tool not found: {tool_call['name']}",
            "response_text": f"I couldn't find a tool called {tool_call['name']}.",
        }

    try:
        result = tool["fn"](**tool_call["args"])
    except Exception as e:
        result = f"Tool error: {e}"

    return {
        "tool_result": result,
        "response_text": result,
    }
