from langgraph.types import interrupt
from src.graph.state import AgentState


def approval_gate(state: AgentState) -> dict:
    """Approval gate node - interrupts for destructive tool confirmation."""
    tool_call = state.get("tool_call")
    if not tool_call:
        return {}

    tool_name = tool_call["name"]
    tool_args = tool_call["args"]

    # Build confirmation message
    args_str = ", ".join(f"{k}={v}" for k, v in tool_args.items())
    prompt = (
        f"⚠️  CONFIRM DESTRUCTIVE ACTION\n"
        f"Tool: {tool_name}({args_str})\n"
        f"Risk: DESTRUCTIVE\n\n"
        f"Reply 'yes' to confirm, 'no' to cancel, or provide edited arguments."
    )

    # This will pause the graph and wait for human input
    response = interrupt(prompt)

    # Process the response
    if isinstance(response, str):
        response = response.strip().lower()

    if response in ("yes", "y", "confirm", "approved", "ok"):
        return {"approval_status": "approved"}
    elif response in ("no", "n", "cancel", "reject"):
        return {"approval_status": "rejected", "response_text": "Action cancelled by user."}
    else:
        # Assume it's edited arguments - parse as JSON
        try:
            import json
            edited_args = json.loads(response)
            return {
                "approval_status": "edited",
                "tool_call": {"name": tool_name, "args": edited_args, "risk": "destructive"}
            }
        except json.JSONDecodeError:
            # Not valid JSON, treat as rejection
            return {"approval_status": "rejected", "response_text": "Invalid response. Action cancelled."}


def should_approve(state: AgentState) -> str:
    """Router function to determine if we need approval."""
    tool_call = state.get("tool_call")
    if not tool_call:
        return "executor"  # No tool call, go to executor (or end)

    risk = tool_call.get("risk", "safe")
    if risk == "destructive":
        approval_status = state.get("approval_status")
        if approval_status == "approved" or approval_status == "edited":
            return "executor"
        elif approval_status == "rejected":
            return "end"
        else:
            return "approval_gate"  # Need to go through approval
    else:
        return "executor"  # Safe tool, execute directly