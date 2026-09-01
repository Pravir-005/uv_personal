from typing import TypedDict, Optional, Literal


class AgentState(TypedDict):
    transcript: str
    intent: Optional[str]
    plan: Optional[list[str]]
    tool_call: Optional[dict]  # {"name": ..., "args": ..., "risk": "safe"|"destructive"}
    approval_status: Optional[Literal["pending", "approved", "rejected", "edited"]]
    tool_result: Optional[str]
    response_text: Optional[str]
    history: list[dict]
