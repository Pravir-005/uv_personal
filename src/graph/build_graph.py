from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import InMemorySaver

from src.graph.state import AgentState
from src.graph.nodes import planner, executor, should_approve
from src.safety.approval import approval_gate


def build_graph(llm):
    graph = StateGraph(AgentState)

    graph.add_node("planner", lambda state: planner(state, llm))
    graph.add_node("approval_gate", approval_gate)
    graph.add_node("executor", executor)

    graph.set_entry_point("planner")
    # Conditional routing from planner based on tool risk
    graph.add_conditional_edges(
        "planner",
        should_approve,
        {
            "executor": "executor",
            "approval_gate": "approval_gate",
            "end": END,
        }
    )
    # After approval gate, route to executor or end
    graph.add_conditional_edges(
        "approval_gate",
        should_approve,
        {
            "executor": "executor",
            "end": END,
        }
    )
    graph.add_edge("executor", END)

    # Add checkpointer for interrupt support
    checkpointer = InMemorySaver()
    return graph.compile(checkpointer=checkpointer)
