import yaml
import uuid
from langchain_ollama import ChatOllama
from langgraph.types import Command
from src.graph.build_graph import build_graph

with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

llm = ChatOllama(model=cfg["llm"]["model"])
graph = build_graph(llm)

# Test with rejection
print("=== Testing kill_process with rejection ===")
config = {"configurable": {"thread_id": str(uuid.uuid4())}}
state = {
    "transcript": "kill firefox",
    "intent": None,
    "plan": None,
    "tool_call": None,
    "approval_status": None,
    "tool_result": None,
    "response_text": None,
    "history": [],
}
result = graph.invoke(state, config=config)
if "__interrupt__" in result:
    print("INTERRUPTED!")
    interrupt_info = result["__interrupt__"][0]
    print(f"Prompt: {interrupt_info.value}")
    # Simulate user saying "no"
    result = graph.invoke(Command(resume="no"), config=config)
    print("After resume:", result)

print("tool_call:", result.get("tool_call"))
print("approval_status:", result.get("approval_status"))
print("tool_result:", result.get("tool_result"))
print("response_text:", result.get("response_text"))