import yaml
import uuid
import json
from langchain_ollama import ChatOllama
from langgraph.types import Command
from src.graph.build_graph import build_graph

with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

llm = ChatOllama(model=cfg["llm"]["model"])
graph = build_graph(llm)

# Test with edited arguments
print("=== Testing kill_process with edited args ===")
config = {"configurable": {"thread_id": str(uuid.uuid4())}}
state = {
    "transcript": "kill chrome",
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
    # Simulate user providing edited arguments as JSON
    edited = json.dumps({"process_name": "firefox"})
    print(f"Providing edited args: {edited}")
    result = graph.invoke(Command(resume=edited), config=config)
    print("After resume:", result)

print("tool_call:", result.get("tool_call"))
print("approval_status:", result.get("approval_status"))
print("tool_result:", result.get("tool_result"))
print("response_text:", result.get("response_text"))