import yaml
from langchain_ollama import ChatOllama
from src.graph.build_graph import build_graph

with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

llm = ChatOllama(model=cfg["llm"]["model"])  # adjust key if grep shows a different name
graph = build_graph(llm)

result = graph.invoke({"transcript": "open firefox", "history": []})
print("tool_call:", result.get("tool_call"))
print("tool_result:", result.get("tool_result"))
print("response_text:", result.get("response_text"))