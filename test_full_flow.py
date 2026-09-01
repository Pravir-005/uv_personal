#!/usr/bin/env python3
"""Comprehensive test of the full Week 3 flow."""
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

def run_test(name, transcript, responses):
    """Run a test with a transcript and a list of responses for interrupts."""
    print(f"\n{'='*60}")
    print(f"TEST: {name}")
    print(f"Input: '{transcript}'")
    print(f"{'='*60}")

    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    state = {
        "transcript": transcript,
        "intent": None,
        "plan": None,
        "tool_call": None,
        "approval_status": None,
        "tool_result": None,
        "response_text": None,
        "history": [],
    }

    result = graph.invoke(state, config=config)
    response_idx = 0

    while "__interrupt__" in result and response_idx < len(responses):
        interrupt_info = result["__interrupt__"][0]
        print(f"\n🔔 INTERRUPT: {interrupt_info.value}")
        user_response = responses[response_idx]
        print(f"👤 USER: {user_response}")
        result = graph.invoke(Command(resume=user_response), config=config)
        response_idx += 1

    print(f"\n✅ RESULT:")
    print(f"   intent: {result.get('intent')}")
    print(f"   plan: {result.get('plan')}")
    print(f"   tool_call: {result.get('tool_call')}")
    print(f"   approval_status: {result.get('approval_status')}")
    print(f"   tool_result: {result.get('tool_result')}")
    print(f"   response_text: {result.get('response_text')}")

    return result


# Test 1: Safe tool - open app (no interrupt)
run_test(
    "Safe Tool - Open App",
    "open firefox",
    []
)

# Test 2: Safe tool - list processes
run_test(
    "Safe Tool - List Processes",
    "show me running processes",
    []
)

# Test 3: Safe tool - web search
run_test(
    "Safe Tool - Web Search",
    "search for python asyncio tutorial",
    []
)

# Test 4: Destructive tool - kill process (approve)
run_test(
    "Destructive Tool - Kill Process (Approve)",
    "kill firefox",
    ["yes"]
)

# Test 5: Destructive tool - kill process (reject)
run_test(
    "Destructive Tool - Kill Process (Reject)",
    "kill chrome",
    ["no"]
)

# Test 6: Destructive tool - delete file (approve)
run_test(
    "Destructive Tool - Delete File (Approve)",
    "delete ~/test_file.txt",
    ["yes"]
)

# Test 7: Destructive tool - delete file (reject)
run_test(
    "Destructive Tool - Delete File (Reject)",
    "delete ~/important.txt",
    ["no"]
)

# Test 8: Destructive tool - run script (approve)
run_test(
    "Destructive Tool - Run Script (Approve)",
    "run my backup script",
    ["yes"]
)

# Test 9: Destructive tool with edited arguments
run_test(
    "Destructive Tool - Edit Arguments",
    "kill chrome",
    [json.dumps({"process_name": "firefox"})]
)

# Test 10: Direct question (no tool)
run_test(
    "Direct Question (No Tool)",
    "what is the capital of france",
    []
)

print(f"\n{'='*60}")
print("ALL TESTS COMPLETED")
print(f"{'='*60}")