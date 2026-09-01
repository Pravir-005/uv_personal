#!/usr/bin/env python3
"""Week 3: LangGraph loop with approval gate for destructive actions."""
import time
import uuid
import yaml
from langchain_ollama import ChatOllama
from langgraph.types import Command

# Import tools first so @register_tool decorators fire
import src.tools  # noqa: F401

from src.audio.stt import listen
from src.audio.tts import speak
from src.graph.build_graph import build_graph


def main():
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)

    stt = cfg["stt"]
    tts_cfg = cfg["tts"]
    audio = cfg["audio"]
    llm_cfg = cfg["llm"]

    llm = ChatOllama(
        model=llm_cfg["model"],
        base_url=llm_cfg.get("base_url", "http://localhost:11434"),
        temperature=0,
    )
    graph = build_graph(llm)

    # Thread ID for checkpointer (persists across interactions)
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    print("Agent ready. Listening... (Ctrl+C to quit)")
    try:
        while True:
            t0 = time.time()
            try:
                text = listen(
                    duration=audio["record_seconds"],
                    model_path=stt["model_path"],
                    language=stt["language"],
                    sample_rate=audio["sample_rate"],
                    whisper_cli=stt["whisper_cli"],
                )
            except Exception as e:
                print(f"STT error: {e}")
                continue
            t1 = time.time()
            print(f"[STT took {t1 - t0:.2f}s (includes {audio['record_seconds']}s recording window)]")

            if not text:
                print("(silence)")
                continue

            print(f"You said: {text}")

            t2 = time.time()
            try:
                # Initial invoke with transcript
                state = {
                    "transcript": text,
                    "intent": None,
                    "plan": None,
                    "tool_call": None,
                    "approval_status": None,
                    "tool_result": None,
                    "response_text": None,
                    "history": [],
                }
                result = graph.invoke(state, config=config)

                # Handle interrupts (approval gate)
                while "__interrupt__" in result:
                    interrupt_info = result["__interrupt__"][0]
                    prompt = interrupt_info.value
                    print(f"\n{prompt}")
                    user_response = input("> ").strip()

                    # Resume with user response
                    result = graph.invoke(Command(resume=user_response), config=config)

            except Exception as e:
                print(f"Graph error: {e}")
                continue
            t3 = time.time()
            print(f"[Planner+Executor took {t3 - t2:.2f}s]")

            response = result.get("response_text") or "Done."
            print(f"Agent: {response}")

            try:
                speak(response, tts_cfg["model_path"], tts_cfg["piper_cli"])
            except Exception as e:
                print(f"TTS error: {e}")
            t4 = time.time()
            print(f"[TTS took {t4 - t3:.2f}s]")
    except KeyboardInterrupt:
        print("\nGoodbye!")


if __name__ == "__main__":
    main()