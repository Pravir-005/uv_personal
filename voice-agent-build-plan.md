# Voice-Driven Local Agent Assistant — Build Plan

**Target repo name:** `hyprvoice-agent` (or your own name)
**Stack:** LangGraph + Ollama + whisper.cpp + Piper, running on Arch/Hyprland
**Hardware:** RTX 3050A (4GB VRAM), 24GB RAM, Ryzen 7 7000-series

---

## 1. Architecture

```
                    ┌─────────────┐
  🎤 Mic Input ───▶ │  STT (whisper.cpp)│
                    └──────┬──────┘
                           ▼
                  ┌────────────────┐
                  │  Intent/Planner │ ◀── LangGraph entry node
                  │      Agent      │
                  └────────┬────────┘
                           ▼
                     ┌───────────┐
                     │  Router   │
                     └─┬───┬───┬─┘
           ┌───────────┘   │   └───────────────┐
           ▼                ▼                    ▼
   ┌───────────────┐ ┌─────────────┐   ┌──────────────────┐
   │  Info Agent    │ │ Executor    │   │  Approval Gate    │
   │ (Q&A, no side  │ │ Agent       │   │ (interrupt() for  │
   │  effects)      │ │ (safe tools)│   │  destructive ops) │
   └───────┬────────┘ └──────┬──────┘   └─────────┬─────────┘
           └──────────────────┴────────────────────┘
                              ▼
                     ┌────────────────┐
                     │  TTS (Piper)   │
                     └───────┬────────┘
                              ▼
                        🔊 Voice Out
```

**Key design principle (borrowed from your space debris project):** every tool call is tagged `safe` or `destructive` at registration time. Destructive tools always route through the approval gate — the LLM never gets to skip it, because the routing is done in code, not by trusting the model's judgment.

---

## 2. What you'll need to install

### System packages (pacman)
```bash
sudo pacman -S python python-pip portaudio cmake base-devel ffmpeg
```

### AUR (via paru, since you've already got it working)
```bash
paru -S whisper.cpp-git   # or build from source, see below
```

### Python environment
```bash
python -m venv venv
source venv/bin/activate
pip install langgraph langchain langchain-ollama pyaudio sounddevice numpy piper-tts
```

### Ollama model (you already use this)
```bash
ollama pull qwen2.5:7b
```

### Piper voices
```bash
mkdir -p ~/.local/share/piper-voices
# download a voice model, e.g. en_US-lessac-medium from Piper's releases
```

### Whisper.cpp model
```bash
# base.en is a good speed/accuracy tradeoff for a 4GB card doing this on CPU
bash ./models/download-ggml-model.sh base.en
```

**VRAM budgeting note:** keep STT (whisper.cpp) and TTS (Piper) on CPU. Only Ollama's LLM touches the GPU. This keeps you well under 4GB even with a 7B model at Q4 quantization.

---

## 3. Repo structure

```
hyprvoice-agent/
├── README.md                 # architecture diagram, demo gif, setup instructions
├── SAFETY.md                 # your approval-gate design rationale
├── requirements.txt
├── config.yaml                # model names, voice, wake word toggle, tool allowlist
├── src/
│   ├── main.py                 # entry point: mic loop → graph → speaker
│   ├── audio/
│   │   ├── stt.py              # whisper.cpp wrapper
│   │   └── tts.py              # piper wrapper
│   ├── graph/
│   │   ├── state.py            # LangGraph state schema
│   │   ├── nodes.py            # planner, router, info, executor, approval nodes
│   │   └── build_graph.py      # graph assembly + edges
│   ├── tools/
│   │   ├── registry.py         # tool registration w/ safe/destructive tags
│   │   ├── hyprland_tools.py   # hyprctl dispatch wrappers
│   │   ├── file_tools.py       # fd/ripgrep-based search
│   │   └── system_tools.py     # process control, script execution (sandboxed)
│   └── safety/
│       └── approval.py         # interrupt() logic, confirmation prompt handling
├── tests/
│   └── test_tools.py
└── demo/
    └── demo.gif                # the thing that gets you the interview
```

---

## 4. State schema (LangGraph)

```python
# src/graph/state.py
from typing import TypedDict, Literal, Optional

class AgentState(TypedDict):
    transcript: str                     # raw STT output
    intent: Optional[str]                # classified intent
    plan: Optional[list[str]]            # planner's step breakdown
    tool_call: Optional[dict]            # {"name": ..., "args": ..., "risk": "safe"|"destructive"}
    approval_status: Optional[Literal["pending", "approved", "rejected", "edited"]]
    tool_result: Optional[str]
    response_text: Optional[str]         # final text to speak
    history: list[dict]                  # conversation turns for context
```

---

## 5. Tool registry pattern

```python
# src/tools/registry.py
TOOLS = {}

def register_tool(name, risk="safe"):
    def wrapper(fn):
        TOOLS[name] = {"fn": fn, "risk": risk}
        return fn
    return wrapper

# usage:
@register_tool("open_app", risk="safe")
def open_app(app_name: str) -> str:
    subprocess.run(["hyprctl", "dispatch", "exec", app_name])
    return f"Opened {app_name}"

@register_tool("delete_file", risk="destructive")
def delete_file(path: str) -> str:
    os.remove(path)
    return f"Deleted {path}"
```

The router checks `TOOLS[name]["risk"]` — this is the enforcement point, not a prompt instruction to the LLM.

---

## 6. Build order (4 weeks)

### Week 1 — Audio pipeline standalone
- [ ] Get whisper.cpp transcribing mic input to text in terminal
- [ ] Get Piper speaking arbitrary text back
- [ ] Wire them into a dumb loop: hear → echo back (no LLM yet)
- **Milestone:** you can talk to your terminal and it talks back

### Week 2 — Single-agent LangGraph loop
- [ ] Build `AgentState`, wire Ollama as the planner node
- [ ] Implement 3–4 safe tools: open app, web search, read file, list processes
- [ ] Planner → single executor node → TTS output
- **Milestone:** "open firefox" actually opens Firefox via voice

### Week 3 — Routing + approval gate
- [ ] Add intent classification (safe query / safe action / destructive action)
- [ ] Add the approval gate node using LangGraph's `interrupt()`
- [ ] Add 2–3 destructive tools (kill process, delete file, run arbitrary script) gated behind confirmation
- **Milestone:** "close all my browser windows" pauses and asks "confirm?" before doing it

### Week 4 — Polish + demo
- [ ] Error handling (STT misfires, unknown intents, tool failures)
- [ ] Optional: wake-word detection via openWakeWord so it's not always listening
- [ ] Write `SAFETY.md` explaining the risk-tagging design
- [ ] Record demo GIF/video, write README with the architecture diagram
- **Milestone:** repo is portfolio-ready

---

## 7. Stretch goals (only if Week 1–4 lands early)
- Streaming STT (partial transcripts while you're still talking) instead of record-then-transcribe
- Memory across sessions (SQLite log of past commands/context)
- Multi-turn clarification ("which file did you mean?") using LangGraph's conversational state
- A small Waybar widget showing agent status (listening/thinking/speaking) — ties it visually into your existing Hyprland setup

---

## 8. What "looks insane" in the README
1. Architecture diagram (recreate the one above, cleanly)
2. 15–30 second demo video: voice command → visible window action → spoken confirmation
3. `SAFETY.md` — reviewers weight safety-conscious design heavily for agentic AI roles right now
4. A short "why local, not cloud" section — ties into your Linux/privacy interests and differentiates from every LangChain-cloud-API tutorial project

---

Next step: want the actual starter code for Week 1 (STT + TTS loop) so you can get something running today?
