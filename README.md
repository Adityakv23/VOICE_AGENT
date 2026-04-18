# 🎙️ VoiceAgent — Voice-Controlled Local AI Agent

A voice-controlled AI agent that transcribes speech, classifies intent, and executes local tools — all through a clean Streamlit UI.

---

## 🏗️ Architecture

```
Audio Input (mic / file)
        │
        ▼
 ┌─────────────┐
 │  STT Module │  ← Groq Whisper API (whisper-large-v3)
 └──────┬──────┘
        │ transcript
        ▼
 ┌──────────────────┐
 │  Intent Classifier│  ← Groq LLM (llama-3.3-70b-versatile)
 │  (intent.py)     │     + Session Memory context
 └────────┬─────────┘
          │ intents + params
          ▼
 ┌──────────────────────┐
 │  Human-in-the-Loop   │  ← Confirm before file writes
 │  Confirmation Prompt │
 └──────────┬───────────┘
            │
            ▼
 ┌──────────────────┐
 │  Tool Executor   │  ← create_file / write_code / summarize / general_chat
 │  (tools.py)      │     All file output sandboxed to output/
 └──────────────────┘
            │
            ▼
 ┌──────────────────┐
 │  Session Memory  │  ← Stores history + rolling context
 └──────────────────┘
            │
            ▼
 ┌──────────────────┐
 │  Streamlit UI    │  ← Displays pipeline steps + results
 └──────────────────┘
```

### Modules

| File | Purpose |
|------|---------|
| `app.py` | Streamlit UI — Agent tab, History tab, Chat tab |
| `stt.py` | Speech-to-Text via Groq Whisper |
| `intent.py` | Intent classification via Groq LLM (supports compound commands) |
| `tools.py` | Tool execution: file ops, code gen, summarization, chat |
| `memory.py` | Session memory: history + rolling context for LLM |

---

## ⚡ Setup

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/voice-agent.git
cd voice-agent
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Get a Groq API key

1. Go to [console.groq.com](https://console.groq.com)
2. Create a free account
3. Generate an API key

Set it as an environment variable (optional — you can also enter it in the UI):

```bash
# Windows (PowerShell)
$env:GROQ_API_KEY="your_key_here"

# Windows (CMD)
set GROQ_API_KEY=your_key_here

# macOS / Linux
export GROQ_API_KEY=your_key_here
```

### 5. Run the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🎯 Supported Intents

| Intent | Trigger Example |
|--------|----------------|
| `write_code` | "Write a Python function to sort a list" |
| `create_file` | "Create a file called notes.txt" |
| `summarize` | "Summarize: [paste text here]" |
| `general_chat` | "What is machine learning?" |

### Compound Commands (Bonus ✅)

All intents can be combined in one utterance:
> "Summarize this text and save it to summary.txt"
> "Write a retry decorator in Python and create the file"

---

## 🛡️ Safety

All file operations are **sandboxed to the `output/` folder**. Path traversal attacks are blocked in `tools.py`. The Human-in-the-Loop confirmation prompt appears before any file is written.

---

## 🏷️ Hardware / Model Notes

### Why Groq instead of a local model?

This project uses Groq's cloud API for both STT and LLM inference for the following reasons:

1. **Speed**: Groq's LPU hardware delivers 500–800 tokens/second — faster than most consumer GPUs running Ollama locally.
2. **Whisper on CPU**: Running `whisper-large-v3` locally requires 4–8 GB VRAM. On CPU it can take 30–120 seconds per audio file, making the UX impractical.
3. **Free tier**: Groq offers a generous free tier (14,400 requests/day for Whisper, rate-limited LLM access) — enough for development and demo.
4. **Windows compatibility**: Some local model runtimes have friction on Windows (CUDA setup, llama.cpp compilation). Groq eliminates this.

If you prefer a fully local setup, you can swap `tools.py`'s LLM calls to use [Ollama](https://ollama.com) with `ollama.chat()`.

---

## 📦 Bonus Features Implemented

- ✅ **Compound Commands** — multiple intents in one audio input
- ✅ **Human-in-the-Loop** — confirmation prompt before any file write
- ✅ **Graceful Degradation** — all errors caught, pipeline never crashes
- ✅ **Session Memory** — rolling context passed back to intent classifier; full history tab

---

## 📁 Project Structure

```
voice-agent/
├── app.py              # Streamlit UI
├── stt.py              # Speech-to-Text
├── intent.py           # Intent classification
├── tools.py            # Tool execution
├── memory.py           # Session memory
├── requirements.txt    # Dependencies
├── output/             # Sandboxed output folder (auto-created)
└── README.md
```
