import streamlit as st
import os
import json
import time
from pathlib import Path
from datetime import datetime

from stt import transcribe_audio
from intent import classify_intent
from tools import execute_tools
from memory import SessionMemory

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VoiceAgent",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

:root {
    --bg: #0d0f14;
    --surface: #161922;
    --surface2: #1e2330;
    --accent: #00e5a0;
    --accent2: #7c6af7;
    --warn: #f5a623;
    --danger: #ff4d6d;
    --text: #e8eaf0;
    --muted: #6b7280;
    --border: #2a2f3d;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg);
    color: var(--text);
}

.stApp { background-color: var(--bg); }

/* Hide default streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: var(--surface);
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] * { color: var(--text) !important; }

/* Cards */
.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 16px;
    position: relative;
    overflow: hidden;
}
.card::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 3px; height: 100%;
    background: var(--accent);
}
.card.intent::before { background: var(--accent2); }
.card.action::before { background: var(--warn); }
.card.result::before { background: var(--accent); }
.card.error::before { background: var(--danger); }

.card-label {
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 8px;
}
.card-value {
    font-size: 15px;
    line-height: 1.6;
    color: var(--text);
}
.card-value code {
    font-family: 'Space Mono', monospace;
    font-size: 13px;
    background: var(--surface2);
    padding: 2px 6px;
    border-radius: 4px;
}

/* Intent badge */
.intent-badge {
    display: inline-block;
    background: var(--surface2);
    border: 1px solid var(--accent2);
    color: var(--accent2);
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    padding: 3px 10px;
    border-radius: 20px;
    margin: 3px;
}

/* Confirm box */
.confirm-box {
    background: #1a1500;
    border: 1px solid var(--warn);
    border-radius: 10px;
    padding: 16px 20px;
    margin: 12px 0;
}
.confirm-label {
    color: var(--warn);
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    letter-spacing: 1px;
    margin-bottom: 6px;
}

/* History item */
.hist-item {
    background: var(--surface2);
    border-radius: 8px;
    padding: 10px 14px;
    margin-bottom: 8px;
    border-left: 2px solid var(--accent2);
}
.hist-meta {
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    color: var(--muted);
    margin-bottom: 4px;
}
.hist-text { font-size: 13px; }

/* Buttons */
.stButton > button {
    background: var(--accent) !important;
    color: #000 !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 12px !important;
    font-weight: 700 !important;
    padding: 10px 20px !important;
    letter-spacing: 1px !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

.stButton.secondary > button {
    background: var(--surface2) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: var(--surface2);
    border: 1px dashed var(--border);
    border-radius: 10px;
    padding: 8px;
}

/* Code block */
pre {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    padding: 16px !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 12px !important;
    overflow-x: auto !important;
}

/* Pipeline steps */
.pipeline {
    display: flex;
    align-items: center;
    gap: 8px;
    margin: 16px 0;
    flex-wrap: wrap;
}
.pipe-step {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 12px;
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    color: var(--muted);
}
.pipe-step.done {
    border-color: var(--accent);
    color: var(--accent);
}
.pipe-arrow { color: var(--muted); font-size: 14px; }

/* Header */
.hero {
    padding: 24px 0 16px 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 24px;
}
.hero-title {
    font-family: 'Space Mono', monospace;
    font-size: 28px;
    font-weight: 700;
    letter-spacing: -1px;
}
.hero-title span { color: var(--accent); }
.hero-sub { color: var(--muted); font-size: 14px; margin-top: 4px; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: var(--surface) !important;
    border-bottom: 1px solid var(--border) !important;
    gap: 0 !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--muted) !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 11px !important;
    letter-spacing: 1px !important;
    padding: 10px 20px !important;
    border-bottom: 2px solid transparent !important;
}
.stTabs [aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom-color: var(--accent) !important;
}
</style>
""", unsafe_allow_html=True)

# ── Init session state ────────────────────────────────────────────────────────
if "memory" not in st.session_state:
    st.session_state.memory = SessionMemory()
if "pending_confirmation" not in st.session_state:
    st.session_state.pending_confirmation = None
if "last_result" not in st.session_state:
    st.session_state.last_result = None

memory: SessionMemory = st.session_state.memory

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎙️ VoiceAgent")
    st.markdown("---")

    api_key = st.text_input("Groq API Key", type="password",
                             value=os.environ.get("GROQ_API_KEY", ""),
                             help="Get yours at console.groq.com")
    if api_key:
        os.environ["GROQ_API_KEY"] = api_key

    st.markdown("---")
    st.markdown("**Models**")
    stt_model = st.selectbox("STT Model", ["whisper-large-v3", "whisper-large-v3-turbo", "distil-whisper-large-v3-en"])
    llm_model = st.selectbox("LLM Model", ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "gemma2-9b-it"])
    st.session_state["stt_model"] = stt_model
    st.session_state["llm_model"] = llm_model

    st.markdown("---")
    st.markdown("**Output Folder**")
    output_dir = st.text_input("Path", value="output/")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    st.session_state["output_dir"] = output_dir

    st.markdown("---")
    if st.button("🗑️ Clear History"):
        memory.clear()
        st.session_state.last_result = None
        st.rerun()

# ── Main layout ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-title">Voice<span>Agent</span></div>
  <div class="hero-sub">Local AI agent · Speech → Intent → Action</div>
</div>
""", unsafe_allow_html=True)

tab_main, tab_history, tab_chat = st.tabs(["▶  AGENT", "📋  HISTORY", "💬  CHAT"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — AGENT
# ══════════════════════════════════════════════════════════════════════════════
with tab_main:
    if not os.environ.get("GROQ_API_KEY"):
        st.warning("⚠️  Enter your Groq API key in the sidebar to get started.")
        st.stop()

    col_in, col_out = st.columns([1, 1], gap="large")

    with col_in:
        st.markdown("#### Input")
        input_mode = st.radio("Mode", ["Upload Audio File", "Record from Mic"],
                               horizontal=True, label_visibility="collapsed")

        audio_bytes = None

        if input_mode == "Upload Audio File":
            uploaded = st.file_uploader("Drop a .wav or .mp3 file",
                                        type=["wav", "mp3", "m4a", "ogg", "webm"])
            if uploaded:
                st.audio(uploaded)
                audio_bytes = uploaded.read()
                st.session_state["audio_filename"] = uploaded.name
        else:
            mic = st.audio_input("Click to record")
            if mic:
                audio_bytes = mic.read()
                st.session_state["audio_filename"] = "mic_recording.wav"

        run_btn = st.button("⚡ RUN AGENT", use_container_width=True,
                             disabled=audio_bytes is None)

    with col_out:
        st.markdown("#### Pipeline")

        # ── Pipeline status ──
        steps_done = 0
        if st.session_state.last_result:
            steps_done = st.session_state.last_result.get("steps_done", 0)

        def step_cls(n): return "done" if steps_done >= n else ""
        st.markdown(f"""
        <div class="pipeline">
          <div class="pipe-step {step_cls(1)}">① STT</div>
          <span class="pipe-arrow">→</span>
          <div class="pipe-step {step_cls(2)}">② Intent</div>
          <span class="pipe-arrow">→</span>
          <div class="pipe-step {step_cls(3)}">③ Tools</div>
          <span class="pipe-arrow">→</span>
          <div class="pipe-step {step_cls(4)}">④ Output</div>
        </div>
        """, unsafe_allow_html=True)

        result = st.session_state.last_result

        if result:
            # Transcription
            st.markdown(f"""
            <div class="card">
              <div class="card-label">Transcription</div>
              <div class="card-value">"{result.get('transcription','')}"</div>
            </div>
            """, unsafe_allow_html=True)

            # Intents
            intents_html = "".join(
                f'<span class="intent-badge">{i}</span>'
                for i in result.get("intents", [])
            )
            st.markdown(f"""
            <div class="card intent">
              <div class="card-label">Detected Intents</div>
              <div class="card-value">{intents_html}</div>
            </div>
            """, unsafe_allow_html=True)

            # Actions taken
            actions_text = "<br>".join(result.get("actions_taken", []))
            card_cls = "error" if result.get("error") else "action"
            st.markdown(f"""
            <div class="card {card_cls}">
              <div class="card-label">Actions Taken</div>
              <div class="card-value">{actions_text or "—"}</div>
            </div>
            """, unsafe_allow_html=True)

            # Final output
            if result.get("output"):
                st.markdown(f"""
                <div class="card result">
                  <div class="card-label">Output</div>
                </div>
                """, unsafe_allow_html=True)
                st.code(result["output"], language=result.get("lang", "text"))

    # ── Confirmation prompt ────────────────────────────────────────────────────
    pending = st.session_state.pending_confirmation
    if pending:
        st.markdown(f"""
        <div class="confirm-box">
          <div class="confirm-label">⚠ HUMAN-IN-THE-LOOP — CONFIRM ACTION</div>
          <div style="font-size:14px;">
            Intent: <strong>{', '.join(pending['intents'])}</strong><br>
            File: <code>{pending.get('filename','')}</code><br>
            Preview: {str(pending.get('preview',''))[:200]}
          </div>
        </div>
        """, unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            if st.button("✅ Confirm & Execute", use_container_width=True):
                with st.spinner("Executing…"):
                    result = execute_tools(
                        pending["intents"], pending["params"],
                        st.session_state["output_dir"], confirmed=True
                    )
                result["transcription"] = pending["transcription"]
                result["intents"] = pending["intents"]
                result["steps_done"] = 4
                memory.add(pending["transcription"], pending["intents"], result)
                st.session_state.last_result = result
                st.session_state.pending_confirmation = None
                st.rerun()
        with c2:
            if st.button("❌ Cancel", use_container_width=True):
                st.session_state.pending_confirmation = None
                st.rerun()

    # ── Run pipeline ───────────────────────────────────────────────────────────
    if run_btn and audio_bytes:
        progress = st.progress(0, text="Starting pipeline…")
        try:
            # Step 1 – STT
            progress.progress(10, text="🎤  Transcribing audio…")
            transcript = transcribe_audio(
                audio_bytes,
                st.session_state.get("audio_filename", "audio.wav"),
                st.session_state["stt_model"]
            )
            progress.progress(35, text="🧠  Classifying intent…")

            # Step 2 – Intent
            intent_data = classify_intent(
                transcript,
                memory.get_context(),
                st.session_state["llm_model"]
            )
            intents = intent_data.get("intents", ["general_chat"])
            params  = intent_data.get("params", {})
            progress.progress(60, text="⚙️  Preparing tools…")

            # Step 3 – Human-in-the-loop for destructive actions
            destructive = {"create_file", "write_code"}
            needs_confirm = bool(destructive & set(intents))

            if needs_confirm:
                # Generate preview without writing
                preview_result = execute_tools(intents, params,
                                               st.session_state["output_dir"],
                                               dry_run=True)
                st.session_state.pending_confirmation = {
                    "transcription": transcript,
                    "intents": intents,
                    "params": params,
                    "filename": preview_result.get("filename", ""),
                    "preview": preview_result.get("output", ""),
                }
                partial = {
                    "transcription": transcript,
                    "intents": intents,
                    "actions_taken": ["⏳ Awaiting confirmation before file operation"],
                    "output": None,
                    "steps_done": 2,
                }
                st.session_state.last_result = partial
                progress.progress(100, text="Waiting for confirmation…")
            else:
                # Execute directly
                result = execute_tools(intents, params,
                                       st.session_state["output_dir"])
                result["transcription"] = transcript
                result["intents"] = intents
                result["steps_done"] = 4
                memory.add(transcript, intents, result)
                st.session_state.last_result = result
                progress.progress(100, text="✅  Done!")

            time.sleep(0.4)
            progress.empty()
            st.rerun()

        except Exception as e:
            progress.empty()
            st.session_state.last_result = {
                "transcription": "—",
                "intents": [],
                "actions_taken": [f"❌ Pipeline error: {e}"],
                "output": str(e),
                "error": True,
                "steps_done": 0,
            }
            st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — HISTORY
# ══════════════════════════════════════════════════════════════════════════════
with tab_history:
    history = memory.get_history()
    if not history:
        st.info("No actions yet. Run the agent first.")
    else:
        st.markdown(f"**{len(history)} actions this session**")
        for i, item in enumerate(reversed(history)):
            badges = "".join(
                f'<span class="intent-badge">{x}</span>' for x in item["intents"]
            )
            st.markdown(f"""
            <div class="hist-item">
              <div class="hist-meta">#{len(history)-i} · {item['timestamp']}</div>
              <div class="hist-text">"{item['transcription']}"</div>
              <div style="margin-top:6px;">{badges}</div>
            </div>
            """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — CHAT (text mode)
# ══════════════════════════════════════════════════════════════════════════════
with tab_chat:
    st.markdown("Type a command directly (no audio needed).")

    if not os.environ.get("GROQ_API_KEY"):
        st.warning("Enter your Groq API key in the sidebar.")
    else:
        chat_input = st.chat_input("e.g. Create a Python file with a Fibonacci function")
        for msg in memory.get_chat_messages():
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

        if chat_input:
            memory.add_chat("user", chat_input)
            with st.chat_message("user"):
                st.write(chat_input)

            with st.chat_message("assistant"):
                with st.spinner("Thinking…"):
                    intent_data = classify_intent(
                        chat_input, memory.get_context(),
                        st.session_state.get("llm_model", "llama-3.3-70b-versatile")
                    )
                    intents = intent_data.get("intents", ["general_chat"])
                    params  = intent_data.get("params", {})

                    destructive = {"create_file", "write_code"}
                    if destructive & set(intents):
                        result = execute_tools(intents, params,
                                               st.session_state.get("output_dir", "output/"),
                                               confirmed=True)
                    else:
                        result = execute_tools(intents, params,
                                               st.session_state.get("output_dir", "output/"))

                    reply = result.get("output") or "\n".join(result.get("actions_taken", []))
                    st.write(reply)
                    memory.add_chat("assistant", reply)
                    memory.add(chat_input, intents, result)
