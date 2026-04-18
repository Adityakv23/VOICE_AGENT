"""
intent.py — Intent classification via Groq LLM (supports compound commands)

Supported intents:
  - create_file   : Create a blank or named file/folder
  - write_code    : Generate code and write to a file
  - summarize     : Summarise provided text
  - general_chat  : Everything else / free-form conversation
"""

import os
import json
import re
from groq import Groq

SYSTEM_PROMPT = """You are an intent classification engine for a voice-controlled AI agent.

Analyse the user's transcribed speech and extract ALL intents present (compound commands are supported).

You MUST respond with valid JSON only — no preamble, no markdown fences, no explanation.

JSON schema:
{
  "intents": ["intent1", "intent2"],   // list from: create_file, write_code, summarize, general_chat
  "params": {
    "filename": "...",        // target filename if mentioned (include extension)
    "language": "...",        // programming language if relevant
    "description": "...",     // what the code/file should contain
    "text_to_summarize": "...",  // text to summarise if relevant
    "chat_response": "..."    // direct answer if intent is general_chat
  }
}

Rules:
1. Always return AT LEAST one intent.
2. For compound commands, include ALL matching intents.
3. "write_code" always implies "create_file" — include both.
4. If no file name is given, invent a sensible snake_case name with extension.
5. For general_chat, populate chat_response with a helpful short reply.
6. For summarize without explicit text, set text_to_summarize to "__from_context__".
7. Never output anything outside the JSON object.

Examples:
User: "Create a Python file with a retry decorator"
→ {"intents":["write_code","create_file"],"params":{"filename":"retry_decorator.py","language":"python","description":"A retry decorator that retries a function on exception with configurable attempts and delay."}}

User: "Summarize this and save it to notes.txt"
→ {"intents":["summarize","create_file"],"params":{"filename":"notes.txt","text_to_summarize":"__from_context__","description":"summary output"}}

User: "What is the capital of France?"
→ {"intents":["general_chat"],"params":{"chat_response":"The capital of France is Paris."}}
"""


def classify_intent(
    transcript: str,
    context: str = "",
    model: str = "llama-3.3-70b-versatile",
) -> dict:
    """
    Classify the intent(s) in a transcribed utterance.

    Args:
        transcript: The STT output text.
        context:    Optional conversation context from session memory.
        model:      Groq LLM model identifier.

    Returns:
        dict with keys: intents (list[str]), params (dict)
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not set.")

    client = Groq(api_key=api_key)

    user_content = transcript
    if context:
        user_content = f"[Session context]\n{context}\n\n[User said]\n{transcript}"

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.1,
            max_tokens=512,
        )
        raw = response.choices[0].message.content.strip()
        return _parse_json(raw)
    except Exception as e:
        # Graceful degradation — fall back to general_chat
        return {
            "intents": ["general_chat"],
            "params": {
                "chat_response": f"I had trouble understanding that. (Error: {e})"
            },
        }


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_json(raw: str) -> dict:
    """Extract and parse JSON from LLM output, stripping any markdown fences."""
    # Strip markdown fences if present
    clean = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()

    # Find the first {...} block
    match = re.search(r"\{.*\}", clean, re.DOTALL)
    if match:
        clean = match.group(0)

    try:
        data = json.loads(clean)
    except json.JSONDecodeError:
        return {
            "intents": ["general_chat"],
            "params": {"chat_response": "Sorry, I could not parse my own response. Please try again."},
        }

    # Normalise
    if "intents" not in data or not isinstance(data["intents"], list):
        data["intents"] = ["general_chat"]
    if "params" not in data or not isinstance(data["params"], dict):
        data["params"] = {}

    # write_code always paired with create_file
    if "write_code" in data["intents"] and "create_file" not in data["intents"]:
        data["intents"].append("create_file")

    return data
