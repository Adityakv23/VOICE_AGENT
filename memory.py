"""
memory.py — In-session memory for VoiceAgent

Stores:
  - Action history (transcription, intents, result, timestamp)
  - Chat messages for the text chat tab
  - A rolling context string fed back to the intent classifier
"""

from datetime import datetime
from typing import Optional


class SessionMemory:
    """Lightweight in-session memory store."""

    MAX_CONTEXT_ITEMS = 10   # items to include in rolling context
    MAX_HISTORY       = 100  # max history entries kept

    def __init__(self):
        self._history: list[dict] = []
        self._chat_messages: list[dict] = []

    # ── Public API ────────────────────────────────────────────────────────────

    def add(self, transcription: str, intents: list[str], result: dict) -> None:
        """Record a completed agent action."""
        entry = {
            "timestamp":     datetime.now().strftime("%H:%M:%S"),
            "transcription": transcription,
            "intents":       intents,
            "actions_taken": result.get("actions_taken", []),
            "filename":      result.get("filename", ""),
            "had_error":     result.get("error", False),
        }
        self._history.append(entry)
        if len(self._history) > self.MAX_HISTORY:
            self._history.pop(0)

    def add_chat(self, role: str, content: str) -> None:
        """Append a chat message (role: 'user' | 'assistant')."""
        self._chat_messages.append({"role": role, "content": content})

    def get_history(self) -> list[dict]:
        """Return all history entries."""
        return list(self._history)

    def get_chat_messages(self) -> list[dict]:
        """Return all chat messages for display."""
        return list(self._chat_messages)

    def get_context(self) -> str:
        """
        Build a compact rolling context string for the LLM.
        Shows the last N actions so the model understands prior work.
        """
        recent = self._history[-self.MAX_CONTEXT_ITEMS:]
        if not recent:
            return ""

        lines = ["Recent actions in this session:"]
        for item in recent:
            intents_str = ", ".join(item["intents"])
            lines.append(
                f"  [{item['timestamp']}] Said: \"{item['transcription']}\" "
                f"→ Intents: {intents_str}"
                + (f" → File: {item['filename']}" if item.get("filename") else "")
            )
        return "\n".join(lines)

    def clear(self) -> None:
        """Reset all memory."""
        self._history.clear()
        self._chat_messages.clear()

    def summary(self) -> dict:
        """Return a summary dict for display purposes."""
        return {
            "total_actions": len(self._history),
            "total_chat_turns": len(self._chat_messages),
            "last_intent": self._history[-1]["intents"] if self._history else [],
        }
