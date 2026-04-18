"""
tools.py — Tool execution engine

Supported tools:
  create_file    → Creates a file (or folder) in the output/ sandbox
  write_code     → Generates code via LLM and writes to output/
  summarize      → Summarises text via LLM
  general_chat   → Returns a chat response
"""

import os
import re
from pathlib import Path
from groq import Groq

# ── Code generation prompt ────────────────────────────────────────────────────
CODE_SYSTEM = """You are an expert software engineer. Generate clean, production-quality code.
Rules:
- Output ONLY the raw source code. No markdown, no explanation, no fences.
- Include a docstring or top comment explaining the file.
- Follow best practices for the requested language.
- If no language is specified, default to Python.
"""

SUMMARY_SYSTEM = """You are a concise summarisation assistant.
Summarise the given text in 3–5 sentences. Be factual and neutral.
Output only the summary text, no preamble."""


def execute_tools(
    intents: list[str],
    params: dict,
    output_dir: str = "output/",
    dry_run: bool = False,
    confirmed: bool = False,
) -> dict:
    """
    Execute one or more tools based on classified intents.

    Args:
        intents:    List of intent strings.
        params:     Parameters extracted by intent classifier.
        output_dir: Sandbox directory for file operations.
        dry_run:    If True, generate content but don't write to disk.
        confirmed:  If True, perform write even if destructive.

    Returns:
        dict with keys: actions_taken, output, filename, lang, error (optional)
    """
    actions_taken = []
    output_text   = None
    filename      = params.get("filename", "")
    lang          = _detect_lang(filename, params.get("language", ""))
    error         = False

    # Deduplicate while preserving order
    seen = set()
    ordered_intents = []
    for i in intents:
        if i not in seen:
            seen.add(i)
            ordered_intents.append(i)

    for intent in ordered_intents:
        try:
            if intent == "write_code":
                code = _generate_code(params, lang)
                output_text = code
                if not dry_run:
                    _safe_write(output_dir, filename or "generated_code.py", code)
                    actions_taken.append(f"✅ Code written to `{output_dir}{filename}`")
                else:
                    actions_taken.append(f"🔍 Preview: code for `{filename}` ready")

            elif intent == "create_file":
                if "write_code" in ordered_intents:
                    continue  # write_code already handles file creation
                content = params.get("description", "")
                if not dry_run:
                    _safe_write(output_dir, filename or "new_file.txt", content)
                    actions_taken.append(f"✅ File created: `{output_dir}{filename}`")
                else:
                    actions_taken.append(f"🔍 Preview: will create `{filename}`")

            elif intent == "summarize":
                text = params.get("text_to_summarize", "")
                if not text or text == "__from_context__":
                    output_text = "⚠️  No text provided to summarise. Please include the text in your request."
                    actions_taken.append("⚠️  Summarise requested but no source text found")
                else:
                    summary = _summarize_text(text)
                    output_text = summary
                    actions_taken.append("✅ Text summarised")
                    # If create_file is also requested, save the summary
                    if "create_file" in ordered_intents and filename and not dry_run:
                        _safe_write(output_dir, filename, summary)
                        actions_taken.append(f"✅ Summary saved to `{output_dir}{filename}`")

            elif intent == "general_chat":
                output_text = params.get("chat_response", "Hello! How can I help you?")
                actions_taken.append("💬 Chat response generated")

        except Exception as e:
            actions_taken.append(f"❌ Error in `{intent}`: {e}")
            output_text = str(e)
            error = True

    return {
        "actions_taken": actions_taken,
        "output": output_text,
        "filename": filename,
        "lang": lang,
        "error": error,
    }


# ── Internal helpers ──────────────────────────────────────────────────────────

def _generate_code(params: dict, lang: str) -> str:
    client = _groq_client()
    description = params.get("description", "a utility function")
    prompt = f"Write {lang} code for: {description}"
    response = client.chat.completions.create(
        model=os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile"),
        messages=[
            {"role": "system", "content": CODE_SYSTEM},
            {"role": "user",   "content": prompt},
        ],
        temperature=0.3,
        max_tokens=1500,
    )
    raw = response.choices[0].message.content.strip()
    # Strip markdown code fences if LLM added them
    raw = re.sub(r"^```[\w]*\n?", "", raw)
    raw = re.sub(r"\n?```$", "", raw)
    return raw.strip()


def _summarize_text(text: str) -> str:
    client = _groq_client()
    response = client.chat.completions.create(
        model=os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile"),
        messages=[
            {"role": "system", "content": SUMMARY_SYSTEM},
            {"role": "user",   "content": text},
        ],
        temperature=0.2,
        max_tokens=400,
    )
    return response.choices[0].message.content.strip()


def _safe_write(output_dir: str, filename: str, content: str) -> Path:
    """Write content to output_dir/filename, blocking path traversal."""
    base = Path(output_dir).resolve()
    base.mkdir(parents=True, exist_ok=True)

    # Strip any path separators to prevent directory traversal
    safe_name = Path(filename).name
    target = base / safe_name

    # Extra guard: ensure target is inside base
    if not str(target).startswith(str(base)):
        raise ValueError(f"Unsafe path detected: {filename}")

    target.write_text(content, encoding="utf-8")
    return target


def _detect_lang(filename: str, hint: str) -> str:
    """Detect programming language from filename extension or hint."""
    ext_map = {
        ".py": "python", ".js": "javascript", ".ts": "typescript",
        ".java": "java", ".cpp": "cpp", ".c": "c", ".go": "go",
        ".rs": "rust", ".rb": "ruby", ".sh": "bash", ".html": "html",
        ".css": "css", ".sql": "sql", ".md": "markdown", ".txt": "text",
        ".json": "json", ".yaml": "yaml", ".yml": "yaml",
    }
    if filename:
        ext = Path(filename).suffix.lower()
        if ext in ext_map:
            return ext_map[ext]
    if hint:
        return hint.lower()
    return "python"


def _groq_client() -> Groq:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not set.")
    return Groq(api_key=api_key)
