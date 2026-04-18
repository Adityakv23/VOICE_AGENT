"""
stt.py — Speech-to-Text via Groq Whisper API
Supports: .wav, .mp3, .m4a, .ogg, .webm
"""

import os
import tempfile
from groq import Groq


def transcribe_audio(audio_bytes: bytes, filename: str, model: str = "whisper-large-v3") -> str:
    """
    Transcribe audio bytes to text using Groq's Whisper endpoint.

    Args:
        audio_bytes: Raw audio file content.
        filename:    Original filename (used to infer MIME type).
        model:       Groq Whisper model name.

    Returns:
        Transcribed text string.

    Raises:
        ValueError: If the API key is missing.
        RuntimeError: On API or transcription errors.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable is not set.")

    client = Groq(api_key=api_key)

    # Determine suffix for the temp file
    suffix = _get_suffix(filename)

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        with open(tmp_path, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                file=(filename, audio_file.read()),
                model=model,
                response_format="text",
                language="en",
            )
        # Groq returns a plain string when response_format="text"
        return str(transcription).strip()
    except Exception as e:
        raise RuntimeError(f"Groq STT error: {e}") from e
    finally:
        import os as _os
        try:
            _os.unlink(tmp_path)
        except OSError:
            pass


def _get_suffix(filename: str) -> str:
    """Return file extension (with dot) from filename, defaulting to .wav."""
    name = filename.lower()
    for ext in (".wav", ".mp3", ".m4a", ".ogg", ".webm", ".flac"):
        if name.endswith(ext):
            return ext
    return ".wav"
