"""The only two calls to Groq are transcription and answer generation."""
import os
from pathlib import Path

from groq import Groq

import settings


def client():
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Add GROQ_API_KEY to .env and restart the app.")
    return Groq(api_key=key, timeout=60, max_retries=1)


def generate(messages):
    with client() as groq:
        reply = groq.chat.completions.create(
            model=settings.CHAT_MODEL,
            messages=messages,
            max_completion_tokens=2048,
        )
    answer = (reply.choices[0].message.content or "").strip()
    if not answer:
        raise RuntimeError("Groq returned no answer. Try a shorter question.")
    return answer


def transcribe(filename, audio):
    extension = Path(filename).suffix.lower()
    if extension not in {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm", ".mp4"}:
        raise ValueError("Use WAV, MP3, M4A, OGG, FLAC, WebM or MP4.")
    if not audio or len(audio) > settings.MAX_AUDIO_BYTES:
        raise ValueError("Choose a non-empty audio clip up to 10 MiB.")
    with client() as groq:
        transcript = groq.audio.transcriptions.create(
            model=settings.WHISPER_MODEL,
            file=("question" + extension, audio),
            language="en",
        )
    text = transcript.text.strip()
    if not text:
        raise ValueError("No speech detected. Try recording again.")
    return text
