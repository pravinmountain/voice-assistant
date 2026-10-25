"""Settings shared by the indexer, terminal app and API."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

CHAT_MODEL = os.getenv("CHAT_MODEL", "openai/gpt-oss-20b")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "whisper-large-v3-turbo")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "minilm").strip().lower()
TOP_K = 4
HISTORY_TURNS = 3
MAX_AUDIO_BYTES = 10 * 1024 * 1024
