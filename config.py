import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

CHROMA_DIR = str(BASE_DIR / "data" / "chroma")
UPLOAD_DIR = str(BASE_DIR / "uploads")

# chunking — 500 words per chunk with small overlap.
# works well for most docs, could switch to semantic splitting later
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

TOP_K = 8

for _dir in [CHROMA_DIR, UPLOAD_DIR]:
    os.makedirs(_dir, exist_ok=True)
