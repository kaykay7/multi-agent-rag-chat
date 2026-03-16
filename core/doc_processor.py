import fitz  # PyMuPDF
from pathlib import Path
from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    metadata: dict


def extract_text(filepath: str) -> list[dict]:
    """Pull text out of a file. Returns list of {text, page} dicts."""
    path = Path(filepath)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return _extract_pdf(filepath)
    elif suffix in (".txt", ".md", ".rst"):
        raw = path.read_text(encoding="utf-8", errors="ignore")
        return [{"text": raw, "page": 1}]
    else:
        raise ValueError(f"Can't handle {suffix} files yet")


def _extract_pdf(filepath: str) -> list[dict]:
    doc = fitz.open(filepath)
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text()
        if text.strip():
            pages.append({"text": text, "page": i + 1})
    doc.close()
    return pages


def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    """Word-level chunking with overlap. Simple but reliable."""
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = start + size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start = end - overlap
        if overlap >= size:
            start = end
    return chunks


def process_document(filepath: str, chunk_size: int = 500, overlap: int = 50) -> list[Chunk]:
    """Main entry: file path -> list of Chunks ready for embedding."""
    filename = Path(filepath).name
    pages = extract_text(filepath)

    all_chunks = []
    for page_data in pages:
        texts = chunk_text(page_data["text"], chunk_size, overlap)
        for idx, t in enumerate(texts):
            all_chunks.append(Chunk(
                text=t,
                metadata={
                    "source": filename,
                    "page": page_data["page"],
                    "chunk_idx": idx,
                }
            ))
    return all_chunks
