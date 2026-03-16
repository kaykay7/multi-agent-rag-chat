import chromadb
import config
from core.doc_processor import Chunk
from core.embeddings import embed_texts, embed_query

_client = chromadb.PersistentClient(path=config.CHROMA_DIR)
_collection = _client.get_or_create_collection(
    name="documents",
    metadata={"hnsw:space": "cosine"},
)


def add_chunks(chunks: list[Chunk], doc_id: str):
    if not chunks:
        return

    texts = [c.text for c in chunks]
    metas = [c.metadata for c in chunks]
    ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]

    embeddings = embed_texts(texts)

    _collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metas,
    )


def query(text: str, top_k: int = None) -> list[dict]:
    top_k = top_k or config.TOP_K

    if _collection.count() == 0:
        return []

    embedding = embed_query(text)
    results = _collection.query(
        query_embeddings=[embedding],
        n_results=min(top_k, _collection.count()),
    )

    hits = []
    for i in range(len(results["ids"][0])):
        hits.append({
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "score": round(1 - results["distances"][0][i], 4),
        })
    return hits


def get_doc_count() -> int:
    return _collection.count()


def reset():
    """Wipe the collection. Used for the clear-all button."""
    global _collection
    _client.delete_collection("documents")
    _collection = _client.get_or_create_collection(
        name="documents",
        metadata={"hnsw:space": "cosine"},
    )
