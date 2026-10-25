"""Chroma stores the text, the source of each passage and its embedding."""
from functools import lru_cache

import chromadb
from chromadb.config import Settings

import settings


@lru_cache(maxsize=1)
def collection():
    client = chromadb.PersistentClient(
        path=str(settings.DATA / "chroma"),
        settings=Settings(anonymized_telemetry=False),
    )
    if settings.EMBEDDING_MODEL == "minilm":
        # Chroma downloads all-MiniLM-L6-v2 once and runs it on the CPU.
        return client.get_or_create_collection("guides-minilm-v1")

    if settings.EMBEDDING_MODEL == "bge":
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

        model = SentenceTransformerEmbeddingFunction(
            model_name="BAAI/bge-small-en-v1.5", normalize_embeddings=True,
        )
        # Even two 384-dimensional models need separate indexes.
        return client.get_or_create_collection("guides-bge-v1", embedding_function=model)

    raise ValueError("Set EMBEDDING_MODEL to minilm or bge in .env.")


def save_passages(table, source, passages):
    for start in range(0, len(passages), 32):
        batch = passages[start:start + 32]
        numbers = range(start, start + len(batch))
        # Stable IDs let you repeat an import without duplicating rows.
        table.upsert(
            ids=[f"{source}#{i}" for i in numbers],
            documents=batch,
            metadatas=[{"source": source, "chunk": i} for i in numbers],
        )


def search(question):
    question = question.strip()
    if not question:
        raise ValueError("Type a question first.")
    table = collection()
    count = table.count()
    if not count:
        raise RuntimeError("No guides indexed. Run python index_docs.py first.")
    if settings.EMBEDDING_MODEL == "bge":
        question = "Represent this sentence for searching relevant passages: " + question
    result = table.query(query_texts=[question], n_results=min(settings.TOP_K, count))
    # Chroma returns one list per query. We sent one query, so take list zero.
    texts = result["documents"][0]
    metadata = result["metadatas"][0]
    return [dict(info, text=text) for info, text in zip(metadata, texts)]
