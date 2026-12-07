from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import chromadb

CHROMA_DIR = Path("./chroma")
COLLECTION_NAME = "carniceria_sureste_docs"

_LAST_INDEXED_AT: str | None = None


def get_collection() -> chromadb.Collection:
    """Obtiene o crea la colección persistente en disco dentro de ./chroma."""
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def upsert_chunks(
    chunks: list[dict[str, Any]],
    embeddings: list[list[float]],
) -> int:
    """Inserta o actualiza chunks y sus embeddings en ChromaDB sin duplicar IDs."""
    global _LAST_INDEXED_AT

    if not chunks:
        return 0

    if len(chunks) != len(embeddings):
        raise ValueError(
            "La cantidad de chunks y embeddings no coincide."
        )

    collection = get_collection()
    ids = [str(chunk["id"]) for chunk in chunks]
    documents = [str(chunk["text"]) for chunk in chunks]
    metadatas = [dict(chunk["metadata"]) for chunk in chunks]

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )

    _LAST_INDEXED_AT = datetime.now(timezone.utc).isoformat()
    return len(ids)


def query_similar_chunks(
    query_embedding: list[float],
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Busca los top_k chunks más cercanos al vector de consulta."""
    collection = get_collection()
    total_items = collection.count()
    if total_items == 0:
        return []

    n_results = min(max(1, top_k), total_items)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    ids = (results.get("ids") or [[]])[0]
    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    dists = (results.get("distances") or [[]])[0]

    matches: list[dict[str, Any]] = []
    for idx, doc_text in enumerate(docs):
        meta = metas[idx] if idx < len(metas) and metas[idx] else {}
        distance = float(dists[idx]) if idx < len(dists) and dists[idx] is not None else 0.0
        # En espacio coseno de Chroma, distance suele estar en [0, 2]; similitud aproximada = 1 - distance
        similarity = round(max(0.0, min(1.0, 1.0 - distance)), 4)
        matches.append(
            {
                "id": ids[idx] if idx < len(ids) else f"match_{idx}",
                "text": doc_text,
                "source": meta.get("source", "desconocido"),
                "chunk_index": meta.get("chunk_index", idx),
                "distance": round(distance, 4),
                "similarity": similarity,
            }
        )

    return matches


def get_store_stats() -> dict[str, Any]:
    """Devuelve el estado actual de la colección en ChromaDB."""
    collection = get_collection()
    total_chunks = collection.count()
    sources: set[str] = set()

    if total_chunks > 0:
        peek = collection.get(include=["metadatas"])
        for meta in peek.get("metadatas") or []:
            if meta and meta.get("source"):
                sources.add(str(meta["source"]))

    return {
        "collection_name": COLLECTION_NAME,
        "total_chunks": total_chunks,
        "documents_count": len(sources),
        "documents": sorted(sources),
        "last_indexed_at": _LAST_INDEXED_AT,
    }


def reset_collection() -> None:
    """Limpia y recrea la colección (útil para reindexar desde cero)."""
    global _LAST_INDEXED_AT
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass
    client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    _LAST_INDEXED_AT = None