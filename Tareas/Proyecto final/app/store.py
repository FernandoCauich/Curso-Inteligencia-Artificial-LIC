import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

STORE_FILE = Path(os.getenv("VECTOR_STORE_FILE", "./data_store.json"))
COLLECTION_NAME = "carniceria_sureste_docs"
_LAST_INDEXED_AT: str | None = None


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _load_records() -> dict[str, dict[str, Any]]:
    if not STORE_FILE.exists():
        return {}
    try:
        raw = json.loads(STORE_FILE.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return raw
    except Exception:
        pass
    return {}


def _save_records(records: dict[str, dict[str, Any]]) -> None:
    STORE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STORE_FILE.write_text(
        json.dumps(records, ensure_ascii=False),
        encoding="utf-8",
    )


def upsert_chunks(
    chunks: list[dict[str, Any]],
    embeddings: list[list[float]],
) -> int:
    """Inserta o actualiza chunks y sus embeddings en almacenamiento local persistente."""
    global _LAST_INDEXED_AT

    if not chunks:
        return 0

    if len(chunks) != len(embeddings):
        raise ValueError("La cantidad de chunks y embeddings no coincide.")

    records = _load_records()

    for chunk, vec in zip(chunks, embeddings):
        chunk_id = str(chunk["id"])
        records[chunk_id] = {
            "id": chunk_id,
            "text": str(chunk["text"]),
            "metadata": dict(chunk.get("metadata") or {}),
            "embedding": [float(x) for x in vec],
        }

    _save_records(records)
    _LAST_INDEXED_AT = datetime.now(timezone.utc).isoformat()
    return len(chunks)


def query_similar_chunks(
    query_embedding: list[float],
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Busca los top_k chunks más similares al vector de consulta usando similitud coseno."""
    records = _load_records()
    if not records:
        return []

    scored: list[tuple[float, dict[str, Any]]] = []
    for item in records.values():
        emb = item.get("embedding") or []
        sim = _cosine_similarity(query_embedding, emb)
        scored.append((sim, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    top_items = scored[: max(1, top_k)]

    matches: list[dict[str, Any]] = []
    for idx, (sim, item) in enumerate(top_items):
        meta = item.get("metadata") or {}
        similarity = round(max(0.0, min(1.0, sim)), 4)
        distance = round(max(0.0, 1.0 - similarity), 4)
        matches.append(
            {
                "id": item.get("id", f"match_{idx}"),
                "text": item.get("text", ""),
                "source": meta.get("source", "desconocido"),
                "chunk_index": int(meta.get("chunk_index", idx)),
                "distance": distance,
                "similarity": similarity,
                "score": similarity,
            }
        )

    return matches


def get_store_stats() -> dict[str, Any]:
    """Devuelve el estado actual de la colección indexada."""
    records = _load_records()
    total_chunks = len(records)
    sources: set[str] = set()

    for item in records.values():
        meta = item.get("metadata") or {}
        if meta.get("source"):
            sources.add(str(meta["source"]))

    return {
        "collection_name": COLLECTION_NAME,
        "total_chunks": total_chunks,
        "documents_count": len(sources),
        "documents": sorted(sources),
        "last_indexed_at": _LAST_INDEXED_AT,
    }


def reset_collection() -> None:
    """Limpia todos los chunks indexados."""
    global _LAST_INDEXED_AT
    if STORE_FILE.exists():
        STORE_FILE.unlink()
    _LAST_INDEXED_AT = None