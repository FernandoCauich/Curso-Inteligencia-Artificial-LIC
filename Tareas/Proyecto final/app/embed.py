import math
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")


def get_genai_client() -> genai.Client:
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Falta GOOGLE_API_KEY en el entorno o en el archivo .env."
        )
    return genai.Client(api_key=api_key)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Genera vectores usando el modelo de embeddings de Google AI."""
    if not texts:
        return []

    client = get_genai_client()
    vectors: list[list[float]] = []

    batch_size = 10
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
        )
        for item in response.embeddings:
            vectors.append([float(v) for v in item.values])

    return vectors


def embed_text(text: str) -> list[float]:
    """Genera el vector de una consulta individual."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("El texto a vectorizar no puede estar vacío.")
    return embed_texts([cleaned])[0]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Calcula la similitud coseno entre dos vectores."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)