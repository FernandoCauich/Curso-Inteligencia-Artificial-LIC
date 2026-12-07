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
    """Genera una lista de vectores usando el modelo de embeddings de Google AI."""
    if not texts:
        return []

    client = get_genai_client()
    vectors: list[list[float]] = []

    # Procesamos en lotes pequeños para respetar límites de cuota de la API
    batch_size = 20
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
        )
        for item in response.embeddings:
            vectors.append(list(item.values))

    return vectors


def embed_text(text: str) -> list[float]:
    """Genera el vector de un solo texto o pregunta."""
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


if __name__ == "__main__":
    frases = [
        "¿Cuánto cuesta el kilo de pechuga de pollo fileteada?",
        "Precio por kilogramo de filete de pechuga sin hueso",
        "Horario de salida de vuelos internacionales en el aeropuerto",
    ]
    vecs = embed_texts(frases)
    print("Similitud (parecidas):", round(cosine_similarity(vecs[0], vecs[1]), 4))
    print("Similitud (ajena):    ", round(cosine_similarity(vecs[0], vecs[2]), 4))