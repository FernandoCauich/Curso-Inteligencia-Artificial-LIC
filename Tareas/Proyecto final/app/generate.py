import os
from typing import Any
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

GENERATION_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

SYSTEM_INSTRUCTION = """Eres el asistente de ventas y atención al cliente de "Carnicería y Distribuidora del Sureste".
Responde ÚNICAMENTE utilizando la información contenida en los fragmentos de contexto proporcionados.
Reglas estrictas:
1. No inventes precios, cortes, políticas, horarios, tiempos de conservación ni datos que no aparezcan en el contexto.
2. Si el contexto no contiene la respuesta o la información es insuficiente, dilo claramente y ofrece contactar o revisar con la carnicería sin suponer nada.
3. Responde en español claro, amable y directo, orientado a ayudar al cliente.
4. Cuando uses información de los fragmentos, cita el nombre del documento fuente entre corchetes, por ejemplo: [02_lista_precios_y_mayoreo.md].
"""


def _get_client() -> genai.Client:
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Falta GOOGLE_API_KEY en el entorno o en el archivo .env.")
    return genai.Client(api_key=api_key)


def build_context_block(matches: list[dict[str, Any]]) -> str:
    """Formatea los chunks recuperados de ChromaDB para incluirlos en el prompt."""
    if not matches:
        return "NO HAY FRAGMENTOS RECUPERADOS."

    blocks: list[str] = []
    for idx, item in enumerate(matches, start=1):
        source = item.get("source", "desconocido")
        chunk_index = item.get("chunk_index", 0)
        similarity = item.get("similarity", 0.0)
        text = item.get("text", "").strip()
        blocks.append(
            f"[Fragmento {idx} | Fuente: {source} | Chunk: {chunk_index} | Similitud: {similarity}]\n{text}"
        )
    return "\n\n---\n\n".join(blocks)


def generate_grounded_answer(
    question: str,
    matches: list[dict[str, Any]],
    model_name: str | None = None,
) -> dict[str, Any]:
    """Genera una respuesta fundamentada estrictamente en los matches recuperados."""
    clean_question = question.strip()
    if not clean_question:
        raise ValueError("La pregunta no puede estar vacía.")

    if not matches:
        return {
            "answer": (
                "No encontré información relevante en los documentos indexados para responder "
                "a tu consulta con seguridad. ¿Podrías reformular tu pregunta o consultar "
                "directamente con Carnicería y Distribuidora del Sureste?"
            ),
            "model": model_name or GENERATION_MODEL,
            "grounded": False,
        }

    client = _get_client()
    target_model = model_name or GENERATION_MODEL
    context_text = build_context_block(matches)

    prompt = (
        f"Contexto recuperado:\n{context_text}\n\n"
        f"Pregunta del cliente:\n{clean_question}\n\n"
        "Responde basándote únicamente en el contexto anterior e incluye las fuentes citadas."
    )

    response = client.models.generate_content(
        model=target_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.2,
        ),
    )

    answer_text = (response.text or "").strip()
    if not answer_text:
        answer_text = (
            "No fue posible generar una respuesta a partir de los documentos disponibles."
        )

    return {
        "answer": answer_text,
        "model": target_model,
        "grounded": True,
    }