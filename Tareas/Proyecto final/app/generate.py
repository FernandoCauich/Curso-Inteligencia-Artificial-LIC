import os
from typing import Any
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

GENERATION_MODEL = os.getenv("GENERATION_MODEL", "gemini-3.5-flash-lite")
MIN_SIMILARITY_SCORE = float(os.getenv("MIN_SCORE", "0.45"))

SYSTEM_PROMPT = """Eres el asistente comercial de Carnicería y Distribuidora del Sureste.
Reglas obligatorias:
1. Responde SIEMPRE en español.
2. Usa ÚNICAMENTE la información contenida en los fragmentos recuperados proporcionados en el contexto.
3. Cita tus fuentes usando los números de fragmento entre corchetes, por ejemplo [1], [2], etc.
4. Si la información solicitada no aparece en los fragmentos o no hay evidencia suficiente para responder con certeza, abstente explícitamente diciendo: "No tengo evidencia suficiente en los documentos del catálogo para responder a esa consulta." No inventes precios, cortes ni condiciones."""


def generate_grounded_answer(
    question: str,
    matches: list[dict[str, Any]],
    min_score: float = MIN_SIMILARITY_SCORE,
) -> dict[str, Any]:
    """Genera una respuesta anclada a los chunks recuperados o se abstiene si no hay evidencia."""
    if not matches:
        return {
            "answer": "No tengo evidencia suficiente en los documentos indexados para responder a esa consulta.",
            "model": GENERATION_MODEL,
            "grounded": False,
            "abstained": True,
        }

    best_score = max(float(m.get("similarity", 0.0)) for m in matches)
    if best_score < min_score:
        return {
            "answer": "No tengo evidencia suficiente en los documentos del catálogo para responder a esa consulta (la similitud con el corpus está por debajo del umbral mínimo).",
            "model": GENERATION_MODEL,
            "grounded": False,
            "abstained": True,
        }

    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Falta GOOGLE_API_KEY en el archivo .env.")

    context_blocks: list[str] = []
    for idx, item in enumerate(matches, start=1):
        source = item.get("source", "desconocido")
        chunk_idx = item.get("chunk_index", 0)
        score = item.get("similarity", 0.0)
        text = str(item.get("text", "")).strip()
        context_blocks.append(
            f"[{idx}] (Archivo: {source}, Fragmento: {chunk_idx}, Similitud: {score})\n{text}"
        )

    context_text = "\n\n---\n\n".join(context_blocks)
    user_prompt = (
        f"CONTEXTO RECUPERADO:\n{context_text}\n\n"
        f"PREGUNTA DEL CLIENTE:\n{question.strip()}\n\n"
        "Responde en español basándote exclusivamente en el contexto anterior e incluye las citas [n] correspondientes. "
        "Si el contexto no contiene la respuesta, abstente explícitamente."
    )

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.1,
        ),
    )

    answer_text = (response.text or "").strip()
    if not answer_text:
        answer_text = "No tengo evidencia suficiente en los documentos del catálogo para responder a esa consulta."

    lower_ans = answer_text.lower()
    abstained = (
        "no tengo evidencia suficiente" in lower_ans
        or "no se encuentra en los documentos" in lower_ans
        or "no aparece en los documentos" in lower_ans
    )

    return {
        "answer": answer_text,
        "model": GENERATION_MODEL,
        "grounded": not abstained,
        "abstained": abstained,
    }