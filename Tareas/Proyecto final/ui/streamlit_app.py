import os
from typing import Any

import httpx
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Asistente de Ventas RAG - Carnicería y Distribuidora del Sureste",
    page_icon="🥩",
    layout="wide",
)

st.title("🥩 Asistente de Ventas RAG — Carnicería y Distribuidora del Sureste")
st.caption(
    "Consulta catálogo, precios, mayoreo, entregas, conservación y políticas con respuestas "
    "respaldadas por documentos indexados y citas verificables."
)


def fetch_health() -> dict[str, Any] | None:
    try:
        resp = httpx.get(f"{BACKEND_URL}/health", timeout=5.0)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


def fetch_stats() -> dict[str, Any] | None:
    try:
        resp = httpx.get(f"{BACKEND_URL}/stats", timeout=5.0)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


if "messages" not in st.session_state:
    st.session_state.messages = []

if "last_sources" not in st.session_state:
    st.session_state.last_sources = []

if "last_chunks" not in st.session_state:
    st.session_state.last_chunks = []

with st.sidebar:
    st.header("Estado del sistema")
    health = fetch_health()
    if health and health.get("status") == "ok":
        st.success("API FastAPI conectada")
        if not health.get("google_api_key_configured"):
            st.warning("GOOGLE_API_KEY no detectada en el backend.")
    else:
        st.error(f"No se puede conectar a {BACKEND_URL}")

    stats = fetch_stats()
    if stats:
        col_a, col_b = st.columns(2)
        col_a.metric("Documentos", stats.get("documents_count", 0))
        col_b.metric("Chunks", stats.get("total_chunks", 0))
        if stats.get("documents"):
            with st.expander("Archivos indexados"):
                for doc_name in stats["documents"]:
                    st.write(f"• {doc_name}")

    st.divider()
    st.header("Indexar documentos")
    uploaded_files = st.file_uploader(
        "Subir archivos (.md, .txt, .pdf)",
        type=["md", "txt", "pdf"],
        accept_multiple_files=True,
    )
    chunk_size = st.slider("Tamaño de chunk (palabras)", min_value=120, max_value=800, value=300, step=20)
    overlap = st.slider("Solapamiento (palabras)", min_value=0, max_value=150, value=50, step=10)
    reset_db = st.checkbox("Limpiar colección antes de indexar", value=False)

    if st.button("Ingestar / Actualizar base", type="primary", use_container_width=True):
        with st.spinner("Procesando documentos y generando embeddings..."):
            try:
                form_data = {
                    "chunk_size": str(chunk_size),
                    "overlap": str(overlap),
                    "reset": str(reset_db).lower(),
                }
                if uploaded_files:
                    files_payload = [
                        ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
                        for f in uploaded_files
                    ]
                    response = httpx.post(
                        f"{BACKEND_URL}/ingest",
                        data=form_data,
                        files=files_payload,
                        timeout=120.0,
                    )
                else:
                    response = httpx.post(
                        f"{BACKEND_URL}/ingest",
                        data=form_data,
                        timeout=120.0,
                    )

                response.raise_for_status()
                result = response.json()
                st.success(
                    f"Listo: {result.get('chunks_upserted', 0)} chunks indexados desde "
                    f"{len(result.get('processed_files', []))} archivo(s)."
                )
                st.rerun()
            except httpx.HTTPStatusError as exc:
                st.error(f"Error del servidor ({exc.response.status_code}): {exc.response.text}")
            except Exception as exc:
                st.error(f"Error al indexar: {exc}")

    st.divider()
    top_k = st.slider("Fragmentos a recuperar (top_k)", min_value=1, max_value=8, value=4)
    if st.button("Limpiar historial de chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_sources = []
        st.session_state.last_chunks = []
        st.rerun()

chat_col, evidence_col = st.columns([1.45, 1.0])

with chat_col:
    st.subheader("Chat de ventas y consultas")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_prompt = st.chat_input(
        "Pregunta por cortes, precios por kilo, mayoreo, envíos o conservación..."
    )

    if user_prompt:
        st.session_state.messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Buscando información relevante y redactando respuesta..."):
                try:
                    resp = httpx.post(
                        f"{BACKEND_URL}/ask",
                        json={"question": user_prompt, "top_k": top_k},
                        timeout=60.0,
                    )
                    resp.raise_for_status()
                    data = resp.json()

                    answer = data.get("answer", "")
                    sources = data.get("sources", [])
                    chunks = data.get("retrieved_chunks", [])

                    st.markdown(answer)
                    if sources:
                        cited_names = ", ".join(
                            sorted({f"`{s.get('source')}`" for s in sources})
                        )
                        st.caption(f"Fuentes consultadas: {cited_names}")

                    st.session_state.messages.append({"role": "assistant", "content": answer})
                    st.session_state.last_sources = sources
                    st.session_state.last_chunks = chunks
                    st.rerun()
                except httpx.HTTPStatusError as exc:
                    err_msg = f"Error al consultar la API ({exc.response.status_code}): {exc.response.text}"
                    st.error(err_msg)
                    st.session_state.messages.append({"role": "assistant", "content": err_msg})
                except Exception as exc:
                    err_msg = f"No se pudo completar la consulta: {exc}"
                    st.error(err_msg)
                    st.session_state.messages.append({"role": "assistant", "content": err_msg})

with evidence_col:
    st.subheader("Fuentes y fragmentos recuperados")

    if not st.session_state.last_chunks:
        st.info("Haz una pregunta en el chat para ver los fragmentos recuperados y su similitud.")
    else:
        for idx, item in enumerate(st.session_state.last_chunks, start=1):
            src = item.get("source", "desconocido")
            c_idx = item.get("chunk_index", 0)
            sim = item.get("similarity", 0.0)
            text = item.get("text", "")

            with st.expander(f"#{idx} — {src} (chunk {c_idx} | sim: {sim})", expanded=(idx == 1)):
                st.write(text)