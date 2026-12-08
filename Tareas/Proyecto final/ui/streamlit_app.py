import httpx
import streamlit as st

API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Asistente de Ventas RAG — Carnicería",
    page_icon="🥩",
    layout="wide",
)

st.title("🥩 Asistente de Ventas RAG — Carnicería y Distribuidora del Sureste")
st.caption(
    "Consulta catálogo, precios, mayoreo, entregas, conservación y políticas con respuestas respaldadas por documentos indexados y citas verificables."
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_citations" not in st.session_state:
    st.session_state.last_citations = []

with st.sidebar:
    st.subheader("Estado del sistema")
    api_online = False
    try:
        res = httpx.get(f"{API_BASE_URL}/health", timeout=4.0)
        if res.status_code == 200:
            health = res.json()
            api_online = True
            st.success(f"API FastAPI conectada ({health.get('indexed_chunks', 0)} chunks)")
            if not health.get("google_api_key_configured"):
                st.warning("Falta configurar GOOGLE_API_KEY en .env")
        else:
            st.error(f"Error en API: {res.status_code}")
    except Exception:
        st.error(f"No se puede conectar a {API_BASE_URL}")

    st.divider()
    st.subheader("Indexar documentos")

    uploaded_files = st.file_uploader(
        "Subir archivos (.md, .txt, .pdf)",
        type=["md", "txt", "pdf"],
        accept_multiple_files=True,
    )
    chunk_size = st.slider("Tamaño de chunk (palabras)", min_value=150, max_value=600, value=300, step=50)
    overlap = st.slider("Solapamiento (palabras)", min_value=0, max_value=150, value=50, step=10)
    reset_index = st.checkbox("Limpiar colección antes de indexar", value=False)

    if st.button("Ingestar / Actualizar base", type="primary", use_container_width=True, disabled=not api_online):
        with st.spinner("Procesando documentos y generando embeddings..."):
            try:
                files_payload = []
                if uploaded_files:
                    for uf in uploaded_files:
                        files_payload.append(
                            ("files", (uf.name, uf.getvalue(), uf.type or "application/octet-stream"))
                        )
                data_payload = {
                    "chunk_size": str(chunk_size),
                    "overlap": str(overlap),
                    "reset": str(reset_index).lower(),
                }
                resp = httpx.post(
                    f"{API_BASE_URL}/ingest",
                    files=files_payload if files_payload else None,
                    data=data_payload,
                    timeout=120.0,
                )
                if resp.status_code == 200:
                    info = resp.json()
                    st.success(
                        f"Indexados {info.get('documents_indexed', 0)} documentos y {info.get('chunks_indexed', 0)} chunks."
                    )
                else:
                    st.error(f"Error al ingestar ({resp.status_code}): {resp.text}")
            except Exception as exc:
                st.error(f"Fallo de conexión al ingestar: {exc}")

    st.divider()
    top_k = st.slider("Fragmentos a recuperar (top-k)", min_value=2, max_value=8, value=4)

col_chat, col_sources = st.columns([1.3, 1.0], gap="large")

with col_chat:
    st.subheader("Chat de ventas y consultas")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Pregunta por cortes, precios por kilo, mayoreo, envíos o conservación...")
    if question:
        if not question.strip():
            st.warning("Escribe una pregunta válida.")
        elif not api_online:
            st.error("La API FastAPI está desconectada.")
        else:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Consultando corpus y redactando respuesta..."):
                    try:
                        q_resp = httpx.post(
                            f"{API_BASE_URL}/query",
                            json={"question": question, "top_k": top_k},
                            timeout=60.0,
                        )
                        if q_resp.status_code == 200:
                            data = q_resp.json()
                            answer = data.get("answer", "")
                            if data.get("abstained"):
                                st.warning(answer)
                            else:
                                st.markdown(answer)
                            st.session_state.messages.append({"role": "assistant", "content": answer})
                            st.session_state.last_citations = data.get("citations", [])
                        else:
                            err_msg = f"Error en /query ({q_resp.status_code}): {q_resp.text}"
                            st.error(err_msg)
                            st.session_state.messages.append({"role": "assistant", "content": err_msg})
                    except Exception as exc:
                        err_msg = f"Error de conexión con la API: {exc}"
                        st.error(err_msg)
                        st.session_state.messages.append({"role": "assistant", "content": err_msg})

with col_sources:
    st.subheader("Fuentes y fragmentos recuperados")
    citations = st.session_state.last_citations
    if not citations:
        st.info("Haz una pregunta en el chat para ver los fragmentos recuperados y su similitud.")
    else:
        for item in citations:
            with st.expander(
                f"[{item['id']}] {item['source']} — Chunk #{item['chunk_index']} (Score: {item['score']})",
                expanded=True,
            ):
                st.write(item["text"])