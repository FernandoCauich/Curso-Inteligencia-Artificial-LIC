import os
import tempfile
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.chunk import process_file
from app.embed import embed_text, embed_texts
from app.generate import generate_grounded_answer
from app.store import get_store_stats, query_similar_chunks, reset_collection, upsert_chunks

load_dotenv()

DATA_DIR = Path("./data")
ALLOWED_EXTENSIONS = {".md", ".txt", ".pdf"}

app = FastAPI(
    title="API Sistema RAG - Carnicería y Distribuidora del Sureste",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Pregunta del cliente o usuario")
    top_k: int = Field(default=4, ge=1, le=12, description="Cantidad de chunks a recuperar")


class SourceCitation(BaseModel):
    source: str
    chunk_index: int
    similarity: float
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    model: str
    grounded: bool
    sources: list[SourceCitation]
    retrieved_chunks: list[dict[str, Any]]


@app.get("/health")
def health_check() -> dict[str, Any]:
    api_key_configured = bool(os.getenv("GOOGLE_API_KEY", "").strip())
    return {
        "status": "ok",
        "google_api_key_configured": api_key_configured,
    }


@app.get("/stats")
def stats() -> dict[str, Any]:
    return get_store_stats()

@app.post("/ingest")
async def ingest_documents(
    files: list[UploadFile | str] | None = File(default=None),
    chunk_size: int = Form(default=300),
    overlap: int = Form(default=50),
    reset: bool = Form(default=False),
) -> dict[str, Any]:
    """
    Indexa archivos subidos (.md, .txt, .pdf) o, si no se envían archivos,
    procesa los documentos encontrados en ./data.
    """
    if reset:
        reset_collection()

    all_chunks: list[dict[str, Any]] = []
    processed_files: list[str] = []

    valid_uploads: list[UploadFile] = []
    if files:
        for item in files:
            if isinstance(item, UploadFile) and item.filename:
                valid_uploads.append(item)

    try:
        if valid_uploads:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir)
                for upload in valid_uploads:
                    filename = Path(upload.filename or "documento.txt").name
                    suffix = Path(filename).suffix.lower()
                    if suffix not in ALLOWED_EXTENSIONS:
                        raise HTTPException(
                            status_code=400,
                            detail=f"Formato no permitido en '{filename}'. Usa .md, .txt o .pdf.",
                        )

                    temp_file = tmp_path / filename
                    content = await upload.read()
                    temp_file.write_bytes(content)

                    file_chunks = process_file(
                        file_path=temp_file,
                        source_name=filename,
                        chunk_size=chunk_size,
                        overlap=overlap,
                    )
                    all_chunks.extend(file_chunks)
                    processed_files.append(filename)
        else:
            if not DATA_DIR.exists():
                raise HTTPException(
                    status_code=404,
                    detail="No existe la carpeta ./data ni se enviaron archivos.",
                )

            candidate_files = sorted(
                p
                for p in DATA_DIR.iterdir()
                if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
            )
            if not candidate_files:
                raise HTTPException(
                    status_code=400,
                    detail="No se encontraron archivos .md, .txt o .pdf en ./data.",
                )

            for file_path in candidate_files:
                file_chunks = process_file(
                    file_path=file_path,
                    source_name=file_path.name,
                    chunk_size=chunk_size,
                    overlap=overlap,
                )
                all_chunks.extend(file_chunks)
                processed_files.append(file_path.name)

        if not all_chunks:
            raise HTTPException(
                status_code=400,
                detail="No se pudo extraer texto útil de los documentos.",
            )

        texts = [c["text"] for c in all_chunks]
        embeddings = embed_texts(texts)
        upserted_count = upsert_chunks(all_chunks, embeddings)
        current_stats = get_store_stats()

        return {
            "status": "ok",
            "processed_files": processed_files,
            "chunks_processed": len(all_chunks),
            "chunks_upserted": upserted_count,
            "store_stats": current_stats,
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error al indexar documentos: {exc}") from exc


@app.post("/ask", response_model=AskResponse)
def ask_question(payload: AskRequest) -> AskResponse:
    """Recupera fragmentos relevantes desde ChromaDB y genera una respuesta fundamentada."""
    try:
        query_vector = embed_text(payload.question)
        matches = query_similar_chunks(query_embedding=query_vector, top_k=payload.top_k)
        gen_result = generate_grounded_answer(
            question=payload.question,
            matches=matches,
        )

        sources: list[SourceCitation] = []
        seen_keys: set[tuple[str, int]] = set()
        for m in matches:
            src = str(m.get("source", "desconocido"))
            c_idx = int(m.get("chunk_index", 0))
            key = (src, c_idx)
            if key not in seen_keys:
                seen_keys.add(key)
                raw_text = str(m.get("text", "")).strip()
                excerpt = raw_text[:240] + ("..." if len(raw_text) > 240 else "")
                sources.append(
                    SourceCitation(
                        source=src,
                        chunk_index=c_idx,
                        similarity=float(m.get("similarity", 0.0)),
                        excerpt=excerpt,
                    )
                )

        return AskResponse(
            answer=gen_result["answer"],
            model=gen_result["model"],
            grounded=gen_result["grounded"],
            sources=sources,
            retrieved_chunks=matches,
        )

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error al procesar la pregunta: {exc}") from exc