from pathlib import Path
from typing import Any
from pypdf import PdfReader


def read_document_text(file_path: Path) -> str:
    """Extrae texto plano de archivos .md, .txt o .pdf."""
    suffix = file_path.suffix.lower()

    if suffix in {".md", ".txt"}:
        return file_path.read_text(encoding="utf-8", errors="ignore")

    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        pages_text: list[str] = []
        for page in reader.pages:
            extracted = page.extract_text() or ""
            if extracted.strip():
                pages_text.append(extracted.strip())
        return "\n\n".join(pages_text)

    raise ValueError(f"Formato no soportado: {suffix}")


def split_words_into_chunks(
    text: str,
    chunk_size: int = 300,
    overlap: int = 50,
) -> list[str]:
    """Divide el texto en fragmentos por palabras con solapamiento."""
    if chunk_size <= 0:
        raise ValueError("chunk_size debe ser mayor a 0.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap debe ser >= 0 y menor que chunk_size.")

    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        segment = words[start : start + chunk_size]
        if not segment:
            break
        chunks.append(" ".join(segment))
        if start + chunk_size >= len(words):
            break

    return chunks


def process_file(
    file_path: Path,
    source_name: str,
    chunk_size: int = 300,
    overlap: int = 50,
) -> list[dict[str, Any]]:
    """Lee un archivo y devuelve la lista de chunks con ID y metadatos."""
    raw_text = read_document_text(file_path)
    text_chunks = split_words_into_chunks(
        text=raw_text,
        chunk_size=chunk_size,
        overlap=overlap,
    )

    records: list[dict[str, Any]] = []
    for idx, chunk_text in enumerate(text_chunks):
        chunk_id = f"{source_name}::chunk_{idx}"
        records.append(
            {
                "id": chunk_id,
                "text": chunk_text,
                "metadata": {
                    "source": source_name,
                    "chunk_index": idx,
                },
            }
        )
    return records