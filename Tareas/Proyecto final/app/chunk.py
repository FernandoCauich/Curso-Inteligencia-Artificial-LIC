from pathlib import Path
from typing import Any
from pypdf import PdfReader


def extract_text_from_file(file_path: str | Path) -> str:
    """Extrae texto plano desde archivos .md, .txt o .pdf."""
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix in {".md", ".txt"}:
        return path.read_text(encoding="utf-8", errors="ignore").strip()

    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = []
        for page in reader.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages.append(page_text.strip())
        return "\n\n".join(pages).strip()

    raise ValueError(f"Formato no soportado: {suffix}. Usa .md, .txt o .pdf")


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 300,
    overlap: int = 50,
) -> list[dict[str, Any]]:
    """
    Divide un texto en fragmentos por palabras con solapamiento (overlap).
    Retorna una lista de diccionarios con id, text y metadata.
    """
    if overlap >= chunk_size:
        raise ValueError("El overlap debe ser menor que chunk_size.")

    words = text.split()
    if not words:
        return []

    chunks: list[dict[str, Any]] = []
    step = chunk_size - overlap
    chunk_idx = 0

    for start in range(0, len(words), step):
        end = start + chunk_size
        slice_words = words[start:end]
        if not slice_words:
            break

        chunk_content = " ".join(slice_words).strip()
        chunks.append(
            {
                "id": f"{source}::chunk_{chunk_idx}",
                "text": chunk_content,
                "metadata": {
                    "source": source,
                    "chunk_index": chunk_idx,
                    "word_count": len(slice_words),
                },
            }
        )
        chunk_idx += 1

        if end >= len(words):
            break

    return chunks


def process_file(
    file_path: str | Path,
    source_name: str | None = None,
    chunk_size: int = 300,
    overlap: int = 50,
) -> list[dict[str, Any]]:
    """Lee un archivo y devuelve sus chunks listos para indexar."""
    path = Path(file_path)
    source = source_name or path.name
    raw_text = extract_text_from_file(path)
    return chunk_text(
        text=raw_text,
        source=source,
        chunk_size=chunk_size,
        overlap=overlap,
    )