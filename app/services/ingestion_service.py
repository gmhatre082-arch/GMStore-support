from app.core.config import chunk_size, chunk_overlap, knowledge_dir, store_name
from app.models.schemas import DocumentChunk
from pypdf import PdfReader

def split_text_with_overlap(
        text: str,
        size: int = chunk_size,
        overlap: int = chunk_overlap
) -> list[str]:
    cleaned_text = " ".join(text.split())
    if not cleaned_text:
        return []
    chunks: list[str] = []
    start = 0
    step = size - overlap

    while start < len(cleaned_text):
        end = start + size
        chunks.append(cleaned_text[start:end])
        start += step
    return chunks

def load_and_chunks_pdfs() -> tuple[int,list[DocumentChunk]]:
    pdf_files = sorted(knowledge_dir.glob("*.pdf"))
    all_chunks: list[DocumentChunk] = []

    for pdf_path in pdf_files:
        reader = PdfReader(str(pdf_path))
        full_text = ""

        for page in reader.pages:
            page_text = page.extract_text() or ""
            page_text = page_text.replace("ShopSphere",store_name)
            full_text += page_text + "\n"

        text_slices = split_text_with_overlap(full_text)

        for idx, slice_text in enumerate(text_slices):
            all_chunks.append(
                DocumentChunk(
                    id= f"{pdf_path.stem}-chunk-{idx}",
                    text=slice_text,
                    source=pdf_path.name,
                    chunk_index =idx,
                )
            )
    return len(pdf_files), all_chunks
        



