from app.core.config import chunk_size, chunk_overlap, knowledge_dir, store_name
from app.models.schemas import DocumentChunk
from pypdf import PdfReader
import math #v2-semanticchunking
import re #v2-semanticchunking
from app.services.vector_service import embed_texts #v2-semanticchunking

# for v1-fixedsizechunking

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

#for v2-semanticchunking

def cosine_similarity(vect_a: list[float], vect_b: list[float]) -> float:
    dot = sum(a*b for a,b in zip(vect_a, vect_b))
    norm_a = math.sqrt(sum(a*a for a in vect_a))
    norm_b = math.sqrt(sum(b*b for b in vect_b))

    if norm_a==0 or norm_b==0:
        return 0.0
    return dot/(norm_a*norm_b)

def load_semantic_chunk_pdfs(
        similarity_threshold: float=0.35,
        max_chunk_chars: int=1000
) -> tuple[int, list[DocumentChunk]]:
    pdf_files = sorted(knowledge_dir.glob("*.pdf"))
    all_chunks: list[DocumentChunk] = []

    for pdf_path in pdf_files:
        reader = PdfReader(pdf_path)
        full_text = ""
        for page in reader.pages:
            page_text = page.extract_text() or ""
            page_text = page_text.replace("ShopSphere", store_name)
            full_text += page_text + "\n"

        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", full_text.strip())
            if len(s.strip())>10
        ]
        if not sentences:
            continue

        sentence_embeddings = embed_texts(sentences)

        grouped_texts: list[str] = []
        current_chunk = sentences[0]

        for i in range(1, len(sentences)):
            sim = cosine_similarity(sentence_embeddings[i-1], sentence_embeddings[i])
            if sim < similarity_threshold or (len(current_chunk) + len(sentences[i]) > max_chunk_chars):
                grouped_texts.append(current_chunk)
                current_chunk = sentences[i]
            else:
                current_chunk += " " + sentences[i]

        grouped_texts.append(current_chunk)

        for idx, chunk_text in enumerate(grouped_texts):
            all_chunks.append(
                DocumentChunk(
                    id=f"{pdf_path.stem}-sem-chunk-{idx}",
                    text=chunk_text,
                    source=pdf_path.name,
                    chunk_index=idx
                )
            )
    return len(pdf_files), all_chunks

