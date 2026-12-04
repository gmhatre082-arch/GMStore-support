from app.core.config import (
    llm_client,
    embedding_model,
    pinecone_index,
    pinecone_namespace,
    top_k_results
)
from app.models.schemas import DocumentChunk

def embed_texts(texts: list[str]) -> list[list[float]]:
    response = llm_client.embeddings.create(
        model= embedding_model,
        input= texts,
        dimensions= 1024
    )
    return [item.embedding for item in response.data]

def get_namespace_vector_count(namespace: str = pinecone_namespace) -> int:
    stats = pinecone_index.describe_index_stats()
    namespaces = stats.namespaces or {}
    ns_info = namespaces.get(namespace)
    if not ns_info:
        return 0
    return ns_info.vector_count or 0

def upsert_chunks_to_pinecone(chunks: list[DocumentChunk], namespace: str = pinecone_namespace) -> int:
    if not chunks:
        return 0

    vectors = embed_texts([chunk.text for chunk in chunks])

    records = [
        {
            "id":chunk.id,
            "values":vector,
            "metadata":{
                "text":chunk.text,
                "source":chunk.source,
                "chunk_index":chunk.chunk_index
            }
        }
        for chunk, vector in zip(chunks, vectors)
    ]

    pinecone_index.upsert(vectors=records, namespace=namespace)
    return len(records)

def search_relevant_chunks(question: str, top_k: int = top_k_results, namespace: str  = pinecone_namespace) -> list[dict]:
    query_vector = embed_texts([question])[0]
    search_results = pinecone_index.query(
        vector=query_vector,
        top_k=top_k_results,
        namespace=namespace,
        include_metadata=True
    )
    matches = search_results.matches or []

    retrieved: list[dict] = []
    for match in matches:
        metadata = match.metadata or {}
        score = match.score or 0.0
        retrieved.append(
            {
                "text":metadata.get("text",""),
                "source":metadata.get("source","unknown"),
                "score":round(score,4)
            }
        )
    return retrieved





