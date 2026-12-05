from app.core.config import (
    llm_client,
    embedding_model,
    pinecone_index,
    pinecone_namespace,
    top_k_results
)
from app.models.schemas import DocumentChunk

# for V1-fixedSizedChunkingWithOverlap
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

# for V2-semanticChunking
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


# for V3-topkSimilarityThreshold
def search_chunks_with_threshold(
    question: str,
    top_k: int = 4,
    min_score: float = 0.35,
    namespace: str = pinecone_namespace,
) -> list[dict]:
    query_vector = embed_texts([question])[0]
    results = pinecone_index.query(
        vector=query_vector,
        top_k=top_k,
        namespace=namespace,
        include_metadata=True,
    )

    matches = results.get("matches", []) if isinstance(results, dict) else results.matches
    filtered_chunks: list[dict] = []

    for match in matches:
        score = match["score"] if isinstance(match, dict) else match.score
        metadata = match["metadata"] if isinstance(match, dict) else match.metadata
        print(f"[v3 score: {score:.3f}] {metadata.get('source')}")
        if score >= min_score:
            filtered_chunks.append(metadata)

    return filtered_chunks

# for V4-metadataFiltering
def search_chunks_with_metadata_filter(
    question: str,
    source_filter: str | None = None,
    top_k: int = 4,
    min_score: float = 0.45,
    namespace: str = pinecone_namespace,
) -> list[dict]:
    query_vector = embed_texts([question])[0]

    pinecone_filter = {"source": {"$eq": source_filter}} if source_filter else None

    results = pinecone_index.query(
        vector=query_vector,
        top_k=top_k,
        namespace=namespace,
        filter=pinecone_filter,
        include_metadata=True,
    )

    matches = results.get("matches", []) if isinstance(results, dict) else results.matches
    filtered_chunks: list[dict] = []

    for match in matches:
        score = match["score"] if isinstance(match, dict) else match.score
        metadata = match["metadata"] if isinstance(match, dict) else match.metadata
        print(f"[v4 score: {score:.3f}] {metadata.get('source')}")
        if score >= min_score:
            filtered_chunks.append(metadata)

    return filtered_chunks





