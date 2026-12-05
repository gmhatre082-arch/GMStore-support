from app.models.schemas import IngestResponse, QueryResponse
from app.services.vector_service import (
    get_namespace_vector_count, 
    upsert_chunks_to_pinecone, 
    search_relevant_chunks,
    search_chunks_with_threshold,
    search_chunks_with_metadata_filter
    )
from app.services.ingestion_service import load_and_chunks_pdfs, load_semantic_chunk_pdfs
from app.core.config import store_name, llm_client, chat_model

def ingest_knowledge_base(force: bool = False) -> IngestResponse:
    existing_count = get_namespace_vector_count()
    if existing_count > 0 and not force:
        print(f"[RAG Started] Pinecone has {existing_count} vectors in {store_name} namespace.")
        return IngestResponse(
            status="already_indexed",
            files_processed=0,
            chunks_upserted=existing_count
        )
    files_count, chunks = load_and_chunks_pdfs()
    upserted = upsert_chunks_to_pinecone(chunks)
    print(f"[RAG Processed] Processed {files_count} PDFs -> upserted {upserted} chunks into Pinecone")

    return IngestResponse(
        status="indexed",
        files_processed=files_count,
        chunks_upserted=upserted
    )

def answer_customer_query(question: str) -> QueryResponse:
    relevant_chunks = search_relevant_chunks(question)

    context_blocks = [
        f"Document: {item['text']}"
        for item in relevant_chunks
        if item["text"]
    ]

    final_context = "\n\n---\n\n".join(context_blocks)
    unique_sources = sorted({item["source"] for item in relevant_chunks if item["source"]})

    system_prompt = f"""
    You are an AI customer support assistant for {store_name}, an e-commerce company

    Answer the customer using ONLY the company information provided below.
    Keep answers helpful, clear and concise.

    If the answer is not available in the provided information, say:
    "I don't have that information in {store_name} company documents."

    Comapany Information:
    {final_context}
    """

    completion = llm_client.chat.completions.create(
        model=chat_model,
        temperature=0.2,
        messages=[
            {"role":"system","content":system_prompt},
            {"role":"user","content":question}
        ]
    )

    answer_text = completion.choices[0].message.content or ""

    return QueryResponse(
        question=question,
        answer=answer_text,
        sources=unique_sources
    )

# for v2-semanticchunking
semantic_namespace = "policies-semantic"

def ingest_semantic_knowledge_base(force: bool = False) -> IngestResponse:
    existing = get_namespace_vector_count(namespace=semantic_namespace)
    if existing > 0 and not force:
        return IngestResponse(
            status="skipped",
            files_processed=0,
            chunks_upserted=existing,
            message=f"Namespace '{semantic_namespace}' already has {existing} vectors"
        )

    files_count, chunks = load_semantic_chunk_pdfs()
    upserted = upsert_chunks_to_pinecone(chunks, namespace=semantic_namespace)
    return IngestResponse(
        status="success",
        files_processed=files_count,
        chunks_upserted=upserted,
        message=f"Semantically chunked {files_count} PDFs into '{semantic_namespace}'"
    )

def answer_semantic_query(question: str) -> QueryResponse:
    semantic_chunks = search_relevant_chunks(question, top_k=4, namespace=semantic_namespace)

    context_blocks = [
            f"Document: {item['text']}"
            for item in semantic_chunks
            if item["text"]
        ]
    
    final_context = "\n\n---\n\n".join(context_blocks)
    unique_sources = sorted({item["source"] for item in semantic_chunks if item["source"]})
    
    system_prompt = f"""
        You are an AI customer support assistant for {store_name}, an e-commerce company
    
        Answer the customer using ONLY the company information provided below.
        Keep answers helpful, clear and concise.
    
        If the answer is not available in the provided information, say:
        "I don't have that information in {store_name} company documents."
    
        Comapany Information:
        {final_context}
        """
    
    completion = llm_client.chat.completions.create(
        model=chat_model,
        temperature=0.2,
        messages=[
            {"role":"system","content":system_prompt},
            {"role":"user","content":question}
        ]
    )
    
    answer_text = completion.choices[0].message.content or ""
    
    return QueryResponse(
        question=question,
        answer=answer_text,
        sources=unique_sources
    )

# for V3-topkSimilarityThreshold
def answer_threshold_query(
    question: str,
    top_k: int = 4,
    min_score: float= 0.35,
    namespace: str = semantic_namespace
) -> QueryResponse:
    chunks = search_chunks_with_threshold(
        question=question,
        top_k=top_k,
        min_score=min_score,
        namespace=namespace
    )

    if not chunks:
        return QueryResponse(
            question=question,
            answer=f"I don't have that information in {store_name} company documents",
            sources=[]
        )

    context_blocks = [
        f"Document: {item['text']}"
        for item in chunks
        if item["text"]
    ]
    
    final_context = "\n\n---\n\n".join(context_blocks)
    unique_sources = sorted({item["source"] for item in chunks if item["source"]})

    system_prompt = f"""
    You are an AI customer support assistant for {store_name}, an e-commerce company

    Answer the customer using ONLY the company information provided below.
    Keep answers helpful, clear and concise.

    If the answer is not available in the provided information, say:
    "I don't have that information in {store_name} company documents."

    Comapany Information:
    {final_context}
    """

    completion = llm_client.chat.completions.create(
        model=chat_model,
        temperature=0.2,
        messages=[
            {"role":"system","content":system_prompt},
            {"role":"user","content":question}
        ]
    )

    answer_text = completion.choices[0].message.content or ""

    return QueryResponse(
        question=question,
        answer=answer_text,
        sources=unique_sources
    )

# for V4-metadataFiltering
def answer_metadata_filtered_query(
    question: str,
    source_filter: str | None = None,
    top_k: int = 4,
    min_score: float = 0.45,
    namespace: str = semantic_namespace,
) -> QueryResponse:
    chunks = search_chunks_with_metadata_filter(
        question=question,
        source_filter=source_filter,
        top_k=top_k,
        min_score=min_score,
        namespace=namespace,
    )

    if not chunks:
        return QueryResponse(
            question=question,
            answer=f"I don't have that information in {store_name} company documents.",
            sources=[],
        )

    context_blocks = [
            f"Document: {item['text']}"
            for item in chunks
            if item["text"]
        ]
        
    final_context = "\n\n---\n\n".join(context_blocks)
    unique_sources = sorted({item["source"] for item in chunks if item["source"]})

    system_prompt = f"""
    You are an AI customer support assistant for {store_name}, an e-commerce company

    Answer the customer using ONLY the company information provided below.
    Keep answers helpful, clear and concise.

    If the answer is not available in the provided information, say:
    "I don't have that information in {store_name} company documents."

    Comapany Information:
    {final_context}
    """

    completion = llm_client.chat.completions.create(
        model=chat_model,
        temperature=0.2,
        messages=[
            {"role":"system","content":system_prompt},
            {"role":"user","content":question}
        ]
    )

    answer_text = completion.choices[0].message.content or ""

    return QueryResponse(
        question=question,
        answer=answer_text,
        sources=unique_sources
    )

   
