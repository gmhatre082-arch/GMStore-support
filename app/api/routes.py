from fastapi import APIRouter, Query
from app.models.schemas import QueryResponse, IngestResponse
from app.services.rag_service import answer_customer_query, ingest_knowledge_base

router = APIRouter(prefix="/api/v1", tags=["v1-fixed-size-chunking-with-overlap"])

@router.get("/query", response_model=QueryResponse)
def query_support(question: str = Query(..., min_length=2, description= "Customer support question")):
    return answer_customer_query(question)

@router.post("/ingest", response_model=IngestResponse)
def reingest_policies(force: bool = True):
    return ingest_knowledge_base(force=force)

