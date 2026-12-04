from fastapi import APIRouter, Query
from app.models.schemas import IngestResponse, QueryResponse
from app.services.rag_service import answer_semantic_query, ingest_semantic_knowledge_base

router_v2 = APIRouter(prefix="/api/v2", tags=["v2-semantic-chunking"])

@router_v2.get("/query", response_model=QueryResponse)
def query_v2(question: str = Query(..., min_length=2)) -> QueryResponse:
    return answer_semantic_query(question)

@router_v2.post("/ingest", response_model=IngestResponse)
def ingest_v2(force: bool=False) -> IngestResponse:
    return ingest_semantic_knowledge_base(force=force)
