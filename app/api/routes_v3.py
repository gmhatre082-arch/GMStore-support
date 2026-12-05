from fastapi import APIRouter, Query
from app.models.schemas import QueryResponse
from app.services.rag_service import answer_threshold_query

router_v3 = APIRouter(prefix="/api/v3",tags=["V3-topkSimilarityThreshold"])

@router_v3.get("/query", response_model=QueryResponse)
def query_v3(question: str = Query(..., min_length=2)) -> QueryResponse:
    return answer_threshold_query(question)