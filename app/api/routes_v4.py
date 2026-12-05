from fastapi import APIRouter, Query
from app.models.schemas import IngestResponse, QueryResponse
from app.services.rag_service import answer_metadata_filtered_query

router_v4 = APIRouter(prefix="/api/v4", tags=["V4-metadataFiltering"])

@router_v4.get("/query",response_model=QueryResponse)
def query_v4(
        question: str = Query(..., min_length=2),
        source_filter: str | None = Query(
            None,
            description="Exact PDF filename in knowledge/, e.g. payment-refund-policy.pdf"
        )
) -> QueryResponse:
    return answer_metadata_filtered_query(
        question=question,
        source_filter=source_filter
    )