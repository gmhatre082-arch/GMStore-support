from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from contextlib import asynccontextmanager
from app.services.rag_service import ingest_knowledge_base
from app.core.config import static_dir, store_name
from app.api.routes import router
from app.api.routes_v2 import router_v2 #for V2-semanticChunking
from app.api.routes_v3 import router_v3 #for V3-topkSimilarityThreshold
from app.api.routes_v4 import router_v4 #for V4-metadatFiltering

@asynccontextmanager
async def lifespan(app: FastAPI):
    ingest_knowledge_base(force=False)
    yield

app = FastAPI(title=f"{store_name} Customer Support RAG API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

app.include_router(router)
app.include_router(router_v2) #for V2-semanticChunking
app.include_router(router_v3) #for V3-topkSimilarityThreshold
app.include_router(router_v4) #for V4-metadatFiltering

@app.get("/", include_in_schema=False)
def serve_frontend():
    return FileResponse(static_dir/"index.html")