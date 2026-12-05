from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routes.rag_routes import router as rag_router
from app.services.vector_store import get_record_count

app = FastAPI(
    title="InterviewPrep AI API",
    description="RAG-powered technical interview preparation assistant using Gemini and PostgreSQL (pgvector).",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routes
app.include_router(rag_router, prefix="/api/v1", tags=["RAG Pipeline"])


@app.get("/health", tags=["System"])
def health_check():
    """Verifies API status and PostgreSQL vector store connection."""
    return {
        "status": "healthy",
        "indexed_chunks": get_record_count(),
    }