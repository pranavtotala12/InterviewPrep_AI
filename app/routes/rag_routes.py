from pathlib import Path
import shutil
import time
from fastapi import APIRouter, File, HTTPException, UploadFile
from app.schemas.rag_schemas import AskRequest, AskResponse, UploadResponse
from app.services.chunking_service import chunk_text
from app.services.embedding_service import get_embeddings_batch
from app.services.pdf_service import extract_text_from_pdf
from app.services.rag_service import generate_interview_answer
from app.services.vector_store import (
    add_chunks_to_vector_store,
    get_record_count,
)

router = APIRouter()

UPLOAD_DIR = Path("data/pdfs")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@router.post("/ask", response_model=AskResponse)
def ask_interview_question(payload: AskRequest):
    """Answers an interview question using retrieved context from PostgreSQL and Gemini."""
    try:
        result = generate_interview_answer(
            question=payload.question, top_k=payload.top_k
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/documents/upload", response_model=UploadResponse)
async def upload_and_index_pdf(file: UploadFile = File(...)):
    """Uploads a PDF study guide, chunks it, generates embeddings, and stores in pgvector."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400, detail="Only PDF files are supported."
        )

    file_path = UPLOAD_DIR / file.filename

    try:
        # 1. Save uploaded file to disk
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # 2. Extract and chunk text
        pages = extract_text_from_pdf(str(file_path))
        chunks = chunk_text(pages, chunk_size=500, chunk_overlap=100)

        if not chunks:
            raise HTTPException(
                status_code=400, detail="No readable text found in PDF."
            )

        # 3. Generate embeddings in batches
        chunk_texts = [c["content"] for c in chunks]
        batch_size = 10
        all_embeddings = []

        for i in range(0, len(chunk_texts), batch_size):
            batch = chunk_texts[i : i + batch_size]
            embeddings = get_embeddings_batch(batch)
            all_embeddings.extend(embeddings)
            time.sleep(0.3)

        # 4. Store in PostgreSQL (pgvector)
        add_chunks_to_vector_store(chunks, all_embeddings)

        return UploadResponse(
            filename=file.filename,
            pages_extracted=len(pages),
            chunks_indexed=len(chunks),
            total_database_records=get_record_count(),
            message="Document processed and indexed successfully.",
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to process PDF: {str(e)}"
        )