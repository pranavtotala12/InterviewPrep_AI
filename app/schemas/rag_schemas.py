from typing import Any, List
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        description="The technical interview question to ask.",
        examples=["What is delegation in Canvas apps and why does it matter?"],
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of relevant document chunks to retrieve.",
    )


class SourceCitation(BaseModel):
    chunk_id: str
    source: str
    page_number: Any
    similarity_score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: List[SourceCitation]


class UploadResponse(BaseModel):
    filename: str
    pages_extracted: int
    chunks_indexed: int
    total_database_records: int
    message: str