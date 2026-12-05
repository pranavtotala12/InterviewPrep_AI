import os
from typing import Any, Dict, List
from dotenv import load_dotenv
from google import genai
from google.genai import types
from app.services.search_service import retrieve_relevant_chunks

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
GENERATION_MODEL = os.getenv("GENERATION_MODEL", "gemini-3.5-flash-lite")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY is not set in the .env file.")

client = genai.Client(api_key=API_KEY)


def build_rag_prompt(question: str, context_chunks: List[Dict[str, Any]]) -> str:
    """Formats retrieved chunks with source metadata into a grounded prompt."""
    formatted_contexts = []
    for idx, chunk in enumerate(context_chunks, start=1):
        source = chunk["metadata"].get("source", "Unknown Document")
        page = chunk["metadata"].get("page_number", "N/A")
        content = chunk["content"].strip()
        formatted_contexts.append(
            f"[Source {idx}: {source}, Page {page}]\n{content}"
        )

    context_block = "\n\n---\n\n".join(formatted_contexts)

    return f"""You are an expert technical interview coach for InterviewPrep AI.
Answer the candidate's interview question using ONLY the provided reference context below.

Rules:
1. Structure your answer clearly as if coaching a candidate for a technical interview (include a concise definition, key points/examples, and practical tips if supported by the text).
2. Cite your sources inline using the format [Source X, Page Y] whenever you state facts from the context.
3. If the provided context does not contain enough information to answer the question, explicitly state: "I don't have enough information in the uploaded preparation materials to answer that." Do NOT make up outside facts.

Reference Context:
{context_block}

Candidate Question:
{question}
"""


def generate_interview_answer(question: str, top_k: int = 3) -> Dict[str, Any]:
    """End-to-end RAG pipeline: retrieves relevant chunks and generates a grounded answer."""
    # 1. Retrieve top-k semantically similar chunks from PostgreSQL
    retrieved_chunks = retrieve_relevant_chunks(query=question, top_k=top_k)

    if not retrieved_chunks:
        return {
            "question": question,
            "answer": "No relevant study materials were found in the database.",
            "sources": [],
        }

    # 2. Construct the grounded prompt
    prompt = build_rag_prompt(question=question, context_chunks=retrieved_chunks)

    # 3. Generate answer with low temperature (0.2) to minimize hallucination
    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
        ),
    )

    # 4. Format clean source references for the API response
    sources = [
        {
            "chunk_id": c["chunk_id"],
            "source": c["metadata"].get("source", "Unknown"),
            "page_number": c["metadata"].get("page_number", "N/A"),
            "similarity_score": round(c["score"], 4),
        }
        for c in retrieved_chunks
    ]

    return {
        "question": question,
        "answer": response.text,
        "sources": sources,
    }