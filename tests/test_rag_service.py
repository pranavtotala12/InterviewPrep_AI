from pathlib import Path
import sys

# Ensure project root is in sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.services.rag_service import generate_interview_answer

if __name__ == "__main__":
    sample_questions = [
        "What is delegation in Canvas apps and why does it matter?",
        "How do you implement quantum cryptography in Power Automate?",  # Out-of-scope test
    ]

    for q in sample_questions:
        print("=" * 70)
        print(f"QUESTION: {q}")
        print("=" * 70)

        result = generate_interview_answer(question=q, top_k=3)

        print("\nGENERATED INTERVIEW ANSWER:")
        print(result["answer"])

        print("\nRETRIEVED SOURCES:")
        for src in result["sources"]:
            print(
                f" - {src['source']} (Page {src['page_number']}) | Score: {src['similarity_score']}"
            )
        print("\n")