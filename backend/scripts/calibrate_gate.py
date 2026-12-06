"""Print retrieval scores for the KB-only eval questions, to choose RETRIEVAL_MIN_SCORE.

Runs retrieve() for every question in brightwave-kb/data/eval_questions.json that has no
customer_id. Read-only: it searches the Qdrant collection from backend/.env and changes
nothing. Load the KB first (brightwave-kb/scripts/load_to_backend.py).

  uv run python scripts/calibrate_gate.py

Pick a RETRIEVAL_MIN_SCORE between the answer_rag scores and the others. `gap` is top1 - top2,
for RETRIEVAL_MIN_MARGIN.
"""

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings
from app.rag import QdrantVectorStore, Retriever, build_qdrant_client

EVAL_QUESTIONS = Path(__file__).resolve().parents[2] / "brightwave-kb/data/eval_questions.json"


async def main() -> int:
    questions = [
        q for q in json.loads(EVAL_QUESTIONS.read_text())["questions"] if q["customer_id"] is None
    ]

    settings = get_settings()
    client = build_qdrant_client(settings)
    try:
        store = QdrantVectorStore(client, settings.qdrant_collection, settings.embedding_model)
        status = await store.status()
        if not status.points_count:
            print(f"No points in {settings.qdrant_collection!r} ({status}). Load the KB first.")
            return 1

        retriever = Retriever(store, default_k=settings.retrieval_top_k)
        rows = [(q, await retriever.retrieve(q["question"])) for q in questions]
    finally:
        await client.close()

    print(f"{'id':<4}  {'expected_route':<14}  {'top_score':>9}  {'gap':>6}  top doc")
    for question, chunks in rows:
        top = chunks[0] if chunks else None
        score = f"{top.score:.3f}" if top else "-"
        gap = f"{chunks[0].score - chunks[1].score:.3f}" if len(chunks) > 1 else "-"
        doc = f"{top.doc_id} > {top.section}" if top else "-"
        print(f"{question['id']:<4}  {question['expected_route']:<14}  {score:>9}  {gap:>6}  {doc}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
