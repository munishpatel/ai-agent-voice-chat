"""Print whether the Qdrant collection exists and how many points it holds.

Read-only: it never creates or modifies anything. Uses the settings from backend/.env.

  uv run python scripts/check_qdrant.py
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings
from app.rag import QdrantVectorStore, build_qdrant_client


async def main() -> int:
    settings = get_settings()
    client = build_qdrant_client(settings)
    try:
        store = QdrantVectorStore(client, settings.qdrant_collection, settings.embedding_model)
        status = await store.status()
    finally:
        await client.close()

    print(f"Collection: {settings.qdrant_collection}")
    if not status.reachable:
        print("Qdrant could not be reached. Check QDRANT_URL and QDRANT_API_KEY.")
        return 1

    print(f"Exists:     {'yes' if status.collection_exists else 'no'}")
    if status.collection_exists:
        count = "unknown" if status.points_count is None else status.points_count
        print(f"Points:     {count}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
