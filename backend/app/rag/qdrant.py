from uuid import NAMESPACE_URL, uuid5

from qdrant_client import AsyncQdrantClient, models

from app.core.config import Settings
from app.rag.base import Document, RetrievedDocument


def build_qdrant_client(settings: Settings) -> AsyncQdrantClient:
    return AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key.get_secret_value(),
    )


def _point_id(document_id: str) -> str:
    """Qdrant point IDs must be UUIDs or integers, so derive a stable UUID."""
    return str(uuid5(NAMESPACE_URL, document_id))


class QdrantVectorStore:
    """Vector store backed by Qdrant, embedding text locally with FastEmbed."""

    def __init__(self, client: AsyncQdrantClient, collection: str, embedding_model: str) -> None:
        self._client = client
        self._collection = collection
        self._embedding_model = embedding_model

    async def ensure_collection(self) -> None:
        if await self._client.collection_exists(self._collection):
            return

        await self._client.create_collection(
            collection_name=self._collection,
            vectors_config=models.VectorParams(
                size=self._client.get_embedding_size(self._embedding_model),
                distance=models.Distance.COSINE,
            ),
        )

    async def add(self, documents: list[Document]) -> None:
        points = [
            models.PointStruct(
                id=_point_id(document.id),
                vector=self._embed(document.content),
                payload=document.model_dump(),
            )
            for document in documents
        ]
        await self._client.upsert(collection_name=self._collection, points=points)

    async def search(self, query: str, top_k: int) -> list[RetrievedDocument]:
        response = await self._client.query_points(
            collection_name=self._collection,
            query=self._embed(query),
            limit=top_k,
            with_payload=True,
        )
        return [
            RetrievedDocument(**(point.payload or {}), score=point.score)
            for point in response.points
        ]

    def _embed(self, text: str) -> models.Document:
        return models.Document(text=text, model=self._embedding_model)
