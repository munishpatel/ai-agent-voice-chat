import asyncio
import logging
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import AsyncQdrantClient, models

from app.core.config import Settings
from app.rag.base import Document, RetrievedDocument, SearchFilter, VectorStoreStatus

logger = logging.getLogger(__name__)

# The payload is the whole Document, so metadata fields are nested under `metadata.`.
INDEXED_KEYWORD_FIELDS = ("metadata.tiers", "metadata.category", "metadata.doc_id")

# Seconds allowed for a whole status check.
STATUS_TIMEOUT = 2.0


def build_qdrant_client(settings: Settings) -> AsyncQdrantClient:
    return AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key.get_secret_value(),
    )


def _point_id(document_id: str) -> str:
    """Qdrant point IDs must be UUIDs or integers, so derive a stable UUID."""
    return str(uuid5(NAMESPACE_URL, document_id))


def _to_qdrant_filter(metadata_filter: SearchFilter | None) -> models.Filter | None:
    if metadata_filter is None:
        return None

    # On a list field such as `tiers`, MatchValue matches if any element equals the value.
    conditions = [
        models.FieldCondition(key=f"metadata.{key}", match=models.MatchValue(value=value))
        for key, value in (("category", metadata_filter.category), ("tiers", metadata_filter.tier))
        if value is not None
    ]
    return models.Filter(must=conditions) if conditions else None


# Local FastEmbed model (384 dims). The collection was indexed with it: changing it means
# recreating the collection and reloading the knowledge base.
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


class QdrantVectorStore:
    """Vector store backed by Qdrant, embedding text locally with FastEmbed."""

    def __init__(
        self, client: AsyncQdrantClient, collection: str, embedding_model: str = EMBEDDING_MODEL
    ) -> None:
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

    async def ensure_payload_indexes(self) -> None:
        """Index the fields used in filters. Qdrant ignores indexes that already exist."""
        for field in INDEXED_KEYWORD_FIELDS:
            await self._client.create_payload_index(
                collection_name=self._collection,
                field_name=field,
                field_schema=models.PayloadSchemaType.KEYWORD,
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

    async def search(
        self, query: str, top_k: int, metadata_filter: SearchFilter | None = None
    ) -> list[RetrievedDocument]:
        response = await self._client.query_points(
            collection_name=self._collection,
            query=self._embed(query),
            query_filter=_to_qdrant_filter(metadata_filter),
            limit=top_k,
            with_payload=True,
        )
        return [
            RetrievedDocument(**(point.payload or {}), score=point.score)
            for point in response.points
        ]

    async def status(self) -> VectorStoreStatus:
        status = VectorStoreStatus(reachable=False)
        try:
            async with asyncio.timeout(STATUS_TIMEOUT):
                exists = await self._client.collection_exists(self._collection)
                status = VectorStoreStatus(reachable=True, collection_exists=exists)
                if exists:
                    status.points_count = (await self._client.count(self._collection)).count
        except Exception as exc:
            # Only the type: Qdrant errors can carry response headers and bodies.
            logger.warning("Qdrant status check failed: %s", type(exc).__name__)
        return status

    def _embed(self, text: str) -> models.Document:
        return models.Document(text=text, model=self._embedding_model)
