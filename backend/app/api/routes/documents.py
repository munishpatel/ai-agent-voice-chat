from fastapi import APIRouter, status

from app.api.deps import VectorStoreDep
from app.schemas.documents import IngestRequest, IngestResponse

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
async def ingest_documents(request: IngestRequest, vector_store: VectorStoreDep) -> IngestResponse:
    await vector_store.add([document.to_document() for document in request.documents])
    return IngestResponse(ingested=len(request.documents))
