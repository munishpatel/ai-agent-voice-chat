from typing import Annotated, Self

from pydantic import BaseModel, Field, StringConstraints, model_validator

from app.rag import Document, Metadata

DocumentId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
DocumentContent = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=20_000)
]


class DocumentIn(BaseModel):
    id: DocumentId
    content: DocumentContent
    metadata: Metadata = Field(default_factory=dict)

    def to_document(self) -> Document:
        return Document(id=self.id, content=self.content, metadata=self.metadata)


class IngestRequest(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def check_unique_ids(self) -> Self:
        ids = [document.id for document in self.documents]
        if len(ids) != len(set(ids)):
            raise ValueError("document ids must be unique within a request")
        return self


class IngestResponse(BaseModel):
    ingested: int
