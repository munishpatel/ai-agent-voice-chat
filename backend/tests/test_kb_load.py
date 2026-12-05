import importlib
import io
import sys
import urllib.request
from pathlib import Path
from types import ModuleType

import pytest
from fastapi.testclient import TestClient

from app.rag.qdrant import _point_id

KB_DIR = Path(__file__).resolve().parents[2] / "brightwave-kb"


@pytest.fixture
def loader(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The real KB loader script, with its HTTP requests sent to the test app."""

    def urlopen(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        response = client.post(
            request.full_url, content=request.data, headers=dict(request.header_items())
        )
        assert response.status_code == 201, response.text
        return io.BytesIO(response.content)

    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.syspath_prepend(KB_DIR / "scripts")
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return importlib.import_module("load_to_backend")


def test_loader_loads_the_whole_kb(
    client: TestClient, loader: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    documents = [loader.to_document(chunk) for chunk in loader.chunk_all(KB_DIR)]
    monkeypatch.setattr(sys, "argv", ["load_to_backend.py"])

    assert loader.main() == 0

    vector_store = client.app.state.vector_store
    assert documents
    assert client.portal.call(vector_store.status).points_count == len(documents)

    expected = next(
        document
        for document in documents
        if document["metadata"]["doc_id"] == "guide-business"
        and document["metadata"]["chunk_index"] == 0
    )
    [point] = client.portal.call(
        vector_store._client.retrieve,
        client.app.state.settings.qdrant_collection,
        [_point_id(expected["id"])],
    )
    assert point.payload == expected
    assert point.payload["metadata"]["tiers"] == ["business"]
