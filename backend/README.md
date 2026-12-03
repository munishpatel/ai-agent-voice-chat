# Support System API

FastAPI backend for the Customer Support AI Agent.

- **RAG:** [Qdrant Cloud](https://github.com/qdrant/qdrant-client), with local FastEmbed embeddings
- **Agent:** [LangGraph](https://github.com/langchain-ai/langgraph) graph (`retrieve -> generate`) calling Claude through LangChain's `ChatAnthropic`

## Run

```bash
uv sync
cp .env.example .env   # set ANTHROPIC_API_KEY, QDRANT_URL and QDRANT_API_KEY
uv run uvicorn app.main:create_app --factory --reload   # http://localhost:8000/docs
```

On startup the app creates the `QDRANT_COLLECTION` collection and its payload indexes in
your cluster if they don't exist. To inspect the collection without changing anything, run
`uv run python scripts/check_qdrant.py`. The first request that embeds text downloads the FastEmbed model
(~70 MB) once.

Add knowledge-base articles, then chat:

```bash
curl -X POST localhost:8000/api/documents -H 'content-type: application/json' \
  -d '{"documents": [{"id": "refunds", "content": "Refunds are issued within 5 business days."}]}'

curl -X POST localhost:8000/api/chat -H 'content-type: application/json' \
  -d '{"message": "How long do refunds take?"}'
```

Pass the returned `conversation_id` on later messages to continue the conversation.

## Test & lint

```bash
uv run pytest        # uses an in-memory Qdrant and a fake LLM; no keys needed
uv run ruff check . && uv run ruff format .
```

## Layout

| Path | Purpose |
| --- | --- |
| `app/main.py` | App factory: CORS, error handling, wires Qdrant + Claude into the agent |
| `app/core/config.py` | Settings, loaded from `.env` |
| `app/api/` | Routes: `/api/health`, `/api/chat`, `/api/documents` |
| `app/rag/` | `VectorStore` interface and `QdrantVectorStore` |
| `app/agent/` | `Orchestrator` interface, LangGraph graph, `ChatAnthropic` setup (`llm.py`), prompts |
| `app/schemas/` | Request/response models |

## Notes

- Conversation history is kept in LangGraph's `InMemorySaver`, so it resets when the
  server restarts. Swap in a persistent checkpointer (e.g. Postgres) for production.
- Each chat response includes `steps`, a per-node trace (retrieved document IDs, model,
  token usage) for the Observability page.
