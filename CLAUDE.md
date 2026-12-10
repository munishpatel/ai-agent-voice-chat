# Project: Brightwave Customer Support AI Agent (take-home assessment)

## Stack

- frontend/: Vite + React 19 + TypeScript (strict) + Tailwind CSS 4. Lint: oxlint.
- backend/: Python 3.12+ (3.13 locally), managed with uv. FastAPI (async), LangGraph,
  langchain-anthropic (claude-haiku-5-5), qdrant-client[fastembed] (local embeddings,
  BAAI/bge-small-en-v1.5, 384 dims, cosine), Langfuse, ElevenLabs (STT scribe_v2_realtime, TTS).
  Lint/format: ruff.
- brightwave-kb/: synthetic knowledge base (policies/, guides/), data/customers.json,
  data/eval_questions.json, scripts/ (chunker.py, load_to_backend.py).

## Commands

- Backend (from backend/): `uv run uvicorn app.main:create_app --factory --reload`,
  `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .`, `uv add <pkg>`.
- Frontend (from frontend/): `npm run dev`, `npx tsc -b`, `npx oxlint`.

## Layout and conventions

- backend/app/{api/routes, agent, rag, tools, voice, observability, core, schemas}.
  Respect the existing seams: rag/base.py (VectorStore protocol) and agent/base.py
  (Orchestrator protocol). Extend them; never bypass them.
- A conversation is identified by `conversation_id`, which is also the LangGraph thread_id.
  Conversation history and per-conversation facts (verified_customer_id, tier, failed
  verification attempts) live in the LangGraph state and checkpointer (InMemorySaver).
- Do ONE feature per task. No extra features, refactors or dependencies that weren't asked for.
- Read the existing code before writing; extend it, don't duplicate modules.
- Secrets only via backend/.env (pydantic-settings). A setting is only for values that
  differ per environment or that get tuned (secrets, service URLs, a few knobs); fixed
  values are constants next to the code that uses them. Every setting goes in
  backend/.env.example with a comment. Never log secrets. Never commit .env files.
- Backend: async everywhere, type hints, pydantic models for every request, response and
  event payload.
- Frontend: strict TS, no `any`, Tailwind only, logic in hooks, small components,
  VITE_API_BASE_URL for the backend URL. Reuse the existing ChatInput and Sidebar.
- Tests: pytest with external APIs mocked. Tests never call paid APIs and never touch the
  cloud Qdrant (use the in-memory Qdrant and fake LLM fixtures in tests/conftest.py).
- Finish every task by running pytest, ruff (check and format --check), tsc -b and
  oxlint, then list changed files and how I can verify it by hand.
- Check the docs of the installed version before using a library API (LangGraph,
  langchain-anthropic, Langfuse, ElevenLabs, qdrant-client change often).

## Domain facts

- Tiers: free, pro, business, enterprise. Mock "now" is 2026-12-01.
- Identity verification = email AND phone_last4 both match a record in customers.json.
  Two failed attempts: stop and escalate, never reveal which field was wrong.
- Agent refund limit: $250. Enterprise refunds are never done by the agent.
- Only the Owner or a Billing Admin may cancel or refund.
- The agent answers only from retrieved policies. If it has no grounded answer it says so
  and offers a human handoff. It never guesses prices, dates or limits.

## SSE event protocol (POST /api/chat/stream; each event is `event: <type>` + JSON `data:`)

conversation {conversation_id} | step {id, name, status: running|done|error, detail?} |
tool_start {id, name, args} | tool_end {id, name, ok, summary, duration_ms} |
citation {doc_id, section, score} | token {text} | escalation {reason, summary, eta} |
metrics {...} | trace {...} | error {code, message, retryable} | done {message_id}
POST /api/chat (non-streaming) stays as is: {message, conversation_id?} ->
{conversation_id, reply, sources, steps}.

## Voice WebSocket protocol (/ws/voice)

Client -> server: JSON {type:"start", conversation_id} | {type:"interrupt"} | {type:"stop"};
binary frames = mic audio, PCM16 mono 16 kHz.
Server -> client: JSON {type:"ready"} | {type:"transcript_partial", text} |
{type:"transcript_final", text} | {type:"audio_start", sample_rate} | {type:"audio_end"} |
{type:"interrupted"} | plus every SSE event above as JSON with the same fields and
`type` set to the event name; binary frames = TTS audio, PCM16 mono.
