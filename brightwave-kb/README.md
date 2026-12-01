# Brightwave Support KB (synthetic)

Fictional SaaS company **Brightwave** (team collaboration software) with four tiers: Free, Pro, Business, Enterprise. Everything here is made up. It is the knowledge base and mock data for the support agent backend.

## Contents

| Path                         | What it is                                                                                                                                                        |
| ---------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `policies/`                  | 13 policy docs: plans, billing, refunds, cancellation, upgrades, security, privacy, SLA and escalation, API limits, seats, Enterprise contracts, SSO, agent scope |
| `guides/`                    | 4 tier-specific guides (free, pro, business, enterprise), for the "pull tier-specific docs" tool                                                                  |
| `data/customers.json`        | 13 mock customers covering the main edge cases                                                                                                                    |
| `data/eval_questions.json`   | 26 test questions and 2 multi-turn scenarios, each with the expected route and facts                                                                              |
| `scripts/chunker.py`         | Splits each doc into one chunk per `##` section (stdlib only)                                                                                                     |
| `scripts/load_to_backend.py` | Chunks the KB and loads it through `POST /api/documents` (stdlib only)                                                                                            |

## How it fits the backend

| Piece             | How it works today                                                                                                                 |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| Qdrant connection | `AsyncQdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)` in `app/rag/qdrant.py`, read from `backend/.env`                       |
| Collection        | Created by the app on first start (`QDRANT_COLLECTION`, cosine distance). **Start the server once before loading.**                |
| Embeddings        | Local FastEmbed, `BAAI/bge-small-en-v1.5` (384 dimensions). No embeddings API key. The model (about 70 MB) downloads on first use. |
| Adding documents  | Only `POST /api/documents` with `{id, content, metadata}`. Re-posting an id replaces it.                                           |
| Retrieval         | Each chat message fetches the top `RETRIEVAL_TOP_K` (default 4) closest documents and adds them to the message sent to Claude.     |
| Tests             | Use an in-memory Qdrant and never touch the cloud cluster.                                                                         |

## Load the knowledge base

```bash
# 1. start the backend once so the collection exists (it needs QDRANT_URL and QDRANT_API_KEY in backend/.env)
# 2. load the KB
python scripts/load_to_backend.py --dry-run                       # preview, no network
python scripts/load_to_backend.py --backend http://localhost:8000
```

This posts 80 documents from 17 files. Re-running is safe, because ids are deterministic and an existing id is replaced. After loading, the cluster should show a populated `QDRANT_COLLECTION`.

Each document is sent as:

```json
{
  "id": "34eff473-2a84-5e90-b99d-36c825ee19ae",
  "content": "Business Plan Admin Guide > Admin setup checklist\nBusiness admins should enable SSO first...",
  "metadata": {
    "doc_id": "guide-business",
    "title": "...",
    "section": "Admin setup checklist",
    "category": "guide",
    "tiers": ["business"],
    "version": "1.6",
    "last_updated": "2026-07-14",
    "source_path": "guides/guide-business.md",
    "chunk_index": 0
  }
}
```

## Chunking design

- One chunk per `##` section, about 45 words on average. Each section is a single self-contained policy rule, so a retrieved chunk can be cited without extra context.
- `content` starts with `Doc title > Section`, so the embedding and the LLM both see where the rule comes from. This helps short chunks like "Removing seats" match queries.
- Use `doc_id > section` from the metadata as the citation shown in the UI.
- The backend does not split documents itself, so chunking happens here, before loading.
- Trade-off: small chunks give precise citations but can miss context that spans sections. With top-4 retrieval this is usually fine for policy rules. If it isn't, raise `RETRIEVAL_TOP_K` or add neighbouring chunks.

## Not built yet (recommended backend work)

- **Tier-aware retrieval.** Every chunk has `metadata.tiers`. Apply a hard Qdrant filter on `tiers` only to the tier guides (`category == "guide"`), using the tier from `get_subscription`. Search the policies without that filter, so a Pro user asking "does Business have SSO?" still gets the answer. Pass each chunk's `tiers` to the LLM so it can say when something isn't on the user's plan. Add a keyword payload index on `tiers` and `category`.
- **Confidence gate.** Retrieval currently returns the top results with no minimum score. Add a threshold or an LLM check ("do these chunks answer the question?") and escalate when it fails. Tune it on `eval_questions.json`: Q24 (HIPAA, not in the KB), Q22 (competitor) and Q25 (roadmap) should not produce a confident answer.
- **Listing and deleting documents.** Neither exists yet, so remove an outdated chunk by overwriting it or deleting it in the Qdrant dashboard.
- **Chunking inside the backend**, if you want to upload whole documents instead of pre-split sections.

## Suggested mock tools

All dates are relative to `mock_now = 2026-12-01`, so keep the clock fixed in the mock layer.

| Tool                                                           | Behaviour                                                                                                                                                                                     |
| -------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `verify_identity(email, phone_last4)`                          | Both must match a record. Two failures should stop the agent and escalate without saying which field was wrong.                                                                               |
| `get_subscription(customer_id)`                                | Returns tier, status, seats, billing interval, period end, recent charges                                                                                                                     |
| `get_contract_status(customer_id)`                             | Contract record for Enterprise, `null` otherwise                                                                                                                                              |
| `get_tier_guide(tier, topic)`                                  | Retrieves from the guides (`metadata.category == "guide"`) for that tier                                                                                                                      |
| `execute_action(customer_id, action, params, idempotency_key)` | `issue_refund`, `cancel_subscription`, `reset_2fa`, `resend_invoice`, `change_plan`. Enforce policy in code as well as in the prompt: refunds above $250 and Enterprise refunds are rejected. |

Add a failure switch (e.g. an env var or `?fail=timeout&times=2`) to demo retry, fallback and no double refunds (scenario S02).

## Edge cases built into the customers

- `C-1009` Lina: in the refund window, but $600 is over the $250 limit, so escalate.
- `C-1011` Jonas: in the refund window and $120, so the agent refunds directly.
- `C-1012` Nadia: duplicate charge, billing error refunded in full.
- `C-1005` Sofia: renewal is 10 days away, so auto-renew can still be turned off.
- `C-1006` Hiro: Enterprise contract expired and the grace period has ended, so the workspace is read-only.
- `C-1013` Jordan: a member, who is not allowed to cancel.
- `C-1004` Daniel: active Enterprise, with no early termination allowed and a non-renewal deadline of 2027-07-02.

Email addresses use `@brightwave.example` and `@*.example` placeholders. Replace them if you want.
