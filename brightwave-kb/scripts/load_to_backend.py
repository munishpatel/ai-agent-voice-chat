"""Chunk the knowledge base and load it through the backend's POST /api/documents.

The backend owns embeddings (FastEmbed) and the Qdrant collection, so this script
only chunks and posts. Ids are deterministic and re-posting an id replaces it,
so the script is safe to re-run.

  python scripts/load_to_backend.py --dry-run
  python scripts/load_to_backend.py                       # http://localhost:8000
  python scripts/load_to_backend.py --backend https://my-api.example.com --batch-size 10

The API expects {"documents": [{id, content, metadata}, ...]}.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

from chunker import chunk_all

ROOT = Path(__file__).resolve().parent.parent


def to_document(chunk: dict) -> dict:
    meta = {k: v for k, v in chunk["payload"].items() if k != "text"}
    # content = "<Doc title> > <Section>\n<text>": embedded as-is and shown to the LLM as context
    return {"id": chunk["id"], "content": chunk["embed_text"], "metadata": meta}


def post_batch(url: str, docs: list[dict]) -> None:
    body = json.dumps({"documents": docs}).encode()
    req = urllib.request.Request(url, data=body, headers={
                                 "Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:
        resp.read()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="http://localhost:8000")
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    docs = [to_document(c) for c in chunk_all(ROOT)]
    print(
        f"{len(docs)} documents from {len({d['metadata']['doc_id'] for d in docs})} source files")
    if args.dry_run:
        print(json.dumps({"documents": docs[:1]}, indent=2))
        return 0

    url = args.backend.rstrip("/") + "/api/documents"
    failed = 0
    for i in range(0, len(docs), args.batch_size):
        batch = docs[i:i + args.batch_size]
        try:
            post_batch(url, batch)
            print(f"  loaded {i + len(batch)}/{len(docs)}")
        except urllib.error.HTTPError as e:
            failed += len(batch)
            print(
                f"FAILED batch starting at {i}: HTTP {e.code} {e.read().decode()[:400]}", file=sys.stderr)
        except (urllib.error.URLError, TimeoutError) as e:
            failed += len(batch)
            print(f"FAILED batch starting at {i}: {e}", file=sys.stderr)
    print(f"Done. {len(docs) - failed} loaded, {failed} failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
