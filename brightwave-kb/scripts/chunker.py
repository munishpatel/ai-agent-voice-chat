"""Heading-aware markdown chunker (stdlib only).

Strategy: one chunk per `## Section`. Each chunk is prefixed with
"<Doc title> > <Section>" so the embedding carries its context. Sections longer
than MAX_WORDS are split on paragraph boundaries with a one-paragraph overlap.
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path

MAX_WORDS = 220
NAMESPACE = uuid.UUID("6f1c2f0e-0b57-4f7e-9d7b-2f6a3c1d8a11")  # stable ids => idempotent upserts


def parse_frontmatter(raw: str) -> tuple[dict, str]:
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, re.S)
    if not m:
        return {}, raw
    meta: dict = {}
    for line in m.group(1).splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        key, val = key.strip(), val.strip()
        if val.startswith("[") and val.endswith("]"):
            meta[key] = [v.strip() for v in val[1:-1].split(",") if v.strip()]
        else:
            meta[key] = val
    return meta, m.group(2)


def _split_long(text: str) -> list[str]:
    if len(text.split()) <= MAX_WORDS:
        return [text]
    paras = [p for p in text.split("\n\n") if p.strip()]
    out, cur = [], []
    for p in paras:
        if cur and len(" ".join(cur + [p]).split()) > MAX_WORDS:
            out.append("\n\n".join(cur))
            cur = [cur[-1], p]  # one-paragraph overlap
        else:
            cur.append(p)
    if cur:
        out.append("\n\n".join(cur))
    return out


def chunk_file(path: Path, root: Path) -> list[dict]:
    meta, body = parse_frontmatter(path.read_text(encoding="utf-8"))
    title = meta.get("title", path.stem)
    sections = re.split(r"^## ", body, flags=re.M)
    chunks: list[dict] = []
    for sec in sections[1:]:  # sections[0] is the H1 preamble
        heading, _, text = sec.partition("\n")
        heading, text = heading.strip(), text.strip()
        for i, piece in enumerate(_split_long(text)):
            idx = len(chunks)
            chunks.append({
                "id": str(uuid.uuid5(NAMESPACE, f"{meta.get('doc_id', path.stem)}:{heading}:{i}")),
                "embed_text": f"{title} > {heading}\n{piece}",
                "payload": {
                    "doc_id": meta.get("doc_id", path.stem),
                    "title": title,
                    "section": heading,
                    "category": meta.get("category", ""),
                    "tiers": meta.get("tiers", []),
                    "version": meta.get("version", ""),
                    "last_updated": meta.get("last_updated", ""),
                    "source_path": str(path.relative_to(root)),
                    "chunk_index": idx,
                    "text": piece,
                },
            })
    return chunks


def chunk_all(root: Path) -> list[dict]:
    files = sorted(list((root / "policies").glob("*.md")) + list((root / "guides").glob("*.md")))
    return [c for f in files for c in chunk_file(f, root)]


if __name__ == "__main__":
    import sys
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    chunks = chunk_all(root)
    words = [len(c["payload"]["text"].split()) for c in chunks]
    print(f"{len(chunks)} chunks | words min/avg/max = {min(words)}/{sum(words)//len(words)}/{max(words)}")
