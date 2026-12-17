"""Milestone 1: chunk the policies, embed them, index them, and search.

Source IDs (the file names) survive chunking, vector storage, and search.
Run from the project root:  uv run python -m src.retrieval
"""

import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

load_dotenv()

KB_DIR = Path("data/knowledge_base")
EVAL_FILE = Path("data/evaluation/cases.json")
COLLECTION = "policies"

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_REVISION = os.getenv("EMBEDDING_REVISION") or None
TOP_K = int(os.getenv("TOP_K", "3"))
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.30"))

Embedder = Callable[[list[str]], list[list[float]]]


@dataclass(frozen=True)
class Chunk:
    doc_id: str      # stable source ID = file name without .md
    title: str       # first heading of the file
    position: int    # chunk number inside the document (0, 1, 2, ...)
    text: str        # the paragraph text


def load_chunks(kb_dir: Path = KB_DIR) -> list[Chunk]:
    """One chunk per paragraph; the heading is kept as the title, not as a chunk."""
    chunks = []
    for path in sorted(kb_dir.glob("*.md")):
        paragraphs = [
            re.sub(r"\s+", " ", block).strip()
            for block in path.read_text(encoding="utf-8").split("\n\n")
            if block.strip()
        ]
        title = paragraphs[0].lstrip("# ").strip()
        for position, text in enumerate(paragraphs[1:]):
            chunks.append(Chunk(path.stem, title, position, text))
    return chunks


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_REVISION)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Real dense embeddings, normalized so that cosine score = dot product."""
    vectors = _model().encode(texts, normalize_embeddings=True)
    return [vector.tolist() for vector in vectors]


def build_index(chunks: list[Chunk], embed: Embedder = embed_texts) -> QdrantClient:
    """Store every chunk with its metadata in a local, in-memory Qdrant index."""
    vectors = embed([chunk.text for chunk in chunks])
    client = QdrantClient(":memory:")
    client.create_collection(
        COLLECTION,
        vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
    )
    client.upsert(
        COLLECTION,
        points=[
            PointStruct(
                id=index,
                vector=vector,
                payload={
                    "doc_id": chunk.doc_id,
                    "title": chunk.title,
                    "position": chunk.position,
                    "text": chunk.text,
                },
            )
            for index, (chunk, vector) in enumerate(zip(chunks, vectors))
        ],
    )
    return client


def search(client: QdrantClient, question: str, top_k: int = TOP_K,
           embed: Embedder = embed_texts) -> list[dict]:
    """Top-k chunks with scores, best first. No threshold is applied here."""
    response = client.query_points(
        COLLECTION, query=embed([question])[0], limit=top_k, with_payload=True
    )
    return [{**point.payload, "score": round(point.score, 3)} for point in response.points]


def retrieve(client: QdrantClient, question: str, top_k: int = TOP_K,
             min_score: float = MIN_SCORE, embed: Embedder = embed_texts) -> dict:
    """Search, then decide: weak best match means abstain (no evidence returned)."""
    hits = search(client, question, top_k, embed)
    answerable = bool(hits) and hits[0]["score"] >= min_score
    return {"answerable": answerable, "evidence": hits if answerable else [], "hits": hits}


def main() -> None:
    chunks = load_chunks()
    print(f"{len(chunks)} chunks from {len({c.doc_id for c in chunks})} documents")
    print(f"embedding model: {EMBEDDING_MODEL} | top_k={TOP_K} | min_score={MIN_SCORE}")
    for chunk in chunks[:3]:
        print(f"  [{chunk.doc_id}] #{chunk.position} ({chunk.title}): {chunk.text[:70]}...")

    client = build_index(chunks)
    cases = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    print(f"\n{'case':<28}{'abstain?':<10}{'top-1 source':<18}{'score':<8}expected found")
    for case in cases:
        hits = search(client, case["question"])
        top = hits[0]
        found = top["doc_id"] in case["expected_sources"] if case["expected_sources"] else "-"
        print(f"{case['id']:<28}{case['should_abstain']!s:<10}{top['doc_id']:<18}"
              f"{top['score']:<8}{found}")


if __name__ == "__main__":
    main()
