"""Playbook search: cosine similarity over the saved index."""

import json

import numpy as np
from sentence_transformers import SentenceTransformer

from playbook_index import EMBEDDING_MODEL, INDEX_DIR

TOP_K = 5

# Query prefix - bge models expect it on questions, not on documents
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

if not (INDEX_DIR / "embeddings.npy").exists():
    raise FileNotFoundError("Playbook index is missing. Run: python playbook_index.py")

EMBEDDINGS = np.load(INDEX_DIR / "embeddings.npy")
CHUNKS = json.loads((INDEX_DIR / "chunks.json").read_text())
MODEL = SentenceTransformer(EMBEDDING_MODEL)


def search_playbook(query: str) -> list[dict[str, str]]:
    """The five playbook sections closest to the query, best first."""
    if not query.strip():
        raise ValueError("query is empty")

    # Cosine similarity - dot product, since every vector has length 1
    query_vector = MODEL.encode(QUERY_PREFIX + query, normalize_embeddings=True)
    similarity = EMBEDDINGS @ query_vector

    # Top 5 - highest similarity first
    best = np.argsort(similarity)[::-1][:TOP_K]
    return [CHUNKS[i] for i in best]
