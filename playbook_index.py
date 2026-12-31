"""Split the playbook into chunks, embed them, and save the index."""

import json
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

PLAYBOOK_DIR = Path(__file__).parent / "playbook"
INDEX_DIR = Path(__file__).parent / "index"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


def chunk_file(path: Path) -> list[dict[str, str]]:
    """One chunk per ## section, with its file name and heading."""
    # Split - each part after the first starts with a heading line
    sections = re.split(r"^## ", path.read_text(), flags=re.MULTILINE)[1:]
    if not sections:
        raise ValueError(f"No ## sections in {path.name}")

    chunks = []
    for section in sections:
        heading, text = section.split("\n", 1)
        chunks.append({"file": path.name, "heading": heading, "text": text.strip()})
    return chunks


def build_index() -> None:
    """Embed every chunk and save the index to disk."""
    paths = sorted(PLAYBOOK_DIR.glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"No playbook files in {PLAYBOOK_DIR}")
    chunks = [chunk for path in paths for chunk in chunk_file(path)]

    # Embed - heading and text together, scaled to length 1
    texts = [f"{chunk['heading']}\n{chunk['text']}" for chunk in chunks]
    embeddings = SentenceTransformer(EMBEDDING_MODEL).encode(
        texts, normalize_embeddings=True
    )

    # Save - row i of the embeddings matches chunk i
    INDEX_DIR.mkdir(exist_ok=True)
    np.save(INDEX_DIR / "embeddings.npy", embeddings)
    (INDEX_DIR / "chunks.json").write_text(json.dumps(chunks, indent=2))
    print(f"Indexed {len(chunks)} sections from {len(paths)} files")


if __name__ == "__main__":
    build_index()
