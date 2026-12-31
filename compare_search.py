"""Compare ways to search the playbook on the retrieval eval questions."""

import re
from collections import Counter

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from eval_retrieval import QUESTIONS
from playbook_index import EMBEDDING_MODEL
from search import CHUNKS, EMBEDDINGS, MODEL, QUERY_PREFIX, TOP_K

MINILM = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANK_TOP = 20

TEXTS = [f"{chunk['heading']}\n{chunk['text']}" for chunk in CHUNKS]
QUERIES = [question for question, _ in QUESTIONS]


def ranks(scores: np.ndarray) -> np.ndarray:
    """Rank of every section for every question, 0 is best."""
    return np.argsort(np.argsort(-scores, axis=1), axis=1)


def words(text: str) -> list[str]:
    """Lowercase words and numbers."""
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25_scores(k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """Keyword score of every section for every question."""
    counts = [Counter(words(text)) for text in TEXTS]
    length = np.array([count.total() for count in counts])
    scores = np.zeros((len(QUERIES), len(TEXTS)))

    for row, query in enumerate(QUERIES):
        for word in set(words(query)):
            # Rare words - count more than common ones
            frequency = np.array([count[word] for count in counts])
            found = (frequency > 0).sum()
            rarity = np.log(1 + (len(TEXTS) - found + 0.5) / (found + 0.5))

            # Long sections - count less per match
            size = k1 * (1 - b + b * length / length.mean())
            scores[row] += rarity * frequency * (k1 + 1) / (frequency + size)
    return scores


def rerank_scores(first_scores: np.ndarray) -> np.ndarray:
    """Second model's scores for each question's top 20 sections."""
    reranker = CrossEncoder(RERANKER)
    scores = np.full(first_scores.shape, -np.inf)
    for row, query in enumerate(QUERIES):
        top = np.argsort(-first_scores[row])[:RERANK_TOP]
        scores[row, top] = reranker.predict([(query, TEXTS[i]) for i in top])
    return scores


def report(name: str, scores: np.ndarray) -> None:
    """Print how often the right rule is in the top 5 and ranked first."""
    rule_ids = [chunk["heading"].split()[0] for chunk in CHUNKS]
    right = [rule_ids.index(rule) for _, rule in QUESTIONS]
    rank = ranks(scores)[np.arange(len(right)), right]
    print(f"{name:<26} top {TOP_K}: {(rank < TOP_K).sum()}   first: {(rank == 0).sum()}")


if __name__ == "__main__":
    # MiniLM - cosine similarity of every question and section
    minilm = SentenceTransformer(MINILM)
    minilm_scores = (
        minilm.encode(QUERIES, normalize_embeddings=True)
        @ minilm.encode(TEXTS, normalize_embeddings=True).T
    )

    # Combined - add up 1 / (60 + rank) from both searches
    combined = 1 / (60 + ranks(minilm_scores)) + 1 / (60 + ranks(bm25_scores()))

    # Current search - the saved index
    queries = [QUERY_PREFIX + query for query in QUERIES]
    current_scores = MODEL.encode(queries, normalize_embeddings=True) @ EMBEDDINGS.T

    print(f"{len(QUESTIONS)} questions")
    report("MiniLM", minilm_scores)
    report("MiniLM + BM25", combined)
    report("MiniLM + reranking", rerank_scores(minilm_scores))
    report(f"{EMBEDDING_MODEL.split('/')[1]} (used)", current_scores)
