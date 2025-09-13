from __future__ import annotations

import math
from typing import Iterable, List


def _hash_token(token: str, dim: int) -> int:
    # Stable hash to index in [0, dim)
    return (hash(token) % dim + dim) % dim


def hash_embed(texts: Iterable[str], dim: int = 128) -> List[List[float]]:
    """
    Deterministic, fast bag-of-words hashing embedder for tests and examples.
    - Lowercases and splits on whitespace.
    - Buckets token counts into a fixed-size vector.
    - L2-normalizes vectors to make cosine distances meaningful.
    """
    out: List[List[float]] = []
    for t in texts:
        vec = [0.0] * dim
        for tok in str(t).lower().split():
            idx = _hash_token(tok, dim)
            vec[idx] += 1.0
        # L2 normalize
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        out.append([v / norm for v in vec])
    return out


def st_embed(texts: Iterable[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> List[List[float]]:
    """
    Sentence-Transformers embedder wrapper. Downloads the model if needed.
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    vecs = model.encode(list(texts), normalize_embeddings=True).tolist()
    return vecs

