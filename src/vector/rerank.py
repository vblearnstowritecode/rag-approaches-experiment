from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import chromadb

from src.vector.embed import st_embed
from src.common.text import simple_tokenize


@dataclass
class Candidate:
    id: str
    text: str


def _vector_candidates(
    query_text: str,
    *,
    client: Optional[chromadb.api.client.Client],
    collection_name: str,
    persist_path: str,
    n: int,
    embed: Optional[Callable[[List[str]], List[List[float]]]] = None,
) -> List[Candidate]:
    embed_fn = st_embed if embed is None else embed
    if client is None:
        client = chromadb.PersistentClient(path=persist_path)
    collection = client.get_collection(collection_name)
    qv = embed_fn([query_text])[0]
    res = collection.query(query_embeddings=[qv], n_results=n)  # default include returns ids+documents+distances
    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    out: List[Candidate] = []
    for i, _id in enumerate(ids):
        txt = docs[i] if i < len(docs) else ""
        out.append(Candidate(id=_id, text=txt))
    return out


def _bm25_candidates(input_dir: str, query_text: str, n: int) -> List[Candidate]:
    from pathlib import Path
    from rank_bm25 import BM25Okapi

    docs: List[Tuple[str, str, List[str]]] = []  # (id, text, tokens)
    for p in sorted(Path(input_dir).rglob("*.txt")):
        text = p.read_text(encoding="utf-8")
        toks = simple_tokenize(text)
        docs.append((p.name, text, toks))

    if not docs:
        return []

    corpus_tokens = [toks for (_, _, toks) in docs]
    bm25 = BM25Okapi(corpus_tokens)
    q_tokens = simple_tokenize(query_text)
    scores = bm25.get_scores(q_tokens)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
    out: List[Candidate] = []
    for i in ranked:
        doc_id, text, _ = docs[i]
        out.append(Candidate(id=doc_id, text=text))
    return out


def _dedupe_candidates(cands: Sequence[Candidate]) -> List[Candidate]:
    seen = set()
    out: List[Candidate] = []
    for c in cands:
        if c.id in seen:
            continue
        seen.add(c.id)
        out.append(c)
    return out


def _cross_scores(
    query_text: str,
    docs: Sequence[str],
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> List[float]:
    # Lazy import to keep tests light
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_name)
    pairs = [(query_text, d) for d in docs]
    scores = model.predict(pairs)
    return [float(s) for s in scores]


def rerank_with_cross_encoder(
    query_text: str,
    candidates: Sequence[Candidate],
    *,
    scorer: Optional[Callable[[str, Sequence[str]], Sequence[float]]] = None,
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    k: int = 5,
) -> List[Dict]:
    if not candidates:
        return []
    docs = [c.text for c in candidates]
    score_fn = scorer if scorer is not None else (lambda q, ds: _cross_scores(q, ds, model_name=model_name))
    scores = score_fn(query_text, docs)
    ranked = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)[:k]
    out: List[Dict] = []
    for i in ranked:
        c = candidates[i]
        out.append({
            "id": c.id,
            "score": float(scores[i]),
            "snippet": c.text[:160].replace("\n", " ")
        })
    return out


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Cross-encoder re-rank of candidates (vector/BM25/both)")
    parser.add_argument("query", help="Query text")
    parser.add_argument("--source", choices=["vector", "bm25", "both"], default="vector", help="Candidate source")
    parser.add_argument("--k", type=int, default=5, help="Top-k results to show")
    parser.add_argument("--n-candidates", type=int, default=50, help="Candidates to fetch before re-ranking")
    # Vector/Chroma opts
    parser.add_argument("--persist", default="data/chroma", help="Chroma persistence directory")
    parser.add_argument("--name", default="docs", help="Chroma collection name")
    # BM25 opts
    parser.add_argument("--bm25-input", default="data/raw", help="Directory of .txt files for BM25 candidates")
    # Model
    parser.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L-6-v2", help="Sentence-Transformers cross-encoder model id")
    args = parser.parse_args()

    cands: List[Candidate] = []
    if args.source in ("vector", "both"):
        cands.extend(
            _vector_candidates(
                args.query,
                client=None,
                collection_name=args.name,
                persist_path=args.persist,
                n=args.n_candidates,
            )
        )
    if args.source in ("bm25", "both"):
        cands.extend(_bm25_candidates(args.bm25_input, args.query, args.n_candidates))

    cands = _dedupe_candidates(cands)
    results = rerank_with_cross_encoder(args.query, cands, model_name=args.model, k=args.k)
    for i, r in enumerate(results, 1):
        print(f"{i}. {r['id']}\t(score={r['score']:.3f})\t{r['snippet']}")


if __name__ == "__main__":
    main()
