from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import chromadb

from src.vector.embed import st_embed
from src.common.text import simple_tokenize
from rank_bm25 import BM25Okapi


def query_chroma(
    query_text: str,
    *,
    k: int = 5,
    client: Optional[chromadb.api.client.Client] = None,
    collection_name: str = "docs",
    embed: Optional[Callable[[List[str]], List[List[float]]]] = None,
    persist_path: str = "data/chroma",
) -> List[Dict]:
    embed_fn = embed or st_embed
    if client is None:
        client = chromadb.PersistentClient(path=persist_path)

    collection = client.get_collection(collection_name)
    qv = embed_fn([query_text])[0]
    res = collection.query(query_embeddings=[qv], n_results=k)

    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    dists = res.get("distances", [[]])[0]

    results: List[Dict] = []
    for i, _id in enumerate(ids):
        dist = float(dists[i]) if i < len(dists) else None
        score = (1.0 - dist) if dist is not None else None
        full_doc = docs[i] if i < len(docs) else ""
        snippet = full_doc[:160].replace("\n", " ")
        results.append({"id": _id, "score": score, "snippet": snippet, "_doc": full_doc})

    return results


def _vector_rank(
    query_text: str,
    *,
    client: Optional[chromadb.api.client.Client],
    collection_name: str,
    embed: Optional[Callable[[List[str]], List[List[float]]]],
    persist_path: str,
    n: int,
) -> List[Dict]:
    embed_fn = embed or st_embed
    if client is None:
        client = chromadb.PersistentClient(path=persist_path)

    collection = client.get_collection(collection_name)
    qv = embed_fn([query_text])[0]
    res = collection.query(query_embeddings=[qv], n_results=n, include=["documents", "metadatas", "distances", "embeddings"])

    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    dists = res.get("distances", [[]])[0]

    out: List[Dict] = []
    for i, _id in enumerate(ids):
        dist = float(dists[i]) if i < len(dists) else None
        score = (1.0 - dist) if dist is not None else None
        full_doc = docs[i] if i < len(docs) else ""
        out.append({"id": _id, "score": score, "_doc": full_doc})
    return out


def _bm25_rank_all(input_dir: str, query_text: str, top_n: int) -> List[Dict]:
    # Simple BM25 over raw files; mirrors src.bm25 implementation
    from pathlib import Path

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
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_n]

    results: List[Dict] = []
    for i in ranked:
        doc_id, text, _ = docs[i]
        results.append({
            "id": doc_id,
            "score": float(scores[i]),
            "_doc": text,
        })
    return results


def _rrf_fuse(vec: List[Dict], bm25: List[Dict], rrf_k: int = 60) -> List[Dict]:
    # Build rank maps (1-based ranks)
    v_rank = {r["id"]: i + 1 for i, r in enumerate(vec)}
    b_rank = {r["id"]: i + 1 for i, r in enumerate(bm25)}

    # Collect union of IDs
    ids = list({*v_rank.keys(), *b_rank.keys()})

    # Build doc text map from available sources
    text_map: Dict[str, str] = {}
    for r in vec:
        if r.get("_doc"):
            text_map[r["id"]] = r["_doc"]
    for r in bm25:
        if r.get("_doc") and r["id"] not in text_map:
            text_map[r["id"]] = r["_doc"]

    fused: List[Dict] = []
    for _id in ids:
        score = 0.0
        if _id in v_rank:
            score += 1.0 / (rrf_k + v_rank[_id])
        if _id in b_rank:
            score += 1.0 / (rrf_k + b_rank[_id])
        fused.append({"id": _id, "score": score, "_doc": text_map.get(_id, "")})

    fused.sort(key=lambda r: r["score"], reverse=True)
    return fused


def _apply_lexical_boost(results: List[Dict], query_text: str, lexical_boost: float, bm25_weight: float) -> List[Dict]:
    if lexical_boost <= 0:
        # Possibly BM25-only rerank
        if bm25_weight <= 0:
            # Ensure sorted by vector score descending (None treated lowest)
            return sorted(results, key=lambda r: (r["score"] is not None, r["score"]), reverse=True)

    q_tokens = set(simple_tokenize(query_text))
    boosted: List[Dict] = []
    for r in results:
        doc_tokens = set(simple_tokenize(r.get("_doc", "")))
        overlap = 0.0
        if q_tokens:
            overlap = len(q_tokens & doc_tokens) / len(q_tokens)
        base = float(r["score"]) if r.get("score") is not None else 0.0
        final = base + lexical_boost * overlap
        new_r = {k: v for k, v in r.items() if k != "_doc"}
        new_r["score"] = final
        boosted.append(new_r)
    # Defer sorting until BM25 step, which also sorts
    return boosted


def _apply_bm25_rerank(results: List[Dict], query_text: str, bm25_weight: float) -> List[Dict]:
    if bm25_weight <= 0:
        return sorted(results, key=lambda r: r["score"], reverse=True)

    docs_tokens = [simple_tokenize(r.get("_doc", "")) for r in results]
    if sum(len(toks) for toks in docs_tokens) == 0:
        # No tokens after tokenization; fall back to current ordering
        return sorted(results, key=lambda r: r["score"], reverse=True)
    bm25 = BM25Okapi(docs_tokens)
    q_tokens = simple_tokenize(query_text)
    bm25_scores = bm25.get_scores(q_tokens)
    max_s = max(bm25_scores) if bm25_scores else 1.0
    norm = [s / max_s if max_s else 0.0 for s in bm25_scores]

    reranked: List[Dict] = []
    for r, s in zip(results, norm):
        base = float(r.get("score", 0.0))
        final = base + bm25_weight * float(s)
        r2 = {k: v for k, v in r.items() if k != "_doc"}
        r2["score"] = final
        reranked.append(r2)
    reranked.sort(key=lambda r: r["score"], reverse=True)
    return reranked


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Query a Chroma collection")
    parser.add_argument("query", help="Query text")
    parser.add_argument("--persist", default="data/chroma", help="Chroma persistence directory")
    parser.add_argument("--name", default="docs", help="Collection name")
    parser.add_argument("--k", type=int, default=5, help="Top-k to return")
    parser.add_argument(
        "--lexical-boost",
        type=float,
        default=0.0,
        help="Add a simple token-overlap boost to the vector score (e.g., 0.2)",
    )
    parser.add_argument(
        "--bm25-weight",
        type=float,
        default=0.0,
        help="Add BM25-based re-ranking on the returned candidates (e.g., 0.8)",
    )
    parser.add_argument("--rrf", action="store_true", help="Use Reciprocal Rank Fusion (BM25 + Vector)")
    parser.add_argument("--rrf-k", type=int, default=60, help="RRF constant k (higher reduces impact of ranks)")
    parser.add_argument("--rrf-candidates", type=int, default=50, help="Candidates to pull from each system before fusion")
    parser.add_argument("--bm25-input", default="data/raw", help="Input directory of .txt files for BM25 ranking")
    args = parser.parse_args()

    if args.rrf:
        vec = _vector_rank(
            args.query,
            client=None,
            collection_name=args.name,
            embed=None,
            persist_path=args.persist,
            n=args.rrf_candidates,
        )
        bm = _bm25_rank_all(args.bm25_input, args.query, top_n=args.rrf_candidates)
        fused = _rrf_fuse(vec, bm, rrf_k=args.rrf_k)[: args.k]
        for i, r in enumerate(fused, 1):
            snippet = r.get("_doc", "")[:160].replace("\n", " ")
            print(f"{i}. {r['id']}\t(score={r['score']:.3f})\t{snippet}")
    else:
        raw = query_chroma(args.query, k=args.k, collection_name=args.name, persist_path=args.persist)
        boosted = _apply_lexical_boost(raw, args.query, args.lexical_boost, args.bm25_weight)
        results = _apply_bm25_rerank(boosted, args.query, args.bm25_weight)
        for i, r in enumerate(results, 1):
            score = f"{r['score']:.3f}" if r.get("score") is not None else "n/a"
            print(f"{i}. {r['id']}\t(score={score})\t{r['snippet']}")


if __name__ == "__main__":
    main()
