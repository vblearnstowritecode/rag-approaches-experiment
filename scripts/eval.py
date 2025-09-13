from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple
import csv

from src.bm25.index import build_index_data
from src.bm25.query import rank_index
from src.vector.query import query_chroma
from src.vector.query import _vector_rank as rrf_vector_rank  # type: ignore
from src.vector.query import _bm25_rank_all as rrf_bm25_rank_all  # type: ignore
from src.vector.query import _rrf_fuse as rrf_fuse  # type: ignore
from src.vector.rerank import (
    Candidate,
    _vector_candidates as cx_vector_candidates,  # type: ignore
    _bm25_candidates as cx_bm25_candidates,  # type: ignore
    _dedupe_candidates as cx_dedupe,  # type: ignore
    rerank_with_cross_encoder,
)
from src.vector.index import build_chroma_index


@dataclass
class EvalQuery:
    qid: str
    text: str
    relevant: Set[str]


def read_queries_tsv(path: str | Path) -> List[EvalQuery]:
    rows: List[EvalQuery] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        qid, query, rel = parts[0], parts[1], parts[2]
        rel_set = {r.strip() for r in rel.split(";") if r.strip()}
        rows.append(EvalQuery(qid=qid, text=query, relevant=rel_set))
    return rows


def hit_at_k(preds: Sequence[str], relevant: Set[str]) -> float:
    return 1.0 if any(p in relevant for p in preds) else 0.0


def mrr_at_k(preds: Sequence[str], relevant: Set[str]) -> float:
    for i, p in enumerate(preds, 1):
        if p in relevant:
            return 1.0 / i
    return 0.0


def run_bm25(query: str, *, input_dir: str, k: int) -> List[Dict]:
    idx = build_index_data(input_dir)
    return rank_index(idx, query, k=k)


def run_vector(query: str, *, persist: str, name: str, k: int) -> List[Dict]:
    return query_chroma(query, k=k, collection_name=name, persist_path=persist)


def run_rrf(query: str, *, input_dir: str, persist: str, name: str, k: int, candidates: int) -> List[Dict]:
    vec = rrf_vector_rank(query, client=None, collection_name=name, embed=None, persist_path=persist, n=candidates)
    bm = rrf_bm25_rank_all(input_dir, query, top_n=candidates)
    fused = rrf_fuse(vec, bm, rrf_k=60)[:k]
    # Normalize to common result dict
    out: List[Dict] = []
    for r in fused:
        doc = r.get("_doc", "")
        out.append({
            "id": r["id"],
            "score": float(r["score"]),
            "snippet": doc[:160].replace("\n", " "),
        })
    return out


def run_cross(query: str, *, input_dir: str, persist: str, name: str, k: int, candidates: int, model: str) -> List[Dict]:
    cands: List[Candidate] = []
    cands.extend(cx_vector_candidates(query, client=None, collection_name=name, persist_path=persist, n=candidates))
    cands.extend(cx_bm25_candidates(input_dir, query, candidates))
    cands = cx_dedupe(cands)
    return rerank_with_cross_encoder(query, cands, model_name=model, k=k)


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate BM25, Vector, RRF, Cross-Encoder with Hit@k and MRR@k")
    p.add_argument("--queries", default="data/queries.tsv", help="TSV with: qid TAB query TAB relevant_files(;)")
    p.add_argument("--k", type=int, default=5, help="Top-k for metrics")
    p.add_argument("--methods", nargs="+", default=["bm25", "vector", "rrf", "cross"], choices=["bm25", "vector", "rrf", "cross"], help="Which methods to run")
    # BM25 & corpus
    p.add_argument("--input-dir", default="data/raw", help="Directory of .txt docs for BM25 and RRF/Cross candidates")
    # Vector/Chroma
    p.add_argument("--persist", default="data/chroma", help="Chroma persistence directory")
    p.add_argument("--name", default="docs", help="Chroma collection name")
    # RRF & Cross controls
    p.add_argument("--candidates", type=int, default=50, help="Candidates to pull per method before fusion / cross-encode")
    p.add_argument("--cross-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2", help="Cross-encoder model id")
    # Output controls
    p.add_argument("--show", type=int, default=3, help="Show top-N predictions per query per method for preview")
    p.add_argument("--out-csv", default="eval_results.csv", help="Write per-query results to this CSV (qid, method, hit, mrr, preds)")
    p.add_argument("--summary-csv", default="eval_summary.csv", help="Write summary metrics per method to this CSV")
    p.add_argument("--rebuild-vector", action="store_true", help="Rebuild vector index before running evals")
    args = p.parse_args()

    queries = read_queries_tsv(args.queries)
    if not queries:
        print(f"No queries found in {args.queries}")
        return

    if args.rebuild_vector:
        print(f"Rebuilding vector index at {args.persist} (collection '{args.name}')...")
        build_chroma_index(args.input_dir, collection_name=args.name, persist_path=args.persist)

    methods = args.methods
    # Accumulators for metrics
    sums_hit: Dict[str, float] = {m: 0.0 for m in methods}
    sums_mrr: Dict[str, float] = {m: 0.0 for m in methods}
    rows: List[List[str]] = []  # qid, method, hit, mrr, preds

    for q in queries:
        print(f"\n=== {q.qid}: {q.text}")
        for m in methods:
            if m == "bm25":
                res = run_bm25(q.text, input_dir=args.input_dir, k=max(args.k, args.show))
            elif m == "vector":
                res = run_vector(q.text, persist=args.persist, name=args.name, k=max(args.k, args.show))
            elif m == "rrf":
                res = run_rrf(q.text, input_dir=args.input_dir, persist=args.persist, name=args.name, k=max(args.k, args.show), candidates=args.candidates)
            elif m == "cross":
                res = run_cross(q.text, input_dir=args.input_dir, persist=args.persist, name=args.name, k=max(args.k, args.show), candidates=args.candidates, model=args.cross_model)
            else:
                continue

            top_ids = [r["id"] for r in res[: args.k]]
            hit = hit_at_k(top_ids, q.relevant)
            mrr = mrr_at_k(top_ids, q.relevant)
            sums_hit[m] += hit
            sums_mrr[m] += mrr
            rows.append([q.qid, m, f"{hit:.3f}", f"{mrr:.3f}", ";".join(top_ids)])

            # Preview
            print(f"- {m}: Hit@{args.k}={hit:.0f} MRR@{args.k}={mrr:.3f}")
            for i, r in enumerate(res[: args.show], 1):
                star = "*" if r["id"] in q.relevant else " "
                print(f"  {i}. {r['id']}{star}\t{r.get('snippet','')}")

    n = float(len(queries))
    print("\n=== Summary ===")
    for m in methods:
        print(f"{m}: Hit@{args.k}={sums_hit[m]/n:.3f}\tMRR@{args.k}={sums_mrr[m]/n:.3f}")

    # Write CSVs
    if args.out_csv:
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["qid", "method", "hit_at_k", "mrr_at_k", "preds"])
            w.writerows(rows)
        print(f"Per-query CSV written to {args.out_csv}")
    if args.summary_csv:
        with open(args.summary_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["method", "hit_at_k", "mrr_at_k"]) 
            for m in methods:
                w.writerow([m, f"{sums_hit[m]/n:.3f}", f"{sums_mrr[m]/n:.3f}"])
        print(f"Summary CSV written to {args.summary_csv}")


if __name__ == "__main__":
    main()
