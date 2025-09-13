from typing import Dict, List, Tuple
import json
from pathlib import Path

from rank_bm25 import BM25Okapi
from src.common.text import simple_tokenize


def load_index(path: str) -> Dict:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8"))


def rank_index(index: Dict, query_text: str, k: int = 5) -> List[Dict]:
    docs = index["docs"]
    corpus_tokens = [d["tokens"] for d in docs]

    bm25 = BM25Okapi(corpus_tokens)
    q_tokens = simple_tokenize(query_text)
    scores = bm25.get_scores(q_tokens)

    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    results: List[Dict] = []
    for i in ranked:
        d = docs[i]
        results.append(
            {
                "id": d["id"],
                "path": d["path"],
                "score": float(scores[i]),
                "snippet": d["text"][:160].replace("\n", " "),
            }
        )
    return results


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Query a minimal BM25 index.")
    parser.add_argument("query", help="Query text")
    parser.add_argument(
        "--index", default="data/bm25/index.json", help="Path to index JSON"
    )
    parser.add_argument("--k", type=int, default=5, help="Top-k documents to show")
    args = parser.parse_args()

    index = load_index(args.index)
    results = rank_index(index, args.query, k=args.k)

    for i, r in enumerate(results, 1):
        print(f"{i}. {r['id']}\t(score={r['score']:.3f})\t{r['snippet']}")


if __name__ == "__main__":
    main()

