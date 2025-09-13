import argparse
from typing import Optional

from .index import build_index_data, save_index
from .query import load_index, rank_index


def cmd_index(args: argparse.Namespace) -> None:
    index = build_index_data(args.input_dir)
    save_index(index, args.output)
    print(f"Indexed {len(index['docs'])} documents to {args.output}")


def cmd_query(args: argparse.Namespace) -> None:
    index = load_index(args.index)
    results = rank_index(index, args.query, k=args.k)
    for i, r in enumerate(results, 1):
        print(f"{i}. {r['id']}\t(score={r['score']:.3f})\t{r['snippet']}")


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.bm25", description="BM25 utilities")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Build BM25 index JSON")
    p_index.add_argument("input_dir", nargs="?", default="data/raw", help="Directory with .txt files")
    p_index.add_argument("--output", default="data/bm25/index.json", help="Output index path")
    p_index.set_defaults(func=cmd_index)

    p_query = sub.add_parser("query", help="Query BM25 index JSON")
    p_query.add_argument("query", help="Query text")
    p_query.add_argument("--index", default="data/bm25/index.json", help="Path to index JSON")
    p_query.add_argument("--k", type=int, default=5, help="Top-k to return")
    p_query.set_defaults(func=cmd_query)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

