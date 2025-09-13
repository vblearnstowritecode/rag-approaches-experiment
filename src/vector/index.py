from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional

import chromadb

from src.vector.embed import st_embed


def collect_documents(input_dir: str) -> List[Dict]:
    docs: List[Dict] = []
    for p in sorted(Path(input_dir).rglob("*.txt")):
        text = p.read_text(encoding="utf-8")
        docs.append({"id": p.name, "path": str(p.as_posix()), "text": text})
    return docs


def build_chroma_index(
    input_dir: str,
    *,
    client: Optional[chromadb.api.client.Client] = None,
    collection_name: str = "docs",
    embed: Optional[Callable[[List[str]], List[List[float]]]] = None,
    persist_path: str = "data/chroma",
) -> int:
    """
    Build a Chroma collection by embedding documents and storing vectors.
    Returns number of indexed documents.
    """
    docs = collect_documents(input_dir)
    ids = [d["id"] for d in docs]
    texts = [d["text"] for d in docs]
    metas = [{"path": d["path"]} for d in docs]

    embed_fn = embed or st_embed

    # Prepare client/collection
    if client is None:
        client = chromadb.PersistentClient(path=persist_path)

    # Reset collection for a clean build
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    collection = client.create_collection(collection_name)

    vectors = embed_fn(texts)
    collection.add(ids=ids, documents=texts, metadatas=metas, embeddings=vectors)
    return len(ids)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build a Chroma index from .txt files")
    parser.add_argument("input_dir", nargs="?", default="data/raw", help="Directory with .txt files")
    parser.add_argument("--persist", default="data/chroma", help="Chroma persistence directory")
    parser.add_argument("--name", default="docs", help="Collection name")
    args = parser.parse_args()

    n = build_chroma_index(args.input_dir, collection_name=args.name, persist_path=args.persist)
    print(f"Indexed {n} documents into Chroma at {args.persist} (collection='{args.name}')")


if __name__ == "__main__":
    main()

