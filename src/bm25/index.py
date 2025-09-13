import json
import os
from pathlib import Path
from typing import Dict, List

from src.common.text import simple_tokenize


def read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def collect_documents(input_dir: Path) -> List[Dict]:
    docs: List[Dict] = []
    for p in sorted(input_dir.rglob("*.txt")):
        text = read_text_file(p)
        tokens = simple_tokenize(text)
        docs.append(
            {
                "id": p.name,
                "path": str(p.as_posix()),
                "text": text,
                "tokens": tokens,
            }
        )
    return docs


def build_index_data(input_dir: str) -> Dict:
    inp = Path(input_dir)
    docs = collect_documents(inp)
    index = {
        "unit": "file",
        "tokenizer": "simple",
        "docs": docs,
    }
    return index


def save_index(index: Dict, output_path: str) -> None:
    outp = Path(output_path)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Build a minimal BM25 index over .txt files (file-level)."
    )
    parser.add_argument(
        "input_dir",
        nargs="?",
        default="data/raw",
        help="Directory containing .txt files",
    )
    parser.add_argument(
        "--output",
        default="data/bm25/index.json",
        help="Path to write the index JSON",
    )
    args = parser.parse_args()

    index = build_index_data(args.input_dir)
    save_index(index, args.output)

    print(f"Indexed {len(index['docs'])} documents to {args.output}")


if __name__ == "__main__":
    main()

