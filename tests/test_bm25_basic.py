from pathlib import Path

from src.bm25.index import build_index_data
from src.bm25.query import rank_index


def test_attention_query_returns_attention_docs():
    index = build_index_data("data/raw")
    results = rank_index(index, "what is attention", k=3)
    top_ids = [r["id"] for r in results]
    assert any(
        name in top_ids for name in ["attn_notes.txt", "transformers_intro.txt"]
    )


def test_chroma_query_returns_chroma_file():
    index = build_index_data("data/raw")
    results = rank_index(index, "install chroma locally", k=3)
    top_ids = [r["id"] for r in results]
    assert "chroma_setup.txt" in top_ids


def test_bm25_query_returns_bm25_basics():
    index = build_index_data("data/raw")
    results = rank_index(index, "bm25", k=3)
    top_ids = [r["id"] for r in results]
    assert "bm25_basics.txt" in top_ids

