from chromadb import EphemeralClient

from src.vector.index import build_chroma_index
from src.vector.query import query_chroma
from src.vector.embed import hash_embed


def test_vector_query_chroma_setup_matches():
    client = EphemeralClient()
    n = build_chroma_index("data/raw", client=client, collection_name="test_docs", embed=hash_embed)
    assert n > 0

    results = query_chroma(
        "install chroma locally", client=client, collection_name="test_docs", embed=hash_embed, k=3
    )
    top_ids = [r["id"] for r in results]
    assert "chroma_setup.txt" in top_ids


def test_vector_query_attention_matches():
    client = EphemeralClient()
    build_chroma_index("data/raw", client=client, collection_name="test_docs2", embed=hash_embed)
    results = query_chroma("what is attention", client=client, collection_name="test_docs2", embed=hash_embed, k=3)
    top_ids = [r["id"] for r in results]
    assert any(name in top_ids for name in ["attn_notes.txt", "transformers_intro.txt"])


def test_vector_query_bm25_file_matches():
    client = EphemeralClient()
    build_chroma_index("data/raw", client=client, collection_name="test_docs3", embed=hash_embed)
    results = query_chroma("bm25", client=client, collection_name="test_docs3", embed=hash_embed, k=3)
    top_ids = [r["id"] for r in results]
    assert "bm25_basics.txt" in top_ids
