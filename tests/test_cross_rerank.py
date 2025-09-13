from chromadb import EphemeralClient

from src.vector.index import build_chroma_index
from src.vector.rerank import _vector_candidates, rerank_with_cross_encoder, _dedupe_candidates
from src.vector.embed import hash_embed


def _fake_cross_scorer(query: str, docs):
    # Simple lexical-overlap-based score for deterministic test
    q = set(query.lower().split())
    out = []
    for d in docs:
        toks = set(d.lower().split())
        score = 0.0
        if q:
            score = len(q & toks) / len(q)
        out.append(score)
    return out


def test_cross_encoder_rerank_promotes_install_setup():
    # Build in-memory Chroma with hash embeddings for speed
    client = EphemeralClient()
    build_chroma_index("data/raw", client=client, collection_name="test_docs_rr", embed=hash_embed)

    # Fetch vector candidates then rerank with fake cross-encoder
    cands = _vector_candidates(
        "install chroma locally",
        client=client,
        collection_name="test_docs_rr",
        persist_path="",
        n=5,
        embed=hash_embed,
    )
    # Ensure candidate set has the expected docs
    ids = {c.id for c in cands}
    assert {"chroma_setup.txt", "chroma_faq.txt"} & ids

    fused = rerank_with_cross_encoder(
        "install chroma locally", _dedupe_candidates(cands), scorer=_fake_cross_scorer, k=3
    )
    # Setup should be ranked at or above FAQ due to overlap with 'install'
    top_ids = [r["id"] for r in fused]
    assert top_ids[0] in {"chroma_setup.txt",}
