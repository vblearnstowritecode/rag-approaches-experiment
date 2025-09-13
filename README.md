# RAG Approaches Experiment

This is an experiment to learn and compare different Retrieval-Augmented Generation (RAG) approaches for document search and retrieval.

## What This Project Does

This project implements and compares multiple search and reranking methods to understand how they work and when to use each approach:

## The Different Approaches

### 1. BM25 - Keyword-Based Search
- Traditional search that looks for exact word matches
- Counts keyword frequency and considers term rarity (TF-IDF style)
- Fast and effective for specific technical terms
- Great when you know the exact words you're looking for

### 2. Vector Embeddings - Semantic Search  
- Converts text into numerical representations using transformer models
- Finds documents with similar meaning, even with different words
- Understands synonyms and related concepts
- Better for natural language queries and conceptual searches

### 3. Cross-Encoder Reranking
- Takes initial search results and re-scores them with a more powerful model
- Uses `cross-encoder/ms-marco-MiniLM-L-6-v2` by default
- More accurate than single-pass methods but slower
- Can rerank results from BM25, vector search, or both

### 4. Reciprocal Rank Fusion (RRF)
- Combines rankings from multiple search methods (BM25 + Vector)
- Uses reciprocal rank formula: `1/(k + rank)` for each method
- Balances different search approaches without needing to tune weights
- Often outperforms individual methods

### 5. Hybrid Scoring
- Adds BM25 scores to vector search results for lexical boosting
- Configurable weighting between semantic and keyword matching
- Helps when documents use exact query terms

## How to Use

### Setup
```bash
# Create virtual environment
uv venv .venv
.venv\Scripts\activate  # Windows

# Install dependencies
uv pip install rank-bm25 chromadb sentence-transformers pytest black ruff
```

### Build Indexes
```bash
# Build BM25 index
python -m src.bm25.index data\raw

# Build vector index  
python -m src.vector.index data\raw
```

### Search Methods

#### Basic Search
```bash
# BM25 keyword search
python -m src.bm25.query "your search query"

# Vector semantic search
python -m src.vector.query "your search query"
```

#### Advanced Search
```bash
# Reciprocal Rank Fusion (combines BM25 + Vector)
python -m src.vector.query "your query" --rrf

# Cross-encoder reranking of vector results
python -m src.vector.rerank "your query" --source vector

# Cross-encoder reranking of both BM25 and vector results
python -m src.vector.rerank "your query" --source both

# Hybrid scoring (vector + BM25 boost)
python -m src.vector.query "your query" --bm25-weight 0.3
```

### Evaluation
```bash
# Run evaluation comparing all methods
python -m scripts.eval --queries data/queries.tsv --k 5
```

## Project Structure
- `src/bm25/` - BM25 keyword search implementation
- `src/vector/` - Vector embeddings and semantic search  
- `src/vector/rerank.py` - Cross-encoder reranking
- `data/raw/` - Documents to search through
- `data/bm25/` - BM25 index files
- `data/chroma/` - Vector database files  
- `tests/` - Unit tests
- `scripts/` - Evaluation and utility scripts

## Learning Goals

This experiment helps understand:
- When keyword search works better vs semantic search vs reranking
- How Reciprocal Rank Fusion combines different approaches
- Cross-encoder reranking trade-offs (accuracy vs speed)
- Hybrid scoring for combining lexical and semantic signals
- How to evaluate and compare search quality across methods

Perfect for learning about modern information retrieval and RAG techniques!