import re
from typing import List, Set


# Minimal English stopword set to avoid overweighting common words in small corpora.
# Tweak as needed for your data.
STOPWORDS: Set[str] = set(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "so",
        "that",
        "the",
        "these",
        "those",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "with",
        "you",
    ]
)


def simple_tokenize(text: str) -> List[str]:
    """
    Minimal, readable tokenizer for learning:
    - lowercase
    - replace non-alphanumeric with space (turns self-attention -> self attention)
    - split on whitespace
    """
    lowered = text.lower()
    cleaned = re.sub(r"[^a-z0-9]+", " ", lowered)
    tokens = [t for t in cleaned.split() if t and t not in STOPWORDS]
    return tokens
