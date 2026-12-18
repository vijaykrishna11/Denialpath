"""Text embedders for the dense retrieval signal.

Two implementations share one small interface (``name``, ``dim``, ``embed``):

  hashing   The default. Signed feature hashing of stemmed words, word pairs and character 4-grams
            into a fixed-size vector, then L2-normalized. Deterministic, offline, no dependencies.
            It is a lexical embedding: it can't know that "rehab" and "rehabilitation facility"
            mean the same thing unless they share characters.
  fastembed BAAI/bge-small-en-v1.5 through the fastembed package (ONNX, CPU only). A real semantic
            model. Install with  pip install -e ".[rag]". The first run downloads the model
            (about 70 MB) from Hugging Face.

Choose one with DENIALPATH_EMBEDDER=hashing|fastembed. Vectors are always unit length, so cosine
similarity is a dot product, and pgvector's cosine distance (<=>) ranks them the same way.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
from collections import Counter
from functools import lru_cache
from typing import Literal, Protocol, Sequence

Kind = Literal["query", "passage"]


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str], kind: Kind = "passage") -> list[list[float]]: ...


def _normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n else v


class HashingEmbedder:
    """Feature-hashed bag of words, word pairs and character 4-grams (sublinear tf, unit length)."""

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.name = f"hashing-v1-{dim}"

    def _features(self, text: str) -> Counter:
        from denialpath.retrieval.search import tokenize  # shared stemmer and stop words

        toks = tokenize(text)
        feats: Counter = Counter(f"w:{t}" for t in toks)
        feats.update(f"b:{a}_{b}" for a, b in zip(toks, toks[1:]))
        flat = re.sub(r"\s+", " ", text.lower())
        feats.update(f"c:{flat[i:i + 4]}" for i in range(max(0, len(flat) - 3)))
        return feats

    def _vector(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for f, c in self._features(text).items():
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            # Words count more than character grams; the sign bit keeps collisions unbiased.
            w = (2.0 if f.startswith("w:") else 1.0) * (1 + math.log(c))
            v[h % self.dim] += w if (h >> 63) & 1 else -w
        return _normalize(v)

    def embed(self, texts: Sequence[str], kind: Kind = "passage") -> list[list[float]]:
        return [self._vector(t) for t in texts]


class FastEmbedEmbedder:
    """BAAI/bge-small-en-v1.5 (384 dimensions) via fastembed. Needs the optional "rag" extra."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        try:
            from fastembed import TextEmbedding
        except ImportError as e:  # pragma: no cover - depends on the optional extra
            raise RuntimeError('DENIALPATH_EMBEDDER=fastembed needs  pip install -e ".[rag]"') from e
        self._model = TextEmbedding(model_name=model)
        self.name = f"fastembed:{model}"
        self.dim = len(next(iter(self._model.embed(["dimension probe"]))))

    def embed(self, texts: Sequence[str], kind: Kind = "passage") -> list[list[float]]:
        it = self._model.query_embed(list(texts)) if kind == "query" else self._model.passage_embed(list(texts))
        return [_normalize([float(x) for x in v]) for v in it]


@lru_cache(maxsize=4)
def get_embedder(name: str | None = None) -> Embedder:
    name = (name or os.environ.get("DENIALPATH_EMBEDDER") or "hashing").lower()
    if name == "hashing":
        return HashingEmbedder()
    if name == "fastembed":
        return FastEmbedEmbedder()
    raise ValueError(f"unknown embedder {name!r} (use hashing or fastembed)")


def passage_text(title: str, citation: str, text: str) -> str:
    """What gets embedded for a corpus passage."""
    return f"{title}. {citation}. {text}"
