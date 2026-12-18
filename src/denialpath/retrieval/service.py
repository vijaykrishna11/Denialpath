"""The retrieval service: one object that holds the corpus index, the embedder and the vector store.

Settings (environment variables):
  DENIALPATH_VECTOR_STORE   memory (default) or pgvector
  DENIALPATH_DATABASE_URL   Postgres connection string, needed for pgvector
  DENIALPATH_EMBEDDER       hashing (default) or fastembed

With pgvector the corpus is read from Postgres, so it has to be indexed first:
  denialpath-index                     embed corpus.jsonl and load it into the configured store
"""
from __future__ import annotations

import argparse
import json
import os
import threading
from dataclasses import dataclass
from typing import Optional

from denialpath.retrieval.embed import Embedder, get_embedder, passage_text
from denialpath.retrieval.search import CORPUS_PATH, Index, load_index
from denialpath.retrieval.store import MemoryStore, PgVectorStore, VectorStore


class NotIndexed(RuntimeError):
    """The vector store is empty or was built with another embedder."""


@dataclass
class Retriever:
    index: Index
    store: VectorStore
    embedder: Embedder

    def dense(self, query: str, *, limit: int = 50, substantive_only: bool = True) -> list[float]:
        """Cosine similarity of every passage in the index to the query (-1 where the store skipped it)."""
        sims = dict(self.store.nearest(self.embedder.embed([query], "query")[0], limit,
                                       substantive_only=substantive_only))
        return [sims.get(p.id, -1.0) for p in self.index.passages]

    def info(self) -> dict:
        return {**self.store.info(), "embedder_in_use": self.embedder.name}


def index_passages(store: VectorStore, embedder: Embedder, passages) -> dict:
    vectors = embedder.embed([passage_text(p.title, p.citation, p.text) for p in passages], "passage")
    if isinstance(store, PgVectorStore):
        store.migrate(embedder.dim)
    return store.upsert(passages, vectors, embedder.name)


def memory_retriever(index: Index, embedder: Optional[Embedder] = None) -> Retriever:
    emb = embedder or get_embedder()
    store = MemoryStore()
    index_passages(store, emb, index.passages)
    return Retriever(index=index, store=store, embedder=emb)


def pgvector_retriever(dsn: str, embedder: Optional[Embedder] = None, *,
                       table: str = "denialpath_passages") -> Retriever:
    emb = embedder or get_embedder()
    store = PgVectorStore(dsn, table=table)
    info = store.info()
    if not info["passages"]:
        raise NotIndexed("the pgvector store is empty: run  denialpath-index  first")
    if info["embedder"] != emb.name:
        raise NotIndexed(f"the store was indexed with {info['embedder']}, not {emb.name}: run  denialpath-index")
    return Retriever(index=Index(store.passages()), store=store, embedder=emb)


_lock = threading.Lock()
_cached: dict[tuple, Retriever] = {}


def get_retriever() -> Retriever:
    """The retriever the settings describe, built once per process."""
    kind = os.environ.get("DENIALPATH_VECTOR_STORE", "memory").lower()
    dsn = os.environ.get("DENIALPATH_DATABASE_URL", "")
    emb = get_embedder()
    key = (kind, dsn, emb.name)
    with _lock:
        if key not in _cached:
            if kind == "memory":
                _cached[key] = memory_retriever(load_index(), emb)
            elif kind == "pgvector":
                if not dsn:
                    raise RuntimeError("DENIALPATH_VECTOR_STORE=pgvector needs DENIALPATH_DATABASE_URL")
                _cached[key] = pgvector_retriever(dsn, emb)
            else:
                raise ValueError(f"unknown vector store {kind!r} (use memory or pgvector)")
        return _cached[key]


def reset() -> None:
    """Forget the cached retriever (for tests, or after re-indexing)."""
    with _lock:
        _cached.clear()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="denialpath-index",
                                 description="Embed the public-rules corpus and load it into the vector store.")
    ap.add_argument("--database-url", default=os.environ.get("DENIALPATH_DATABASE_URL"),
                    help="Postgres URL (default: DENIALPATH_DATABASE_URL)")
    ap.add_argument("--corpus", default=str(CORPUS_PATH))
    ap.add_argument("--embedder", choices=["hashing", "fastembed"])
    ap.add_argument("--check", action="store_true", help="only report what the store holds")
    a = ap.parse_args(argv)
    if not a.database_url:
        ap.error("give --database-url or set DENIALPATH_DATABASE_URL")
    store = PgVectorStore(a.database_url)
    if not a.check:
        emb = get_embedder(a.embedder)
        print(json.dumps(index_passages(store, emb, load_index(a.corpus).passages)))
    print(json.dumps(store.info()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
