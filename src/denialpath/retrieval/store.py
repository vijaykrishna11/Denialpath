"""Vector stores for the corpus: an in-memory one for the demo and tests, and Postgres with pgvector.

Both store each passage with its embedding and answer "the passages nearest to this vector",
optionally leaving out process-only passages (a metadata filter). The pgvector store keeps the
whole passage in Postgres, so a running service can read its corpus from the database rather
than from the file it was indexed from.

Schema (created by ``PgVectorStore.migrate``):

  denialpath_passages(id text primary key, ord int, title, citation, source_url, retrieved, text,
                      tags text[], paraphrased bool, content_hash text, embedder text,
                      embedding vector(DIM), indexed_at timestamptz)
  (ord is the passage's position in the corpus file, so ties rank the same way as in memory)
  HNSW index on embedding (vector_cosine_ops), GIN index on tags
  denialpath_meta(key text primary key, value text)   corpus hash, embedder, dimensions

Connection: DENIALPATH_DATABASE_URL, e.g. postgresql://denialpath:denialpath@localhost:5432/denialpath
Needs the optional "pgvector" extra (psycopg).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Iterable, Optional, Protocol, Sequence

from denialpath.models import Passage

SCHEMA_VERSION = "1"
PROCESS_TAGS = ("general", "process", "deadline", "expedited", "timing", "next_level")


def is_process_tags(tags: Iterable[str]) -> bool:
    return set(tags) <= set(PROCESS_TAGS)


def content_hash(p: Passage) -> str:
    return hashlib.sha256(json.dumps(p.model_dump(), sort_keys=True).encode()).hexdigest()


def corpus_hash(passages: Sequence[Passage]) -> str:
    h = hashlib.sha256()
    for p in sorted(passages, key=lambda p: p.id):
        h.update(content_hash(p).encode())
    return h.hexdigest()[:16]


class VectorStore(Protocol):
    name: str

    def upsert(self, passages: Sequence[Passage], vectors: Sequence[Sequence[float]], embedder: str) -> dict: ...

    def nearest(self, vector: Sequence[float], limit: int, *, substantive_only: bool = True) -> list[tuple[str, float]]:
        """(passage id, cosine similarity), most similar first."""
        ...

    def passages(self) -> list[Passage]: ...

    def info(self) -> dict: ...


@dataclass
class MemoryStore:
    """Exact cosine search over unit vectors held in a Python list."""

    name: str = "memory"
    _rows: dict[str, tuple[Passage, list[float]]] = field(default_factory=dict)
    _embedder: Optional[str] = None

    def upsert(self, passages, vectors, embedder):
        ids = {p.id for p in passages}
        removed = [i for i in self._rows if i not in ids]
        for i in removed:
            del self._rows[i]
        for p, v in zip(passages, vectors):
            self._rows[p.id] = (p, list(v))
        self._embedder = embedder
        return {"upserted": len(passages), "removed": len(removed)}

    def nearest(self, vector, limit, *, substantive_only=True):
        out = []
        for pid, (p, v) in self._rows.items():
            if substantive_only and is_process_tags(p.tags):
                continue
            out.append((pid, sum(a * b for a, b in zip(vector, v))))
        out.sort(key=lambda t: (-t[1], t[0]))
        return out[:limit]

    def passages(self):
        return [p for p, _ in self._rows.values()]

    def info(self):
        ps = self.passages()
        return {"store": self.name, "passages": len(ps), "embedder": self._embedder,
                "corpus_hash": corpus_hash(ps) if ps else None}


def _vec_literal(v: Sequence[float]) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in v) + "]"


class PgVectorStore:
    """Passages and embeddings in Postgres, searched with pgvector's HNSW index."""

    name = "pgvector"

    def __init__(self, dsn: str, *, table: str = "denialpath_passages", ef_search: int = 64):
        try:
            import psycopg
        except ImportError as e:  # pragma: no cover - depends on the optional extra
            raise RuntimeError('DENIALPATH_VECTOR_STORE=pgvector needs  pip install -e ".[pgvector]"') from e
        if not table.replace("_", "").isalnum():
            raise ValueError("table name must be letters, digits and underscores")
        self._psycopg = psycopg
        self.dsn, self.table, self.meta, self.ef_search = dsn, table, f"{table}_meta", ef_search

    def _connect(self):
        return self._psycopg.connect(self.dsn, connect_timeout=5)

    def migrate(self, dim: int) -> None:
        t = self.table
        with self._connect() as c:
            c.execute("CREATE EXTENSION IF NOT EXISTS vector")
            c.execute(f"CREATE TABLE IF NOT EXISTS {self.meta} (key text PRIMARY KEY, value text NOT NULL)")
            meta = dict(c.execute(f"SELECT key, value FROM {self.meta}").fetchall())
            if meta.get("dim") not in (None, str(dim)) or meta.get("schema") not in (None, SCHEMA_VERSION):
                # Different dimensions or an older layout: start the table again, then re-embed.
                c.execute(f"DROP TABLE IF EXISTS {t}")
            c.execute(f"""
                CREATE TABLE IF NOT EXISTS {t} (
                    id text PRIMARY KEY,
                    ord integer NOT NULL,
                    title text NOT NULL,
                    citation text NOT NULL,
                    source_url text NOT NULL,
                    retrieved text NOT NULL,
                    text text NOT NULL,
                    tags text[] NOT NULL DEFAULT '{{}}',
                    paraphrased boolean NOT NULL DEFAULT true,
                    content_hash text NOT NULL,
                    embedder text NOT NULL,
                    embedding vector({dim}) NOT NULL,
                    indexed_at timestamptz NOT NULL DEFAULT now()
                )""")
            c.execute(f"CREATE INDEX IF NOT EXISTS {t}_embedding_hnsw ON {t} "
                      "USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)")
            c.execute(f"CREATE INDEX IF NOT EXISTS {t}_tags_gin ON {t} USING gin (tags)")
            for k, val in (("dim", str(dim)), ("schema", SCHEMA_VERSION)):
                c.execute(f"INSERT INTO {self.meta} VALUES (%s, %s) "
                          "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value", (k, val))

    def upsert(self, passages, vectors, embedder):
        t = self.table
        changed = 0
        with self._connect() as c:
            have = dict(c.execute(f"SELECT id, content_hash || '|' || embedder || '|' || ord FROM {t}").fetchall())
            for n, (p, v) in enumerate(zip(passages, vectors)):
                h = content_hash(p)
                if have.get(p.id) == f"{h}|{embedder}|{n}":
                    continue
                changed += 1
                c.execute(
                    f"""INSERT INTO {t} (id, ord, title, citation, source_url, retrieved, text, tags, paraphrased,
                                          content_hash, embedder, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                        ON CONFLICT (id) DO UPDATE SET
                          ord = EXCLUDED.ord, title = EXCLUDED.title, citation = EXCLUDED.citation,
                          source_url = EXCLUDED.source_url,
                          retrieved = EXCLUDED.retrieved, text = EXCLUDED.text, tags = EXCLUDED.tags,
                          paraphrased = EXCLUDED.paraphrased, content_hash = EXCLUDED.content_hash,
                          embedder = EXCLUDED.embedder, embedding = EXCLUDED.embedding, indexed_at = now()""",
                    (p.id, n, p.title, p.citation, p.source_url, p.retrieved, p.text, list(p.tags), p.paraphrased,
                     h, embedder, _vec_literal(v)))
            ids = [p.id for p in passages]
            removed = c.execute(f"DELETE FROM {t} WHERE NOT (id = ANY(%s))", (ids,)).rowcount
            for k, val in (("embedder", embedder), ("corpus_hash", corpus_hash(passages))):
                c.execute(f"INSERT INTO {self.meta} VALUES (%s, %s) "
                          "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value", (k, val))
        return {"upserted": changed, "unchanged": len(passages) - changed, "removed": removed}

    def nearest(self, vector, limit, *, substantive_only=True):
        where = "WHERE NOT (tags <@ %(process)s::text[])" if substantive_only else ""
        with self._connect() as c, c.transaction():
            c.execute(f"SET LOCAL hnsw.ef_search = {int(self.ef_search)}")
            rows = c.execute(
                f"SELECT id, 1 - (embedding <=> %(v)s::vector) AS sim FROM {self.table} {where} "
                # Order by distance alone so the planner can use the HNSW index; ties are settled below.
                "ORDER BY embedding <=> %(v)s::vector LIMIT %(k)s",
                {"v": _vec_literal(vector), "k": limit, "process": list(PROCESS_TAGS)}).fetchall()
        return sorted(((r[0], float(r[1])) for r in rows), key=lambda t: (-t[1], t[0]))

    def passages(self):
        with self._connect() as c:
            rows = c.execute(f"SELECT id, title, citation, source_url, retrieved, text, tags, paraphrased "
                             f"FROM {self.table} ORDER BY ord, id").fetchall()
        keys = ("id", "title", "citation", "source_url", "retrieved", "text", "tags", "paraphrased")
        return [Passage(**dict(zip(keys, r))) for r in rows]

    def info(self):
        with self._connect() as c:
            ext = c.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
            exists = c.execute("SELECT to_regclass(%s) IS NOT NULL AND to_regclass(%s) IS NOT NULL",
                               (self.table, self.meta)).fetchone()[0]
            if not exists:
                return {"store": self.name, "passages": 0, "embedder": None, "dim": None, "corpus_hash": None,
                        "pgvector": ext[0] if ext else None}
            n = c.execute(f"SELECT count(*) FROM {self.table}").fetchone()[0]
            meta = dict(c.execute(f"SELECT key, value FROM {self.meta}").fetchall())
        return {"store": self.name, "passages": n, "embedder": meta.get("embedder"),
                "dim": int(meta["dim"]) if "dim" in meta else None, "corpus_hash": meta.get("corpus_hash"),
                "pgvector": ext[0] if ext else None}
