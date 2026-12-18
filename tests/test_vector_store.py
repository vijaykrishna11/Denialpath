"""Embedder, vector stores and the retrieval API.

The pgvector tests need a Postgres with the vector extension. They run when
DENIALPATH_TEST_DATABASE_URL is set (CI starts one) and are skipped otherwise.
"""
import math
import os
import uuid

import pytest
from fastapi.testclient import TestClient

from denialpath.extract.rules_extractor import extract
from denialpath.models import Passage
from denialpath.retrieval import search as search_mod
from denialpath.retrieval.embed import HashingEmbedder, passage_text
from denialpath.retrieval.search import is_process, load_index, search
from denialpath.retrieval.service import NotIndexed, index_passages, memory_retriever, pgvector_retriever
from denialpath.retrieval.store import MemoryStore, corpus_hash
from denialpath.web.app import app

SNF_LETTER = """Bluewren Senior Advantage (HMO)
Date: February 10, 2026
Name: Maria Okafor
We denied the medical coverage you or your doctor asked for: a skilled nursing facility (SNF) stay after your hospital discharge.
We denied this request because you do not need daily skilled nursing or skilled rehabilitation services.
"""
EMB = HashingEmbedder()


def _cos(a, b):
    return sum(x * y for x, y in zip(a, b))


def test_hashing_embedder_is_deterministic_unit_length_and_lexical():
    a, b, c = EMB.embed(["skilled nursing facility stay", "a stay in a skilled nursing facility",
                         "out-of-network provider"])
    assert len(a) == EMB.dim == 384
    assert math.isclose(math.sqrt(_cos(a, a)), 1.0, rel_tol=1e-9)
    assert EMB.embed(["skilled nursing facility stay"])[0] == a
    assert _cos(a, b) > _cos(a, c)


def test_memory_store_filters_process_passages_and_drops_removed_ones():
    idx = load_index()
    store = MemoryStore()
    index_passages(store, EMB, idx.passages)
    q = EMB.embed(["how long do I have to file a reconsideration"], "query")[0]
    with_process = store.nearest(q, 50, substantive_only=False)
    without = store.nearest(q, 50)
    by_id = {p.id: p for p in idx.passages}
    assert len(with_process) == len(idx.passages)
    assert not any(is_process(by_id[i]) for i, _ in without)
    assert [s for _, s in with_process] == sorted((s for _, s in with_process), reverse=True)
    assert store.upsert(idx.passages[:3], EMB.embed([p.text for p in idx.passages[:3]]), EMB.name)["removed"] \
        == len(idx.passages) - 3
    assert store.info()["passages"] == 3


def test_dense_mode_finds_snf_criteria():
    ids = [h.passage.id for h in search(extract(SNF_LETTER), k=5, mode="dense")]
    assert "SNF-LEVEL" in ids


def test_hybrid_ignores_dense_until_it_has_a_tuned_weight(monkeypatch):
    ex = extract(SNF_LETTER)
    base = [h.passage.id for h in search(ex, k=8)]
    three = [h.passage.id for h in search(ex, k=8, weights={"dense": 0.0})]
    assert base == three
    calls = []
    r = memory_retriever(load_index(), EMB)
    real = r.dense
    monkeypatch.setattr(r, "dense", lambda *a, **kw: calls.append(1) or real(*a, **kw))
    search(ex, k=8, retriever=r)
    assert calls == []
    monkeypatch.setitem(search_mod.TUNED_DENSE, EMB.name, {"dense": 1.0, "rrf_k": 10})
    search(ex, k=8, retriever=r)
    assert calls == [1]


client = TestClient(app)


def test_retrieve_api_from_a_question_and_from_a_letter():
    q = "not medically necessary: you do not need daily skilled nursing care in a SNF"
    r = client.post("/api/v1/retrieve", json={"query": q, "k": 5})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["store"] == "memory" and body["embedder"].startswith("hashing")
    assert body["reason_category"] == "not_medically_necessary"
    assert "SNF-LEVEL" in [p["id"] for p in body["passages"]]
    assert all(p["paraphrased"] and p["source_url"].startswith("https://") for p in body["passages"])
    r = client.post("/api/v1/retrieve", json={"letter": SNF_LETTER, "k": 3, "mode": "dense"})
    assert r.status_code == 200 and len(r.json()["passages"]) == 3


def test_retrieve_api_rejects_bad_input():
    assert client.post("/api/v1/retrieve", json={"query": "x", "mode": "magic"}).status_code == 422
    assert client.post("/api/v1/retrieve", json={"query": "x", "k": 0}).status_code == 422
    assert client.post("/api/v1/retrieve", json={"query": "x" * 2001}).status_code == 413
    assert client.post("/api/v1/retrieve", json={}).status_code == 400


def test_readyz_reports_the_store():
    r = client.get("/readyz")
    assert r.status_code == 200
    assert r.json()["store"] == "memory" and r.json()["passages"] == len(load_index().passages)


# ---------------------------------------------------------------- pgvector (needs a database)
DSN = os.environ.get("DENIALPATH_TEST_DATABASE_URL")
needs_pg = pytest.mark.skipif(not DSN, reason="set DENIALPATH_TEST_DATABASE_URL to run the pgvector tests")


@pytest.fixture
def pg_table():
    from denialpath.retrieval.store import PgVectorStore

    table = f"test_passages_{uuid.uuid4().hex[:8]}"
    store = PgVectorStore(DSN, table=table)
    yield store
    with store._connect() as c:
        c.execute(f"DROP TABLE IF EXISTS {table}")
        c.execute(f"DROP TABLE IF EXISTS {table}_meta")


@needs_pg
def test_pgvector_index_is_idempotent_and_tracks_changes(pg_table):
    ps = load_index().passages
    assert pg_table.info()["passages"] == 0
    assert index_passages(pg_table, EMB, ps)["upserted"] == len(ps)
    assert index_passages(pg_table, EMB, ps) == {"upserted": 0, "unchanged": len(ps), "removed": 0}
    edited = [ps[0].model_copy(update={"text": ps[0].text + " Edited."}), *ps[1:-1]]
    assert index_passages(pg_table, EMB, edited) == {"upserted": 1, "unchanged": len(ps) - 2, "removed": 1}
    assert [p.id for p in pg_table.passages()] == [p.id for p in edited]
    info = pg_table.info()
    assert info["passages"] == len(ps) - 1 and info["dim"] == EMB.dim and info["embedder"] == EMB.name
    assert info["corpus_hash"] == corpus_hash(edited) and info["pgvector"]
    back = {p.id: p for p in pg_table.passages()}
    assert back[ps[0].id].text.endswith("Edited.") and back[ps[1].id] == ps[1]


@needs_pg
def test_pgvector_ranks_like_the_exact_memory_store(pg_table):
    ps = load_index().passages
    index_passages(pg_table, EMB, ps)
    mem = MemoryStore()
    index_passages(mem, EMB, ps)
    for q in ("skilled nursing facility daily care", "out of network provider",
              "the plan's own clinical criteria", "how do I ask for a fast decision"):
        v = EMB.embed([q], "query")[0]
        for sub in (True, False):
            got, want = pg_table.nearest(v, 10, substantive_only=sub), mem.nearest(v, 10, substantive_only=sub)
            assert [i for i, _ in got] == [i for i, _ in want]
            assert all(math.isclose(a, b, abs_tol=1e-5) for (_, a), (_, b) in zip(got, want))


@needs_pg
def test_pgvector_retriever_serves_the_pipeline_search(pg_table):
    index_passages(pg_table, EMB, load_index().passages)
    r = pgvector_retriever(DSN, EMB, table=pg_table.table)
    ex = extract(SNF_LETTER)
    for mode in ("hybrid", "dense", "facet"):
        assert [h.passage.id for h in search(ex, k=8, mode=mode, retriever=r)] == \
               [h.passage.id for h in search(ex, k=8, mode=mode, retriever=memory_retriever(load_index(), EMB))]


@needs_pg
def test_pgvector_retriever_refuses_an_empty_or_mismatched_store(pg_table):
    with pytest.raises(NotIndexed):
        pgvector_retriever(DSN, EMB, table=pg_table.table)
    other = HashingEmbedder(dim=128)
    index_passages(pg_table, other, load_index().passages)
    with pytest.raises(NotIndexed):
        pgvector_retriever(DSN, EMB, table=pg_table.table)
    assert pg_table.info()["dim"] == 128
    index_passages(pg_table, EMB, load_index().passages)  # a new dimension rebuilds the table
    assert pg_table.info()["dim"] == EMB.dim


def test_passage_text_includes_title_and_citation():
    p = Passage(id="X", title="T", citation="42 CFR 1", source_url="https://x", retrieved="2026-12", text="body")
    assert passage_text(p.title, p.citation, p.text) == "T. 42 CFR 1. body"
