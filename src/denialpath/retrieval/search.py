"""Hybrid retrieval over the public-rules corpus.

Three signals, fused with reciprocal rank fusion (RRF):
  1. BM25 over words (title, citation, text).
  2. Character 4-gram TF-IDF cosine, which tolerates OCR damage and word-form differences.
  3. A structured signal: overlap between the case's facets (reason category, care setting,
     whether expedited review applies) and each passage's tags.

The corpus is small (tens of passages), so everything runs in memory with no dependencies.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

from denialpath.models import DenialExtraction, Passage, RetrievedPassage

CORPUS_PATH = Path(__file__).resolve().parent.parent / "data" / "corpus.jsonl"
STOP = set("a an the of to for and or in on at by with is are be was were this that it its as from your you our we not".split())

SETTING_PATTERNS = {
    "irf": r"inpatient rehab|rehabilitation (?:facility|hospital)|\birf\b|acute rehab",
    "snf": r"skilled nursing facility|\bsnf\b|nursing home|nursing facility",
    "home_health": r"home health|in your home|at home|home care",
    "inpatient": r"inpatient (?:hospital|admission|stay)|hospital admission",
}


PROCESS_TAGS = {"general", "process", "deadline", "expedited", "timing", "next_level"}


def is_process(p: Passage) -> bool:
    return set(p.tags) <= PROCESS_TAGS


def process_passages(index: Optional["Index"] = None) -> list[Passage]:
    idx = index or load_index()
    return [p for p in idx.passages if is_process(p)]


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for w in words:
        if w in STOP:
            continue
        for suf in ("ing", "ies", "es", "ed", "s"):
            if len(w) > 4 and w.endswith(suf):
                w = w[: -len(suf)]
                break
        out.append(w)
    return out


def char_ngrams(text: str, n: int = 4) -> Counter:
    t = re.sub(r"\s+", " ", text.lower())
    return Counter(t[i:i + n] for i in range(max(0, len(t) - n + 1)))


@dataclass
class Index:
    passages: list[Passage]
    doc_tokens: list[list[str]] = field(default_factory=list)
    df: Counter = field(default_factory=Counter)
    avgdl: float = 0.0
    grams: list[Counter] = field(default_factory=list)
    gram_df: Counter = field(default_factory=Counter)

    def __post_init__(self):
        for p in self.passages:
            toks = tokenize(f"{p.title} {p.citation} {p.text}")
            self.doc_tokens.append(toks)
            self.df.update(set(toks))
            g = char_ngrams(f"{p.title} {p.text}")
            self.grams.append(g)
            self.gram_df.update(g.keys())
        self.avgdl = sum(map(len, self.doc_tokens)) / max(1, len(self.doc_tokens))

    # --- signal 1: BM25
    def bm25(self, query: str, k1: float = 1.4, b: float = 0.75) -> list[float]:
        q = tokenize(query)
        n = len(self.passages)
        scores = []
        for toks in self.doc_tokens:
            tf = Counter(toks)
            s = 0.0
            for t in set(q):
                if t not in tf:
                    continue
                idf = math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
                s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(toks) / self.avgdl))
            scores.append(s)
        return scores

    # --- signal 2: char n-gram cosine
    def char_cosine(self, query: str) -> list[float]:
        n = len(self.passages)
        qg = char_ngrams(query)

        def vec(c: Counter) -> dict[str, float]:
            return {g: v * math.log(1 + n / (1 + self.gram_df.get(g, 0))) for g, v in c.items()}

        qv = vec(qg)
        qn = math.sqrt(sum(v * v for v in qv.values())) or 1.0
        out = []
        for g in self.grams:
            dv = vec(g)
            dn = math.sqrt(sum(v * v for v in dv.values())) or 1.0
            out.append(sum(qv[k] * dv.get(k, 0.0) for k in qv) / (qn * dn))
        return out

    # --- signal 3: facet/tag overlap
    def facet(self, facets: Iterable[str]) -> list[float]:
        fs = set(facets)
        return [len(fs & set(p.tags)) + (0.1 if "general" in p.tags else 0.0) for p in self.passages]


@lru_cache(maxsize=4)
def load_index(path: str = str(CORPUS_PATH)) -> Index:
    with open(path, encoding="utf-8") as f:
        passages = [Passage(**json.loads(line)) for line in f if line.strip()]
    return Index(passages)


def facets_for(ex: DenialExtraction) -> list[str]:
    facets = []
    if ex.reason_category.value:
        facets.append(ex.reason_category.value)
    service = (ex.service_denied.value or "") + " " + (ex.stated_reason.value or "")
    for setting, pat in SETTING_PATTERNS.items():
        if re.search(pat, service, re.I):
            facets.append(setting)
    return facets


def query_for(ex: DenialExtraction) -> str:
    parts = [ex.service_denied.value or "", ex.stated_reason.value or "",
             (ex.reason_category.value or "").replace("_", " ")]
    return " ".join(p for p in parts if p)


def _ranks(scores: list[float]) -> list[int]:
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    ranks = [0] * len(scores)
    for r, i in enumerate(order, start=1):
        ranks[i] = r
    return ranks


def search(
    ex: DenialExtraction,
    k: int = 8,
    *,
    mode: str = "hybrid",
    index: Optional[Index] = None,
    rrf_k: int = 5,
    substantive_only: bool = True,
) -> list[RetrievedPassage]:
    """Rank passages that bear on the plan's stated reason.

    mode: hybrid | bm25 | char | facet (single signals are kept for the ablation in the eval).
    Process passages (filing, deadlines, expedited review) are skipped by default because the
    rules engine attaches them to every case.
    """
    idx = index or load_index()
    q = query_for(ex)
    signals = {
        "bm25": idx.bm25(q),
        "char": idx.char_cosine(q),
        "facet": idx.facet(facets_for(ex)),
    }
    if mode == "hybrid":
        # Tuned on the dev split only (grid over weights and rrf_k); BM25 got weight 0 there.
        weights = {"bm25": 0.0, "char": 1.0, "facet": 3.0}
        fused = [0.0] * len(idx.passages)
        for name, scores in signals.items():
            for i, r in enumerate(_ranks(scores)):
                fused[i] += weights[name] / (rrf_k + r)
        scores = fused
    else:
        scores = signals[mode]
    cand = [i for i, p in enumerate(idx.passages) if not (substantive_only and is_process(p))]
    order = sorted(cand, key=lambda i: (-scores[i], i))[:k]
    return [RetrievedPassage(passage=idx.passages[i], score=round(scores[i], 5), rank=r)
            for r, i in enumerate(order, start=1)]
