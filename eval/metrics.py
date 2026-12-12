"""Scoring helpers for the evaluation harness."""
from __future__ import annotations

import math
import re
from typing import Iterable, Optional

EXACT_FIELDS = ["plan_name", "member_name", "notice_date", "request_received_date", "item_type",
                "reason_category", "requesting_provider"]
FUZZY_FIELDS = ["service_denied", "stated_reason"]
FIELDS = EXACT_FIELDS[:3] + ["request_received_date", "service_denied", "item_type", "reason_category",
                             "stated_reason", "requesting_provider"]
FIELDS = list(dict.fromkeys(FIELDS))
FUZZY_THRESHOLD = 0.8


def norm(s: Optional[str]) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower()).rstrip(".")


def tokens(s: Optional[str]) -> list[str]:
    return re.findall(r"[a-z0-9]+", (s or "").lower())


def token_f1(pred: Optional[str], gold: Optional[str]) -> float:
    p, g = tokens(pred), tokens(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    common = 0
    gc = {}
    for t in g:
        gc[t] = gc.get(t, 0) + 1
    for t in p:
        if gc.get(t, 0) > 0:
            common += 1
            gc[t] -= 1
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def field_correct(field: str, pred: Optional[str], gold: Optional[str]) -> bool:
    if field in FUZZY_FIELDS:
        return token_f1(pred, gold) >= FUZZY_THRESHOLD
    return norm(pred) == norm(gold)


def recall_at_k(ranked: list[str], relevant: Iterable[str], k: int) -> float:
    rel = set(relevant)
    if not rel:
        return 1.0
    return len(rel & set(ranked[:k])) / len(rel)


def mrr(ranked: list[str], relevant: Iterable[str]) -> float:
    rel = set(relevant)
    for i, pid in enumerate(ranked, start=1):
        if pid in rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: Iterable[str], k: int) -> float:
    rel = set(relevant)
    dcg = sum(1.0 / math.log2(i + 1) for i, pid in enumerate(ranked[:k], start=1) if pid in rel)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(rel), k) + 1))
    return dcg / ideal if ideal else 1.0
