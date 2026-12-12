"""End-to-end: letter text -> extraction -> deadlines -> retrieval -> cited draft -> verification."""
from __future__ import annotations

from datetime import date
from typing import Optional

from denialpath.draft.drafter import build_draft, build_summary
from denialpath.draft.verify import check_sentence, verify_draft
from denialpath.extract import extract
from denialpath.models import ItemType, PipelineResult
from denialpath.retrieval.search import search
from denialpath.rules.engine import compute_deadlines


def run(
    letter: str,
    *,
    today: Optional[date] = None,
    extractor: Optional[str] = None,
    expedited: bool = False,
    actual_receipt_date: Optional[date] = None,
    k: int = 8,
) -> PipelineResult:
    ex = extract(letter, extractor)
    notice = ex.get_date("notice_date")
    dl = None
    if notice is not None:
        item = ex.item_type.value or ItemType.service
        dl = compute_deadlines(
            notice,
            item,
            today=today,
            actual_receipt_date=actual_receipt_date,
            request_received_date=ex.get_date("request_received_date"),
        )
    passages = search(ex, k=k)
    draft = build_draft(ex, dl, passages, expedited=expedited)
    draft, _ = verify_draft(draft, letter=letter, ex=ex, dl=dl)
    summary = [x for x in build_summary(dl, ex)
               if check_sentence(x, letter=letter, ex=ex, dl=dl).ok]
    return PipelineResult(extraction=ex, deadline=dl, passages=passages, draft=draft,
                          summary=summary, safety_flags=list(ex.warnings))
