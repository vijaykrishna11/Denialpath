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
    notice_date: Optional[date] = None,
    k: int = 8,
) -> PipelineResult:
    """notice_date overrides the extracted date, for when the person corrects it."""
    ex = extract(letter, extractor)
    notice = notice_date or ex.get_date("notice_date")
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
    # Summary lines come straight from the rules engine, so a failed check is shown as a warning
    # rather than hiding the line: dropping the deadline would be worse than flagging it.
    summary = build_summary(dl, ex)
    flags = list(ex.warnings)
    for x in summary:
        c = check_sentence(x, letter=letter, ex=ex, dl=dl)
        if not c.ok:
            flags.append(f"Could not fully check this line against its sources: {x.text} ({'; '.join(c.problems)})")
    return PipelineResult(extraction=ex, deadline=dl, passages=passages, draft=draft,
                          summary=summary, safety_flags=flags)
