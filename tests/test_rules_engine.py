"""Deadline cases worked out by hand from 42 CFR 422.582(b): receipt is presumed 5 days after the
notice date, and the request is due 60 days after receipt (65 days after the notice date)."""
from datetime import date

import pytest

from denialpath.models import ItemType
from denialpath.rules.engine import compute_deadlines, load_ruleset


@pytest.mark.parametrize(
    "notice, receipt, deadline",
    [
        (date(2026, 1, 25), date(2026, 1, 30), date(2026, 3, 31)),   # through a 28-day February
        (date(2026, 12, 29), date(2027, 1, 3), date(2027, 3, 4)),    # across a year boundary
        (date(2027, 12, 31), date(2028, 1, 5), date(2028, 3, 5)),    # through a 29-day February (2028)
        (date(2026, 12, 31), date(2027, 1, 5), date(2027, 3, 6)),    # same dates, non-leap year
        (date(2026, 2, 26), date(2026, 3, 3), date(2026, 5, 2)),     # receipt crosses into March
    ],
)
def test_filing_deadline(notice, receipt, deadline):
    r = compute_deadlines(notice)
    assert r.presumed_receipt_date == receipt
    assert r.filing_deadline == deadline
    assert (r.filing_deadline - r.notice_date).days == 65


def test_days_left_and_late():
    r = compute_deadlines(date(2026, 1, 25), today=date(2026, 3, 31))
    assert r.days_left == 0 and not r.is_late
    r = compute_deadlines(date(2026, 1, 25), today=date(2026, 4, 1))
    assert r.days_left == -1 and r.is_late
    assert any(c.rule_id == "MA-RECON-GOOD-CAUSE" for c in r.citations)


def test_earlier_actual_receipt_shortens_deadline():
    r = compute_deadlines(date(2026, 1, 25), actual_receipt_date=date(2026, 1, 27))
    assert r.filing_deadline == date(2026, 3, 28)


def test_later_actual_receipt_is_only_explained():
    r = compute_deadlines(date(2026, 1, 25), actual_receipt_date=date(2026, 2, 10))
    assert r.filing_deadline == date(2026, 3, 31)
    assert any("April 11, 2026" in e for e in r.explanations)


def test_timeframes_by_item_type():
    service = compute_deadlines(date(2026, 3, 1), ItemType.service)
    assert service.plan_decision_standard.startswith("30 calendar days")
    assert service.plan_decision_expedited == "72 hours"
    assert service.expedited_available
    drug = compute_deadlines(date(2026, 3, 1), ItemType.part_b_drug)
    assert drug.plan_decision_standard.startswith("7 calendar days")
    assert "may not extend" in drug.extension_allowed
    pay = compute_deadlines(date(2026, 3, 1), ItemType.payment)
    assert pay.plan_decision_standard.startswith("60 calendar days")
    assert not pay.expedited_available and pay.plan_decision_expedited is None


def test_initial_decision_due_uses_2026_prior_auth_rule():
    r = compute_deadlines(date(2026, 1, 15), request_received_date=date(2026, 1, 2))
    assert r.initial_decision_due == date(2026, 1, 9)
    assert r.initial_decision_late is True


def test_initial_decision_due_before_2026_was_14_days():
    r = compute_deadlines(date(2025, 12, 10), request_received_date=date(2025, 12, 1))
    assert r.initial_decision_due == date(2025, 12, 15)
    assert r.initial_decision_late is False


def test_part_b_drug_initial_decision_is_72_hours():
    r = compute_deadlines(date(2026, 3, 5), ItemType.part_b_drug, request_received_date=date(2026, 3, 1))
    assert r.initial_decision_due == date(2026, 3, 4)
    assert r.initial_decision_late is True


def test_every_result_is_versioned_and_cited():
    r = compute_deadlines(date(2026, 3, 1), today=date(2026, 3, 2), request_received_date=date(2026, 2, 20))
    assert r.ruleset_version == load_ruleset()["version"]
    ids = {c.rule_id for c in r.citations}
    assert {"MA-RECON-FILING", "MA-RECON-EXPEDITED", "MA-RECON-TIMEFRAMES", "MA-IRE-AUTO-FORWARD",
            "MA-OD-TIMEFRAMES"} <= ids
    assert all(c.source_url.startswith("https://") for c in r.citations)
