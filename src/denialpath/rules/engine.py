"""Deterministic deadline and appeal-path engine for Medicare Advantage pre-service denials.

No model is involved: every date comes from the versioned YAML ruleset next to this file, and every
result carries the rule ids and citations it used, so a reviewer can check each number by hand.
"""
from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import yaml

from denialpath.models import DeadlineResult, ItemType, RuleCitation

RULES_DIR = Path(__file__).parent
DEFAULT_RULESET = "ma_part_c_preservice.yaml"


@lru_cache(maxsize=8)
def load_ruleset(name: str = DEFAULT_RULESET) -> dict[str, Any]:
    with open(RULES_DIR / name, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    _validate(data)
    return data


def _validate(data: dict[str, Any]) -> None:
    required = {
        "reconsideration_filing",
        "good_cause_late_filing",
        "expedited_reconsideration",
        "reconsideration_timeframes",
        "independent_review",
        "initial_determination_timeframes",
    }
    missing = required - set(data.get("rules", {}))
    if missing:
        raise ValueError(f"ruleset is missing rules: {sorted(missing)}")
    for key, rule in data["rules"].items():
        for field in ("id", "citation", "source_url", "last_checked"):
            if field not in rule:
                raise ValueError(f"rule {key} is missing {field}")


def _d(d: date) -> str:
    """Format a date as e.g. March 5, 2026 (portable, no %-d)."""
    return f"{d:%B} {d.day}, {d.year}"


def _cite(rule: dict[str, Any], note: Optional[str] = None) -> RuleCitation:
    return RuleCitation(
        rule_id=rule["id"],
        citation=rule["citation"],
        source_url=rule["source_url"],
        last_checked=str(rule["last_checked"]),
        note=note,
    )


def _period_for(periods: list[dict[str, Any]], on: date) -> dict[str, Any]:
    for p in periods:
        start = date.fromisoformat(p["effective_from"]) if p.get("effective_from") else date.min
        end = date.fromisoformat(p["effective_to"]) if p.get("effective_to") else date.max
        if start <= on <= end:
            return p
    raise ValueError(f"no rule period covers {on.isoformat()}")


def compute_deadlines(
    notice_date: date,
    item_type: ItemType | str = ItemType.service,
    *,
    today: Optional[date] = None,
    actual_receipt_date: Optional[date] = None,
    request_received_date: Optional[date] = None,
    subject_to_prior_auth: bool = True,
    ruleset: str = DEFAULT_RULESET,
) -> DeadlineResult:
    """Compute the reconsideration deadline and appeal path.

    `filing_deadline` is the conservative date: if the person says they received the letter earlier
    than the presumed receipt date, the earlier date wins. A later actual receipt can extend the
    deadline only with evidence, so it is reported as an explanation, not used as the deadline.
    """
    rs = load_ruleset(ruleset)
    rules = rs["rules"]
    item = ItemType(item_type)
    explanations: list[str] = []
    citations: list[RuleCitation] = []

    # 1. Filing deadline (42 CFR 422.582(b)).
    filing = rules["reconsideration_filing"]
    presumed = notice_date + timedelta(days=filing["receipt_presumed_days_after_notice"])
    deadline = presumed + timedelta(days=filing["filing_days_after_receipt"])
    cross = filing.get("cross_check")
    if cross and notice_date + timedelta(days=cross["days_from_notice_date"]) != deadline:
        raise ValueError("ruleset cross-check failed: regulation and CMS page give different deadlines")
    explanations.append(
        f"Ask the plan for a reconsideration by {_d(deadline)}: "
        f"{filing['filing_days_after_receipt']} days after the letter is presumed received "
        f"({_d(presumed)}, {filing['receipt_presumed_days_after_notice']} days after the notice date)."
    )
    citations.append(_cite(filing))

    if actual_receipt_date is not None:
        actual_deadline = actual_receipt_date + timedelta(days=filing["filing_days_after_receipt"])
        if actual_deadline < deadline:
            explanations.append(
                f"You said the letter arrived on {_d(actual_receipt_date)}, so the safer deadline "
                f"is {_d(actual_deadline)}."
            )
            deadline = actual_deadline
        elif actual_deadline > deadline:
            explanations.append(
                f"You said the letter arrived on {_d(actual_receipt_date)}. With proof of that date the "
                f"deadline may run to {_d(actual_deadline)}, but filing by {_d(deadline)} avoids the question."
            )

    days_left = is_late = None
    if today is not None:
        days_left = (deadline - today).days
        is_late = days_left < 0
        if is_late:
            gc = rules["good_cause_late_filing"]
            explanations.append(
                "The usual deadline has passed. You can still file in writing and explain why it is late; "
                "the plan can accept it for good cause."
            )
            citations.append(_cite(gc))

    # 2. Expedited reconsideration (42 CFR 422.584).
    exp = rules["expedited_reconsideration"]
    expedited_available = item.value in exp["available_for"]
    if expedited_available:
        explanations.append(
            "A fast (expedited) reconsideration is available if waiting could seriously harm your health; "
            "if your doctor says so, the plan must expedite."
        )
    else:
        explanations.append("Fast (expedited) reconsideration does not apply to payment for care already received.")
    citations.append(_cite(exp))

    # 3. Plan decision timeframes (42 CFR 422.590).
    tf_rule = rules["reconsideration_timeframes"]
    tf = tf_rule["by_item_type"][item.value]
    standard = f"{tf['standard_days']} calendar days from when the plan receives your request"
    expedited = f"{tf['expedited_hours']} hours" if tf.get("expedited_hours") else None
    if tf.get("extension_days"):
        extension = f"The plan may extend its decision by up to {tf['extension_days']} calendar days in limited cases."
    elif tf.get("extension_days") == 0:
        extension = "The plan may not extend this timeframe."
    else:
        extension = "The regulation's extension rule covers requests for a service or item, not payment."
    citations.append(_cite(tf_rule))

    # 4. Next level (42 CFR 422.592).
    ire = rules["independent_review"]
    next_level = (
        "If the plan keeps the denial in whole or in part, it must send your case to the independent review "
        "entity automatically; you do not need to file again for that step."
    )
    citations.append(_cite(ire))

    # 5. Was the original decision on time? (42 CFR 422.568(b)), versioned by request date.
    initial_due = initial_late = None
    if request_received_date is not None:
        od = rules["initial_determination_timeframes"]
        period = _period_for(od["periods"], request_received_date)
        if item is ItemType.part_b_drug:
            initial_due = request_received_date + timedelta(days=period["part_b_drug_hours"] // 24)
        elif item is ItemType.service:
            key = "service_prior_auth_days" if subject_to_prior_auth else "service_other_days"
            initial_due = request_received_date + timedelta(days=period[key])
        if initial_due is not None:
            initial_late = notice_date > initial_due
            if initial_late:
                explanations.append(
                    f"The plan's decision was due by {_d(initial_due)} unless it extended the timeframe "
                    "in writing; a late decision is itself something you can appeal."
                )
            citations.append(_cite(od, note=f"period starting {period.get('effective_from') or 'earlier'}"))

    return DeadlineResult(
        ruleset_version=rs["version"],
        notice_date=notice_date,
        presumed_receipt_date=presumed,
        filing_deadline=deadline,
        days_left=days_left,
        is_late=bool(is_late),
        expedited_available=expedited_available,
        expedited_criteria=exp["criteria"].strip(),
        plan_decision_standard=standard,
        plan_decision_expedited=expedited,
        extension_allowed=extension,
        next_level=next_level,
        initial_decision_due=initial_due,
        initial_decision_late=initial_late,
        explanations=explanations,
        citations=citations,
    )
