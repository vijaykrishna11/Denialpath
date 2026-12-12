"""Build a cited reconsideration request from the extraction, the deadline result and retrieved passages.

The draft is assembled from fixed sentence templates. Nothing here invents a clinical fact:
anything the letter and the rules can't supply is left as a visible [[BLANK: ...]] for the
member or their doctor to fill in. Every sentence that states a rule carries the ids of the
passages or rules it rests on, and the verifier checks them.
"""
from __future__ import annotations

import re
from typing import Optional

from denialpath.models import (
    DeadlineResult,
    DenialExtraction,
    Draft,
    DraftSentence,
    ItemType,
    ReasonCategory,
    RetrievedPassage,
)
from denialpath.rules.engine import _d

LETTER = "LETTER"


def blank(what: str) -> str:
    return f"[[BLANK: {what}]]"


# One argument sentence (and an optional follow-up blank) for each substantive passage.
# The sentence restates the passage in plain words and names its citation.
ARGUMENTS: dict[str, tuple[str, Optional[str]]] = {
    "MA-NCD": (
        "Medicare Advantage plans must follow Medicare's national coverage determinations (42 CFR 422.101(b)(1)).",
        "any national or local coverage determination that applies to this service",
    ),
    "MA-TM-RULES": (
        "Medicare Advantage plans must use the same coverage criteria as Traditional Medicare when deciding "
        "whether a service is covered (42 CFR 422.101(b)(2)).",
        None,
    ),
    "MA-INTERNAL-WHEN": (
        "A plan may use its own internal coverage criteria only when Medicare's own rules do not fully establish "
        "the criteria (42 CFR 422.101(b)(6)).",
        None,
    ),
    "MA-INTERNAL-PUBLIC": (
        "When a plan uses internal coverage criteria, it must make them publicly accessible, together with a summary "
        "of the evidence behind them (42 CFR 422.101(b)(6)(ii)). Please send me the criteria used in this decision.",
        None,
    ),
    "MA-REVIEWER": (
        "A denial based on medical necessity must be reviewed by a physician or other appropriate health care "
        "professional with expertise in the field of medicine appropriate to the services (42 CFR 422.566(d)). "
        "Please tell me who reviewed this request and their specialty.",
        None,
    ),
    "MA-PA-PURPOSE": (
        "A plan may use prior authorization only to confirm the diagnoses or other medical criteria that support "
        "coverage (42 CFR 422.138(b)).",
        None,
    ),
    "MA-PA-COURSE": (
        "An approved prior authorization for a course of treatment must stay valid for as long as it is medically "
        "necessary to avoid disruptions in care (42 CFR 422.112(b)(8)).",
        "whether this care was already approved or under way, and when it started",
    ),
    "MA-NOTICE-CONTENT": (
        "A written denial notice must state the specific reasons for the denial (42 CFR 422.568(e)).",
        "which part of the reason in the notice is unclear or missing",
    ),
    "SNF-SKILLED": (
        "Skilled nursing and skilled rehabilitation services are services ordered by a physician that require the "
        "skills of professional personnel such as registered nurses or therapists (42 CFR 409.31(a)).",
        None,
    ),
    "SNF-LEVEL": (
        "Skilled nursing facility coverage applies when a person needs skilled nursing or skilled rehabilitation "
        "services on a daily basis (42 CFR 409.31(b)).",
        "the skilled services the doctor says are needed each day",
    ),
    "IRF-DISCIPLINES": (
        "Inpatient rehabilitation facility care is reasonable and necessary when the patient is expected to need "
        "active and ongoing intervention from multiple therapy disciplines (42 CFR 412.622(a)(3)(i)).",
        "which therapies are needed (for example physical, occupational or speech therapy)",
    ),
    "IRF-INTENSITY": (
        "The patient must generally need, and be able to take part in, an intensive rehabilitation program "
        "(42 CFR 412.622(a)(3)(ii)).",
        "how much therapy the doctor expects the patient can take part in each day",
    ),
    "IRF-SUPERVISION": (
        "The patient must require supervision by a rehabilitation physician and an interdisciplinary team "
        "approach (42 CFR 412.622(a)(3)(iii)-(iv), (a)(5)).",
        None,
    ),
    "IRF-DOCS": (
        "The medical record must contain a comprehensive preadmission screening reviewed by a rehabilitation "
        "physician (42 CFR 412.622(a)(4)).",
        "whether the preadmission screening was sent to the plan",
    ),
    "HH-QUALIFY": (
        "Home health services are covered when the person is confined to the home, is under the care of a "
        "physician who establishes the plan of care, and needs at least one qualifying skilled service "
        "(42 CFR 409.42).",
        "why leaving home is difficult and which skilled service is needed",
    ),
    "MA-OD-SCOPE": (
        "A plan's decision about the type or level of services is an organization determination that can be "
        "appealed (42 CFR 422.566(b)).",
        None,
    ),
}

REASON_FOLLOWUP = {
    ReasonCategory.insufficient_information: "the records or doctor's letter that will be sent with this request",
    ReasonCategory.out_of_network: "why an in-network provider can't provide this care, if that applies",
    ReasonCategory.not_covered_benefit: "why you believe this service is a covered benefit under your plan",
    ReasonCategory.lower_level_of_care: "why the lower level of care the plan suggested would not meet your needs",
}


def _field(value: Optional[str], what: str) -> str:
    return value.strip().rstrip(".") if value else blank(what)


def _first_person(phrase: str) -> str:
    """The notice speaks to the member ("your discharge"); the letter speaks as the member."""
    phrase = re.sub(r"\byour\b", "my", phrase)
    phrase = re.sub(r"\bYour\b", "My", phrase)
    return re.sub(r"\byou\b", "me", phrase)


def build_draft(
    ex: DenialExtraction,
    dl: Optional[DeadlineResult],
    passages: list[RetrievedPassage],
    *,
    expedited: bool = False,
    max_arguments: int = 4,
) -> Draft:
    s: list[DraftSentence] = []

    def add(text: str, cites: list[str], kind: str = "claim") -> None:
        s.append(DraftSentence(text=text, citations=cites, kind=kind))

    plan = _field(ex.plan_name.value, "plan name")
    member = _field(ex.member_name.value, "member name")
    service = _first_person(_field(ex.service_denied.value, "the service that was denied"))
    notice = ex.get_date("notice_date")
    notice_txt = _d(notice) if notice else blank("date on the denial notice")
    kind_word = "expedited (fast) reconsideration" if expedited else "reconsideration"

    add(f"To: {plan}, Appeals Department", [LETTER] if ex.plan_name.value else [], "boilerplate")
    add(f"From: {member}, member ID {blank('member ID from your plan card')}",
        [LETTER] if ex.member_name.value else [], "boilerplate")
    add(f"Date sent: {blank('the date you send this request')}", [], "blank")
    add(f"Request for {kind_word}", [], "boilerplate")

    add(f"I am asking {plan} to reconsider its decision dated {notice_txt} denying {service}.",
        [LETTER], "request")
    if ex.stated_reason.value:
        add(f'The notice gives this reason: "{ex.stated_reason.value.strip()}"', [LETTER])
    else:
        add(f"The notice gives this reason: {blank('the reason written in the denial notice')}", [], "blank")

    if dl is not None:
        if dl.is_late:
            add("The filing deadline has passed, and I ask the plan to extend the time for filing for good cause "
                "(42 CFR 422.582(c)).", ["MA-RECON-LATE", "RULE:MA-RECON-GOOD-CAUSE"])
            add(f"The reason it is late: {blank('why the request could not be filed on time')}", [], "blank")
        else:
            add("This request is filed within the 60 days allowed after receipt of the notice "
                "(42 CFR 422.582(b)).", ["MA-RECON-DEADLINE", "RULE:MA-RECON-FILING"])

    # Substantive arguments: highest-ranked retrieved passages we have a sentence for.
    used = 0
    for rp in passages:
        if used >= max_arguments:
            break
        arg = ARGUMENTS.get(rp.passage.id)
        if not arg:
            continue
        sentence, follow = arg
        claim, _, ask = sentence.partition(" Please ")
        add(claim, [rp.passage.id])
        if ask:
            add("Please " + ask, [], "ask")  # a request to the plan, not a statement of law
        if follow:
            add(f"In my case: {blank(follow)}", [], "blank")
        used += 1

    cat = ex.reason_category.value
    if cat in REASON_FOLLOWUP:
        add(f"{blank(REASON_FOLLOWUP[cat])}", [], "blank")
    add(f"My doctor's view of why I need {service}: "
        f"{blank('what your doctor says about why this care is needed; ask them for a letter')}", [], "blank")

    if expedited:
        if dl is not None and dl.expedited_available:
            add("I am asking for an expedited decision because applying the standard timeframe could seriously "
                "jeopardize my life, health or ability to regain maximum function (42 CFR 422.584(c)).",
                ["MA-EXPEDITED", "RULE:MA-RECON-EXPEDITED"])
            add(f"Why waiting would harm my health: {blank('your doctor can state this, and a doctor’s request must be expedited')}",
                [], "blank")
        # an expedited request on a payment denial is not allowed; the summary explains it

    add(f"Enclosed: {blank('copy of the denial notice, and any records or doctor’s letter')}", [], "blank")
    add(f"Signature: {blank('your signature')}", [], "blank")
    add(member, [LETTER] if ex.member_name.value else [], "boilerplate")

    text = "\n".join(x.text for x in s)
    blanks = [x.text for x in s if "[[BLANK:" in x.text]
    return Draft(sentences=s, blanks=blanks, text=text)


def build_summary(dl: Optional[DeadlineResult], ex: DenialExtraction) -> list[DraftSentence]:
    """Plain-language notes for the member, outside the letter. Every line is cited."""
    out: list[DraftSentence] = []
    if dl is None:
        out.append(DraftSentence(
            text="I couldn't find the date on the notice, so I can't work out the deadline. "
                 "Check the date printed on the letter.", citations=[], kind="blank"))
        return out
    if dl.is_late:
        out.append(DraftSentence(
            text=f"The usual deadline was {_d(dl.filing_deadline)}, which has passed. You can still file and explain "
                 "why it is late; the plan may accept it for good cause.",
            citations=["RULE:MA-RECON-FILING", "RULE:MA-RECON-GOOD-CAUSE", "MA-RECON-LATE"]))
    else:
        left = f", {dl.days_left} days from today" if dl.days_left is not None else ""
        out.append(DraftSentence(
            text=f"File your reconsideration request with the plan by {_d(dl.filing_deadline)}{left}. That is 60 days after the notice is presumed received on "
                 f"{_d(dl.presumed_receipt_date)}, 5 days after the date on the notice.",
            citations=["RULE:MA-RECON-FILING", "MA-RECON-DEADLINE", "CMS-PARTC-RECON"]))
    if dl.expedited_available:
        out.append(DraftSentence(
            text="You or any physician can ask for an expedited (fast) decision if the standard timeframe could "
                 f"seriously jeopardize your life or health. The plan must then decide within {dl.plan_decision_expedited}.",
            citations=["RULE:MA-RECON-EXPEDITED", "RULE:MA-RECON-TIMEFRAMES", "MA-EXPEDITED"]))
    else:
        out.append(DraftSentence(
            text="A fast (expedited) appeal isn't available for a payment denial.",
            citations=["RULE:MA-RECON-EXPEDITED", "MA-EXPEDITED"]))
    out.append(DraftSentence(
        text=f"For a standard request the plan has {dl.plan_decision_standard} to decide.",
        citations=["RULE:MA-RECON-TIMEFRAMES", "MA-RECON-TIMEFRAMES"]))
    out.append(DraftSentence(
        text="If the plan keeps its denial, it must send your case to an independent review entity on its own; "
             "you don't file a separate request for that.",
        citations=["RULE:MA-IRE-AUTO-FORWARD", "MA-IRE"]))
    if dl.initial_decision_late:
        out.append(DraftSentence(
            text=f"The plan's first decision was due by {_d(dl.initial_decision_due)}, and the notice is dated later. "
                 "A late decision can itself be appealed.",
            citations=["RULE:MA-OD-TIMEFRAMES", "MA-OD-LATE"]))
    return out
