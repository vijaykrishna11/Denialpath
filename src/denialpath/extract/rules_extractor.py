"""Deterministic extractor: label and sentence patterns over the letter text.

Every value it returns carries the character span it came from, so the UI can highlight the source
and the drafter can quote the letter exactly. It is the offline baseline the LLM extractor is
measured against, and the fallback when no model is configured.
"""
from __future__ import annotations

import re
from typing import Optional

from denialpath.extract.classify import classify_reason
from denialpath.extract.dates import find_dates
from denialpath.extract.safety import neutralize
from denialpath.models import DenialExtraction, Evidence, Extracted, ItemType

FLAGS = re.IGNORECASE | re.MULTILINE

NOTICE_DATE_LABELS = [
    r"date of notice", r"notice date", r"date of this notice", r"decision date", r"letter date",
    r"date of decision", r"^\s*date",
]
RECEIVED_PATTERNS = [
    r"request received", r"submitted", r"date received", r"received (?:your|a|the) request[^\n]{0,80}?\bon\b",
    r"received on",
]
NAME_LABELS = [
    r"beneficiary name", r"enrollee name", r"member name", r"patient name", r"^\s*name", r"enrollee",
    r"patient", r"member", r"notice is for", r"^\s*to", r"dear",
]
SERVICE_PATTERNS = [
    r"(?:service|item)s?\s*/\s*(?:service|item)s?\s+requested\s*:",
    r"items?/services? not approved\s*:",
    r"(?:service|item) requested\s*:",
    r"^\s*request(?:ed service)?\s*:",
    r"medical coverage you or your doctor asked for\s*:",
    r"prior authorization request for",
    r"asked us to approve",
    r"sent us for",
    r"request (?:from [^\n]{0,60}? )?for",
]
# Where a service name ends and the plan's decision or reason begins, in running text.
CLAUSE_END = (r"|,?\s+(?:and|but)\s+(?:we\s+)?(?:have\s+)?(?:decided|denied|determined|cannot|can't|are unable)\b"
              r"|,?\s+(?:because|since|as)\s+(?:we|the|this|your|our|it)\b"
              r"|,\s+which\s+(?:we|was|is)\b")
REASON_PATTERNS = [
    r"reason for (?:denial|our decision|the denial)\s*:",
    r"why we (?:said no|denied (?:this|your) request)\s*:",
    r"rationale\s*:", r"explanation\s*:", r"^\s*reason\s*:",
    r"we denied this request because", r"this request because", r"because",
]
_CAPWORD = r"[A-Z][A-Za-z'&\-]*"
PLAN_RE = re.compile(
    r"(?<![A-Za-z])((?:" + _CAPWORD + r"[ \t]+){0,5}(?:Advantage|Medicare|Senior|Health|ADVANTAGE|MEDICARE|SENIOR|HEALTH)"
    r"(?:[ \t]+" + _CAPWORD + r"){0,4}(?:[ \t]+\((?:HMO|PPO|HMO-POS|PFFS|SNP|MSA)\))?)"
)
PLAN_TYPE_RE = re.compile(r"(?:\((?:HMO|PPO|HMO-POS|PFFS|SNP|MSA)\)|\b(?:HMO|PPO)\b)$")
PLAN_STOP = re.compile(r"^(?:your|the|this|our|a|dear|to|from|re|subject)\b", re.I)
PROVIDER_RE = re.compile(r"\bDr\.\s+[A-Z][a-z]+(?:\s+[A-Z]\.)?\s+[A-Z][a-zA-Z'\-]+")
PERSON_RE = re.compile(r"([A-Z][a-z]+(?:[ \t]+[A-Z]\.)?[ \t]+[A-Z][a-zA-Z'\-]+)")


def _ev(text: str, start: int, end: int) -> Evidence:
    return Evidence(start=start, end=end, text=text[start:end])


def _first_label(text: str, labels: list[str]) -> Optional[re.Match]:
    best = None
    for lab in labels:
        m = re.search(lab, text, FLAGS)
        if m and (best is None or labels.index(lab) < labels.index(best[0])):
            best = (lab, m)
            break  # labels are in priority order
    return best[1] if best else None


def _date_after_labels(text: str, labels: list[str], window: int = 60) -> Optional[tuple]:
    for lab in labels:
        for m in re.finditer(lab, text, FLAGS):
            for d, s, e in find_dates(text, m.end(), min(len(text), m.end() + window)):
                return d, s, e
    return None


def _sentence_end(text: str, start: int, limit: int = 400) -> int:
    """End of the sentence or line that starts at `start` (keeps a final period)."""
    seg = text[start:start + limit]
    m = re.search(r"(?<!\bDr)(?<!\bvs)\.(?=\s|$)|\n\s*\n|\n(?=[A-Z][A-Za-z /#]{1,40}:)", seg)
    if not m:
        nl = seg.find("\n")
        return start + (nl if nl >= 0 else len(seg))
    return start + m.end() if m.group(0) == "." else start + m.start()


def _clean_span(text: str, s: int, e: int) -> tuple[int, int]:
    while s < e and text[s] in " \t:\n":
        s += 1
    while e > s and text[e - 1] in " \t\n":
        e -= 1
    return s, e


def extract_plan(text: str) -> Extracted:
    """Prefer a capitalized phrase that ends in a plan type such as (HMO) or PPO; else the first plan-like phrase."""
    candidates = []
    for m in PLAN_RE.finditer(text):
        s, e = m.start(1), m.end(1)
        words = text[s:e].split()
        # Drop leading words like "Your" / "The" that are capitalized only because they start a sentence.
        while words and PLAN_STOP.match(words[0]):
            s = text.index(words[1], s + len(words[0])) if len(words) > 1 else e
            words = words[1:]
        name = text[s:e]
        if len(words) < 2 or re.search(r"\b(?:part b|member services|coverage determination)\b", name, re.I):
            continue
        typed = bool(PLAN_TYPE_RE.search(name))
        candidates.append((0 if typed else 1, s, e))
    if not candidates:
        return Extracted()
    _, s, e = min(candidates)
    return Extracted(value=text[s:e], evidence=_ev(text, s, e), confidence=0.85 if PLAN_TYPE_RE.search(text[s:e]) else 0.6)


def extract_notice_date(text: str) -> Extracted:
    hit = _date_after_labels(text, NOTICE_DATE_LABELS)
    if hit:
        d, s, e = hit
        return Extracted(value=d.isoformat(), evidence=_ev(text, s, e), confidence=0.9)
    # Fall back to the first date in the letter (letterhead date).
    for d, s, e in find_dates(text):
        return Extracted(value=d.isoformat(), evidence=_ev(text, s, e), confidence=0.6)
    return Extracted()


def extract_received_date(text: str) -> Extracted:
    hit = _date_after_labels(text, RECEIVED_PATTERNS, window=200)
    if hit:
        d, s, e = hit
        return Extracted(value=d.isoformat(), evidence=_ev(text, s, e), confidence=0.8)
    return Extracted()


def extract_member(text: str) -> Extracted:
    for lab in NAME_LABELS:
        for m in re.finditer(lab + r"[ \t]*[:#]?[ \t]*", text, FLAGS):
            pm = PERSON_RE.match(text, m.end())
            if pm and not re.match(r"(?:Dr|Member|Services|Health|Plan)\b", pm.group(1)):
                return Extracted(value=pm.group(1), evidence=_ev(text, pm.start(1), pm.end(1)), confidence=0.85)
    return Extracted()


def extract_service(text: str) -> Extracted:
    for pat in SERVICE_PATTERNS:
        m = re.search(pat, text, FLAGS)
        if not m:
            continue
        start = m.end()
        end = _sentence_end(text, start)
        s, e = _clean_span(text, start, end)
        # Trim a trailing period and trailing connector clauses ("on <date>", ". After...")
        val = text[s:e]
        cut = re.search(r"\s+on\s+[A-Z0-9][^,]{0,25}\d{4}|\.\s*$" + CLAUSE_END, val)
        if cut:
            e = s + cut.start()
        s, e = _clean_span(text, s, e)
        if e - s >= 3:
            return Extracted(value=text[s:e], evidence=_ev(text, s, e), confidence=0.8)
    return Extracted()


def extract_reason(text: str) -> Extracted:
    for pat in REASON_PATTERNS:
        m = re.search(pat, text, FLAGS)
        if not m:
            continue
        start = m.end()
        end = _sentence_end(text, start)
        s, e = _clean_span(text, start, end)
        if e - s >= 8:
            return Extracted(value=text[s:e], evidence=_ev(text, s, e), confidence=0.8)
    return Extracted()


def extract_provider(text: str) -> Extracted:
    m = PROVIDER_RE.search(text)
    if m:
        return Extracted(value=m.group(0), evidence=_ev(text, m.start(), m.end()), confidence=0.8)
    return Extracted()


def infer_item_type(text: str, service: Extracted) -> Extracted:
    hay = service.value or ""
    m = re.search(r"part b drug", hay, re.I) or (re.search(r"part b drug", text, re.I) if not hay else None)
    if m:
        return Extracted(value=ItemType.part_b_drug.value, evidence=service.evidence, confidence=0.85)
    if re.search(r"\b(?:payment|reimbursement) (?:for|request)\b|\bclaim for\b", text, re.I) and not re.search(
        r"prior authorization|approve|asked for", text, re.I
    ):
        return Extracted(value=ItemType.payment.value, confidence=0.6)
    return Extracted(value=ItemType.service.value, confidence=0.7)


def extract(text: str) -> DenialExtraction:
    clean, flags = neutralize(text)
    out = DenialExtraction(extractor="rules")
    out.plan_name = extract_plan(clean)
    out.notice_date = extract_notice_date(clean)
    out.request_received_date = extract_received_date(clean)
    out.member_name = extract_member(clean)
    out.service_denied = extract_service(clean)
    out.stated_reason = extract_reason(clean)
    out.requesting_provider = extract_provider(clean)
    out.item_type = infer_item_type(clean, out.service_denied)
    cat, conf = classify_reason(out.stated_reason.value or "")
    out.reason_category = Extracted(value=cat.value, evidence=out.stated_reason.evidence, confidence=conf)
    # Evidence must point at the original text; neutralize() kept offsets, so re-slice from it.
    for field in ("plan_name", "notice_date", "request_received_date", "member_name", "service_denied",
                  "stated_reason", "requesting_provider"):
        ex: Extracted = getattr(out, field)
        if ex.evidence:
            ex.evidence.text = text[ex.evidence.start:ex.evidence.end]
    out.warnings.extend(flags)
    for field in ("notice_date", "service_denied", "stated_reason"):
        if not getattr(out, field).value:
            out.warnings.append(f"Could not find the {field.replace('_', ' ')} in the letter; please enter it.")
    return out
