"""Layout-independent field finding: read "label: value" lines, whatever the separator.

Denial notices put the same facts under many labels ("Beneficiary's name", "Enrollee |",
"MEMBER NAME", "Covered person    ..."). Rather than list every label, this module splits each
line into a label and a value, then decides which field a label is about from the words in it.
The rules extractor tries these label-value pairs first and falls back to sentence patterns.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

# label, then ":" or "|" or "#" or a run of 2+ spaces, then the value.
LINE_RE = re.compile(
    r"^[ \t]*(?P<label>[A-Za-z][A-Za-z'’/&().\- ]{0,40}?)[ \t]*(?::|\||#|[ \t]{2,})[ \t]*(?P<value>[^\n]*)$",
    re.MULTILINE,
)
# A line that is only a label ending in ":" (the value is on the next line).
LABEL_ONLY_RE = re.compile(r"^[ \t]*(?P<label>[A-Za-z][^\n:]{2,120}):[ \t]*$", re.MULTILINE)


@dataclass
class Pair:
    label: str
    value: str
    start: int  # offset of the value in the letter
    end: int


def pairs(text: str) -> list[Pair]:
    out: list[Pair] = []
    for m in LINE_RE.finditer(text):
        label = m.group("label").strip()
        value = m.group("value")
        if not value.strip() or label.lower().startswith(("dr", "http")):
            continue
        s = m.start("value")
        e = m.end("value")
        while e > s and text[e - 1] in " \t\r":
            e -= 1
        out.append(Pair(label, text[s:e], s, e))
    for m in LABEL_ONLY_RE.finditer(text):
        nxt = re.compile(r"\n[ \t]*([^\n]+)").match(text, m.end())
        if not nxt:
            continue
        s, e = nxt.start(1), nxt.end(1)
        while e > s and text[e - 1] in " \t\r":
            e -= 1
        out.append(Pair(m.group("label").strip(), text[s:e], s, e))
    out.sort(key=lambda p: p.start)
    return out


def _has(label: str, *words: str) -> bool:
    return any(re.search(rf"\b{w}(?:s|d|ed|'s)?\b", label) for w in words)


def field_for(label: str) -> Optional[tuple[str, int]]:
    """Map a label to (field, specificity). Higher specificity wins when several labels match."""
    lab = label.lower().replace("’", "'")
    if _has(lab, "received", "submitted", "request date", "date of request", "date requested"):
        return ("request_received_date", 3) if _has(lab, "date", "received", "submitted") else None
    if _has(lab, "date", "dated", "issued", "mailed", "sent"):
        spec = 3 if _has(lab, "notice", "letter", "decision", "determination", "issued", "mailed") else 2
        return ("notice_date", spec)
    if _has(lab, "reason", "why", "rationale", "explanation", "basis", "because"):
        return ("stated_reason", 3 if _has(lab, "denial", "decision", "because") else 2)
    servicey = _has(lab, "service", "item", "procedure", "drug", "what was requested", "not approved")
    if not servicey and _has(lab, "provider", "physician", "doctor", "prescriber", "requestor",
                                  "requested by", "ordering", "referring"):
        return ("requesting_provider", 2)
    if _has(lab, "status", "decision", "determination", "outcome", "result"):
        return None  # the value is "Denied" / "Not approved"
    if _has(lab, "id", "number", "plan", "group", "phone", "fax", "subject", "from", "health plan"):
        return None
    if _has(lab, "name", "member", "enrollee", "beneficiary", "patient", "covered person", "to", "re"):
        return ("member_name", 3 if _has(lab, "name") else 2)
    if _has(lab, "service", "item", "procedure", "drug", "requested", "request", "not approved", "denied", "care"):
        return ("service_denied", 3 if _has(lab, "service", "item", "procedure", "drug") else 2)
    return None


def best_pairs(text: str) -> dict[str, Pair]:
    found: dict[str, tuple[int, int, Pair]] = {}
    for i, p in enumerate(pairs(text)):
        f = field_for(p.label)
        if not f:
            continue
        name, spec = f
        # higher specificity first, then the earlier line
        if name not in found or spec > found[name][0]:
            found[name] = (spec, -i, p)
    return {k: v[2] for k, v in found.items()}
