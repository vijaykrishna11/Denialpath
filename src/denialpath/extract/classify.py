"""Map a plan's stated denial reason to a reason category.

Order matters: the more specific categories are tested before the generic "not medically necessary",
because plans often mention medical necessity while giving a narrower reason.
"""
from __future__ import annotations

import re

from denialpath.extract.ocr import tolerant
from denialpath.models import ReasonCategory

RULES: list[tuple[ReasonCategory, list[str]]] = [
    (ReasonCategory.lower_level_of_care, [
        r"lower level of care", r"less intensive", r"can be (?:safely )?(?:provided|met|furnished) (?:in|at|by|with)",
        r"\binstead\b", r"(?:do|does) not (?:require|need) this level of care", r"level of care",
    ]),
    (ReasonCategory.insufficient_information, [
        r"did not receive", r"not (?:been )?received", r"incomplete", r"missing", r"additional information",
        r"(?:did|does) not include the information", r"not enough information", r"insufficient (?:documentation|information)",
        r"unable to (?:review|make a decision)",
    ]),
    (ReasonCategory.internal_criteria_not_met, [
        r"clinical criteria", r"medical policy", r"clinical policy", r"coverage guideline", r"internal (?:criteria|policy|guideline)",
        r"\bguideline\b", r"\bUM-\d+",
    ]),
    (ReasonCategory.out_of_network, [r"out[- ]of[- ]network", r"not in (?:our|the plan's|your plan's) network", r"non-?participating"]),
    (ReasonCategory.not_covered_benefit, [
        r"not a covered (?:benefit|service)", r"\bexcluded\b", r"(?:does|do) not cover", r"not covered (?:under|by)",
        r"\bexclusion\b",
    ]),
    (ReasonCategory.not_medically_necessary, [
        r"medically necessary", r"medical necessity", r"reasonable and necessary", r"not necessary",
    ]),
]
_COMPILED = [(cat, [re.compile(p, re.IGNORECASE) for p in pats]) for cat, pats in RULES]

_COMPILED_OCR = [(cat, [re.compile(tolerant(p), re.IGNORECASE) for p in pats]) for cat, pats in RULES]


def classify_reason(reason: str) -> tuple[ReasonCategory, float]:
    if not reason:
        return ReasonCategory.other, 0.0
    for cat, pats in _COMPILED:
        if any(p.search(reason) for p in pats):
            return cat, 0.85
    # Second pass for scanned text; lower confidence because the match is looser.
    for cat, pats in _COMPILED_OCR:
        if any(p.search(reason) for p in pats):
            return cat, 0.6
    return ReasonCategory.other, 0.3
