"""Typed schemas shared by every pipeline stage."""
from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class ItemType(str, Enum):
    """What the plan denied. Drives which timeframes apply."""

    service = "service"  # a medical item or service (most prior-authorization denials)
    part_b_drug = "part_b_drug"  # a Medicare Part B drug (shorter timeframes)
    payment = "payment"  # payment for care already received (not prior auth, no expedited path)


class ReasonCategory(str, Enum):
    """Why the plan says it denied the request. Each category maps to different evidence."""

    not_medically_necessary = "not_medically_necessary"
    insufficient_information = "insufficient_information"
    lower_level_of_care = "lower_level_of_care"
    internal_criteria_not_met = "internal_criteria_not_met"
    not_covered_benefit = "not_covered_benefit"
    out_of_network = "out_of_network"
    other = "other"


class Evidence(BaseModel):
    """Where in the letter a value came from (character offsets into the letter text)."""

    start: int
    end: int
    text: str


class Extracted(BaseModel):
    """One extracted field: the value plus the letter text that supports it."""

    value: Optional[str] = None
    evidence: Optional[Evidence] = None
    confidence: float = 0.0


class DenialExtraction(BaseModel):
    """Structured view of a Medicare Advantage denial notice."""

    plan_name: Extracted = Field(default_factory=Extracted)
    member_name: Extracted = Field(default_factory=Extracted)
    notice_date: Extracted = Field(default_factory=Extracted)  # ISO date string
    request_received_date: Extracted = Field(default_factory=Extracted)  # ISO date, optional in letters
    service_denied: Extracted = Field(default_factory=Extracted)
    item_type: Extracted = Field(default_factory=Extracted)  # ItemType value
    reason_category: Extracted = Field(default_factory=Extracted)  # ReasonCategory value
    stated_reason: Extracted = Field(default_factory=Extracted)
    requesting_provider: Extracted = Field(default_factory=Extracted)
    warnings: list[str] = Field(default_factory=list)
    extractor: str = "rules"

    def get_date(self, field: str) -> Optional[date]:
        v = getattr(self, field).value
        return date.fromisoformat(v) if v else None


class RuleCitation(BaseModel):
    rule_id: str
    citation: str
    source_url: str
    last_checked: str
    note: Optional[str] = None


class DeadlineResult(BaseModel):
    """Output of the rules engine. Every number here comes from a versioned rule, never a model."""

    ruleset_version: str
    notice_date: date
    presumed_receipt_date: date
    filing_deadline: date
    days_left: Optional[int] = None
    is_late: bool = False
    expedited_available: bool
    expedited_criteria: str
    plan_decision_standard: str
    plan_decision_expedited: Optional[str] = None
    extension_allowed: str
    next_level: str
    initial_decision_due: Optional[date] = None
    initial_decision_late: Optional[bool] = None
    explanations: list[str] = Field(default_factory=list)
    citations: list[RuleCitation] = Field(default_factory=list)


class Passage(BaseModel):
    id: str
    title: str
    citation: str
    source_url: str
    retrieved: str
    text: str
    tags: list[str] = Field(default_factory=list)
    paraphrased: bool = True


class RetrievedPassage(BaseModel):
    passage: Passage
    score: float
    rank: int


class DraftSentence(BaseModel):
    text: str
    citations: list[str] = Field(default_factory=list)  # passage ids, "LETTER", or "RULE:<id>"
    kind: str = "claim"  # claim | request | ask | blank | boilerplate


class Draft(BaseModel):
    sentences: list[DraftSentence]
    blanks: list[str]
    unsupported: list[str] = Field(default_factory=list)  # sentences the verifier removed
    text: str = ""


class PipelineResult(BaseModel):
    extraction: DenialExtraction
    deadline: Optional[DeadlineResult]
    passages: list[RetrievedPassage]
    draft: Optional[Draft]
    summary: list[DraftSentence] = Field(default_factory=list)
    safety_flags: list[str] = Field(default_factory=list)
