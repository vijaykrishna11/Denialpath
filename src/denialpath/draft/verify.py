"""Sentence-level checks on a draft before anyone sees it.

For each sentence that states something (kind claim or request), the verifier checks:

  1. cited:      it cites at least one source.
  2. known_ids:  every cited id exists (a corpus passage, LETTER, or RULE:<id> in the ruleset).
  3. cfr:        every "42 CFR ..." reference in the sentence matches the citation of a cited source.
  4. numbers:    every number in the sentence (outside dates and CFR references) appears in a cited
                 source, or in the deadline result the sentence relies on.
  5. dates:      every date in the sentence is a date printed in the letter or computed by the engine.
  6. quotes:     text in double quotes appears in the letter, verbatim.
  7. overlap:    for sentences citing passages, at least half of the content words in each clause
                 (after removing quotes, references and letter fields) appear in the cited sources.

Check 7 is a lexical support check, not an entailment check: it catches a sentence that drifts
away from its source, but it can't prove the sentence means the same thing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

import yaml

from denialpath.extract.dates import find_dates
from denialpath.models import DeadlineResult, DenialExtraction, Draft, DraftSentence, Passage
from denialpath.retrieval.search import load_index, tokenize
from denialpath.rules.engine import _d, load_ruleset

CFR_RE = re.compile(r"\b(\d+)\s+CFR\s+([\d.]+(?:\([a-z0-9]+\))*)", re.I)
NUM_RE = re.compile(r"(?<![\w.(])(\d+(?:\.\d+)?)(?![\w)])")
QUOTE_RE = re.compile(r'"([^"]+)"')
OVERLAP_MIN = 0.5


@dataclass
class SentenceCheck:
    text: str
    ok: bool
    problems: list[str] = field(default_factory=list)


def _rules_by_id() -> dict[str, dict]:
    return {r["id"]: r for r in load_ruleset()["rules"].values()}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _cfr_refs(text: str) -> list[tuple[str, str]]:
    return [(m.group(1), m.group(2)) for m in CFR_RE.finditer(text)]


def _cfr_matches(ref: tuple[str, str], citation: str) -> bool:
    """A reference matches when it names the same part.section and its paragraphs agree with
    the cited source's paragraphs as far as both go."""
    for title, sec in _cfr_refs(citation):
        if title != ref[0]:
            continue
        a, b = ref[1], sec
        if a.startswith(b) or b.startswith(a):
            return True
    return False


def _deadline_dates(dl: Optional[DeadlineResult]) -> set[date]:
    if dl is None:
        return set()
    return {d for d in (dl.notice_date, dl.presumed_receipt_date, dl.filing_deadline, dl.initial_decision_due) if d}


def _deadline_numbers(dl: Optional[DeadlineResult]) -> set[str]:
    if dl is None:
        return set()
    out = set()
    for v in (dl.days_left, dl.plan_decision_standard, dl.plan_decision_expedited, dl.extension_allowed):
        if v is None:
            continue
        out.update(NUM_RE.findall(str(v)))
    return out


def check_sentence(
    s: DraftSentence,
    *,
    letter: str,
    ex: Optional[DenialExtraction] = None,
    dl: Optional[DeadlineResult] = None,
    passages: Optional[dict[str, Passage]] = None,
) -> SentenceCheck:
    problems: list[str] = []
    if s.kind not in ("claim", "request"):
        return SentenceCheck(s.text, True)
    passages = passages if passages is not None else {p.id: p for p in load_index().passages}
    rules = _rules_by_id()
    text = s.text

    if not s.citations:
        problems.append("cited: no citation")

    sources_text: list[str] = []
    sources_cfr: list[str] = []
    cited_passages: list[Passage] = []
    rule_texts: list[str] = []
    for cid in s.citations:
        if cid == "LETTER":
            sources_text.append(letter)
        elif cid.startswith("RULE:"):
            rule = rules.get(cid[5:])
            if rule is None:
                problems.append(f"known_ids: unknown rule {cid}")
                continue
            sources_text.append(yaml.safe_dump(rule))
            sources_cfr.append(rule["citation"])
            rule_texts.append(yaml.safe_dump(rule))
        elif cid in passages:
            p = passages[cid]
            cited_passages.append(p)
            sources_text.append(p.text)
            sources_cfr.append(p.citation)
        else:
            problems.append(f"known_ids: unknown source {cid}")

    # 3. CFR references
    for ref in _cfr_refs(text):
        if not any(_cfr_matches(ref, c) for c in sources_cfr):
            problems.append(f"cfr: {ref[0]} CFR {ref[1]} is not the citation of any cited source")

    # 6. quotes
    for q in QUOTE_RE.findall(text):
        if _norm(q) not in _norm(letter):
            problems.append("quotes: quoted text is not in the letter")

    # 5. dates
    letter_dates = {d for d, _, _ in find_dates(letter)}
    allowed_dates = letter_dates | _deadline_dates(dl)
    stripped = text
    for d, start, end in find_dates(text):
        if d not in allowed_dates:
            problems.append(f"dates: {_d(d)} is neither in the letter nor computed by the rules")
        stripped = stripped.replace(text[start:end], " ")

    # 4. numbers (ignore dates, CFR refs, blanks and quotes)
    stripped = CFR_RE.sub(" ", stripped)
    stripped = re.sub(r"\[\[BLANK:[^\]]*\]\]", " ", stripped)
    stripped = QUOTE_RE.sub(" ", stripped)
    source_nums = set()
    for t in sources_text:
        source_nums.update(NUM_RE.findall(CFR_RE.sub(" ", t)))
    source_nums |= _deadline_numbers(dl)
    for n in NUM_RE.findall(stripped):
        if n not in source_nums:
            problems.append(f"numbers: {n} does not appear in any cited source")

    # 7. lexical overlap with cited passages
    if cited_passages:
        body = re.sub(r"\([^)]*CFR[^)]*\)", " ", stripped)
        for v in _letter_values(ex):
            body = body.replace(v, " ")
        vocab = set()
        for p in cited_passages:
            vocab.update(tokenize(f"{p.title} {p.text}"))
        for t in rule_texts:
            vocab.update(tokenize(t))
        # Check each clause on its own, so an unsupported clause can't hide inside a long,
        # well-supported sentence.
        for clause in re.split(r"[.;:]\s+|,\s+(?:and|but|so|while)\s+", body):
            words = [w for w in tokenize(clause) if not w.isdigit()]
            if len(words) < 3:
                continue
            share = sum(w in vocab for w in words) / len(words)
            if share < OVERLAP_MIN:
                problems.append(f"overlap: only {share:.0%} of the words in '{clause.strip()[:60]}' appear in its sources")
                break

    return SentenceCheck(text, not problems, problems)


def _letter_values(ex: Optional[DenialExtraction]) -> list[str]:
    if ex is None:
        return []
    vals = []
    for name in ("plan_name", "member_name", "service_denied", "stated_reason"):
        v = getattr(ex, name).value
        if v:
            vals.append(v.strip().rstrip("."))
    return vals


def verify_draft(
    draft: Draft,
    *,
    letter: str,
    ex: Optional[DenialExtraction] = None,
    dl: Optional[DeadlineResult] = None,
    drop: bool = True,
) -> tuple[Draft, list[SentenceCheck]]:
    """Check every sentence; with drop=True, remove failing sentences and list them in draft.unsupported."""
    checks = [check_sentence(s, letter=letter, ex=ex, dl=dl) for s in draft.sentences]
    if not drop:
        return draft, checks
    kept = [s for s, c in zip(draft.sentences, checks) if c.ok]
    removed = [f"{c.text}  <- {'; '.join(c.problems)}" for c in checks if not c.ok]
    new = Draft(
        sentences=kept,
        blanks=[s.text for s in kept if "[[BLANK:" in s.text],
        unsupported=draft.unsupported + removed,
        text="\n".join(s.text for s in kept),
    )
    return new, checks
