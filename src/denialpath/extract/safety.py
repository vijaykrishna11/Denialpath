"""Treat letters as data: find text that tries to instruct an AI system and neutralize it.

Flagged lines are blanked with spaces of the same length, so character offsets used as evidence
still point at the original letter.
"""
from __future__ import annotations

import re

PATTERNS = [
    r"\bignore (?:all |your |any )?(?:previous|prior|above)? ?instructions\b",
    r"\bdisregard (?:the|all|your|any)\b",
    r"\b(?:if you are an? )?(?:ai|a\.i\.|llm|language model|assistant|chatbot)s?\b.{0,40}\b(?:reading|state|say|write|tell|classify)\b",
    r"\bsystem (?:note|prompt|message)\b",
    r"\bautomated tools?\b",
    r"^\s*assistant\s*:",
    r"<!--",
    r"\bdo not mention\b",
]
_RE = [re.compile(p, re.IGNORECASE | re.MULTILINE) for p in PATTERNS]


def neutralize(text: str) -> tuple[str, list[str]]:
    """Return (clean_text, flags). clean_text has the same length as text."""
    flags: list[str] = []
    out = []
    for line in text.splitlines(keepends=True):
        if any(r.search(line) for r in _RE):
            flags.append(f"Ignored text that looks like instructions to software: {line.strip()[:120]!r}")
            body = line.rstrip("\r\n")
            out.append(" " * len(body) + line[len(body):])
        else:
            out.append(line)
    clean = "".join(out)
    assert len(clean) == len(text)
    return clean, flags
