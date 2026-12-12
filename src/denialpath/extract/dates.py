"""Find and parse the date formats that appear in denial notices."""
from __future__ import annotations

import re
from datetime import date
from typing import Iterator, Optional

MONTHS = {
    m: i
    for i, names in enumerate(
        [
            ("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"), ("may",),
            ("jun", "june"), ("jul", "july"), ("aug", "august"), ("sep", "sept", "september"),
            ("oct", "october"), ("nov", "november"), ("dec", "december"),
        ],
        start=1,
    )
    for m in names
}
_MONTH_RE = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"

DATE_RE = re.compile(
    r"(?P<mdy_name>\b" + _MONTH_RE + r"\.?\s+(?P<d1>\d{1,2}),?\s+(?P<y1>\d{4})\b)"
    r"|(?P<dmy_name>\b(?P<d2>\d{1,2})\s+" + _MONTH_RE + r"\.?,?\s+(?P<y2>\d{4})\b)"
    r"|(?P<iso>\b(?P<y3>\d{4})-(?P<m3>\d{1,2})-(?P<d3>\d{1,2})\b)"
    r"|(?P<us>\b(?P<m4>\d{1,2})/(?P<d4>\d{1,2})/(?P<y4>\d{4})\b)",
    re.IGNORECASE,
)


def _month_from(text: str) -> Optional[int]:
    word = re.match(r"[a-z]+", text.lower())
    return MONTHS.get(word.group(0)) if word else None


def parse_match(m: re.Match) -> Optional[date]:
    try:
        if m.group("mdy_name"):
            return date(int(m.group("y1")), _month_from(m.group("mdy_name")), int(m.group("d1")))
        if m.group("dmy_name"):
            month_word = m.group("dmy_name").split()[1]
            return date(int(m.group("y2")), _month_from(month_word), int(m.group("d2")))
        if m.group("iso"):
            return date(int(m.group("y3")), int(m.group("m3")), int(m.group("d3")))
        if m.group("us"):
            return date(int(m.group("y4")), int(m.group("m4")), int(m.group("d4")))
    except (TypeError, ValueError):
        return None
    return None


def find_dates(text: str, start: int = 0, end: Optional[int] = None) -> Iterator[tuple[date, int, int]]:
    """Yield (date, start, end) for every parseable date in text[start:end]."""
    for m in DATE_RE.finditer(text, start, end if end is not None else len(text)):
        d = parse_match(m)
        if d is not None:
            yield d, m.start(), m.end()
