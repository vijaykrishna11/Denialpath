"""Check that the demo page's text colours meet WCAG 2.2 AA contrast.

The pairs below are the text/background combinations the stylesheet uses.
Normal text needs 4.5:1; large text (the deadline date) and focus rings
need 3:1. If a colour in app.css changes, this test re-measures it.
"""
import re
from pathlib import Path

import pytest

CSS = (Path(__file__).resolve().parent.parent / "src/denialpath/web/static/app.css").read_text()
VARS = dict(re.findall(r"--([a-z0-9-]+):\s*(#[0-9a-fA-F]{6})", CSS))


def colour(name: str) -> str:
    return name if name.startswith("#") else VARS[name]


def luminance(hex_colour: str) -> float:
    def channel(c: int) -> float:
        c = c / 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def ratio(fg: str, bg: str) -> float:
    a, b = sorted((luminance(colour(fg)), luminance(colour(bg))), reverse=True)
    return (a + 0.05) / (b + 0.05)


# (what, foreground, background, minimum)
PAIRS = [
    ("body text", "ink", "card", 4.5),
    ("body text on page", "ink", "bg", 4.5),
    ("muted text", "muted", "card", 4.5),
    ("muted text on tinted rows", "muted", "#f7f9fc", 4.5),
    ("links and citation chips", "accent", "accent-soft", 4.5),
    ("button label", "#ffffff", "accent", 4.5),
    ("header title", "#ffffff", "navy", 4.5),
    ("header lede", "#d4dcf0", "navy", 4.5),
    ("step labels", "#e6ebf7", "navy-2", 4.5),
    ("disclaimer", "#4d2c00", "warn-soft", 4.5),
    ("warnings", "warn", "warn-soft", 4.5),
    ("error message", "#6b1a10", "late-soft", 4.5),
    ("days-left pill", "ok", "ok-soft", 4.5),
    ("late pill", "late", "late-soft", 4.5),
    ("deadline date", "ok", "card", 3.0),
    ("passed deadline date", "late", "card", 3.0),
    ("blank to fill in", "ink", "#fff1c2", 4.5),
    ("highlighted evidence", "ink", "#d6e4ff", 4.5),
    ("snapshot banner", "navy", "accent-soft", 4.5),
    ("focus ring on white", "focus-ring", "card", 3.0),
    ("focus halo on the header", "focus", "navy", 3.0),
]


@pytest.mark.parametrize("what,fg,bg,minimum", PAIRS, ids=[p[0] for p in PAIRS])
def test_text_contrast(what, fg, bg, minimum):
    assert ratio(fg, bg) >= minimum, f"{what}: {ratio(fg, bg):.2f}:1 is below {minimum}:1"
