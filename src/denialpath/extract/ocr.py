"""Helpers for scanned letters, whose text confuses a few characters and breaks lines and spaces."""
from __future__ import annotations

import re

# e/c, l/1/i, o/0, s/5, and a space that may be missing or turned into a line break.
_CLASSES = {"e": "[ec]", "l": "[l1i]", "o": "[o0]", "i": "[il1]", "s": "[s5]", " ": r"\s*"}
_DIGITS = str.maketrans({"0": "o", "1": "l", "5": "s"})


def tolerant(pattern: str) -> str:
    """Loosen a regex so it also matches common scan errors. Escapes such as \\b stay as they are."""
    out, i = [], 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == "\\" and i + 1 < len(pattern):
            out.append(pattern[i:i + 2])
            i += 2
            continue
        out.append(_CLASSES.get(ch, ch))
        i += 1
    return "".join(out)


def letters_for_digits(word: str) -> str:
    """'Utilizati0n' -> 'Utilization'; only for matching labels, never for values shown to people."""
    return word.translate(_DIGITS)
