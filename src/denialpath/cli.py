"""Command line: denialpath LETTER.txt [--today YYYY-MM-DD] [--expedited] [--json]"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date

from denialpath.pipeline import run


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="denialpath", description="Read a Medicare Advantage denial notice and draft a cited reconsideration request.")
    ap.add_argument("letter", help="path to the notice as plain text, or - for stdin")
    ap.add_argument("--today", type=date.fromisoformat, default=date.today())
    ap.add_argument("--notice-date", type=date.fromisoformat, help="correct the date on the notice")
    ap.add_argument("--received", type=date.fromisoformat, help="the day the letter actually arrived")
    ap.add_argument("--expedited", action="store_true", help="ask for a fast decision")
    ap.add_argument("--extractor", choices=["rules", "llm"])
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    text = sys.stdin.read() if a.letter == "-" else open(a.letter, encoding="utf-8").read()
    r = run(text, today=a.today, expedited=a.expedited, actual_receipt_date=a.received,
            notice_date=a.notice_date, extractor=a.extractor)
    if a.json:
        print(r.model_dump_json(indent=2))
        return 0
    ex = r.extraction
    print("WHAT THE NOTICE SAYS")
    for f in ("plan_name", "member_name", "notice_date", "service_denied", "stated_reason", "reason_category"):
        v = getattr(ex, f).value
        print(f"  {f.replace('_', ' ')}: {getattr(v, 'value', v) or '(not found)'}")
    for w in r.safety_flags:
        print(f"  ! {w}")
    print("\nDEADLINES AND NEXT STEPS")
    for s in r.summary:
        print(f"  - {s.text}  [{', '.join(s.citations)}]")
    if r.deadline:
        print(f"  (rules version {r.deadline.ruleset_version})")
    print("\nDRAFT REQUEST (fill in every [[BLANK]] before sending)\n")
    print(r.draft.text)
    if r.draft.unsupported:
        print("\nRemoved because they couldn't be checked against a source:")
        for u in r.draft.unsupported:
            print(f"  - {u}")
    print("\nSources")
    for h in r.passages[:5]:
        print(f"  {h.passage.id}: {h.passage.citation} {h.passage.source_url} (paraphrased)")
    print("\nThis is not legal advice, and no patient advocate or counselor has reviewed this tool yet.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
