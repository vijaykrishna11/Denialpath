"""Local demo: uvicorn denialpath.web.app:app --reload  (then open http://127.0.0.1:8000)

Runs entirely on this machine with the rules extractor. Nothing is stored or sent anywhere.
"""
from __future__ import annotations

import html
import json
from datetime import date
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from markupsafe import Markup

from denialpath.pipeline import run

HERE = Path(__file__).parent
ROOT = HERE.parent.parent.parent
templates = Jinja2Templates(directory=str(HERE / "templates"))
app = FastAPI(title="DenialPath (local demo)")


def samples() -> list[dict]:
    path = ROOT / "data" / "letters" / "dev.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    pick = {}
    for r in rows:  # one example per reason category
        pick.setdefault(r["labels"]["reason_category"], r)
    return [{"id": r["id"], "label": f"{r['labels']['reason_category'].replace('_', ' ')} ({r['id']})", "text": r["text"]}
            for r in pick.values()]


def highlight(letter: str, ex) -> Markup:
    """Mark the exact characters each extracted value came from."""
    spans = []
    for name in ("plan_name", "member_name", "notice_date", "request_received_date", "service_denied", "stated_reason"):
        ev = getattr(ex, name).evidence
        if ev is not None:
            spans.append((ev.start, ev.end, name))
    spans.sort()
    out, pos = [], 0
    for s, e, name in spans:
        if s < pos:
            continue
        out.append(html.escape(letter[pos:s]))
        out.append(f'<mark title="{name}" class="f-{name}">{html.escape(letter[s:e])}</mark>')
        pos = e
    out.append(html.escape(letter[pos:]))
    return Markup("".join(out))


def blanks(text: str) -> Markup:
    esc = html.escape(text)
    import re
    return Markup(re.sub(r"\[\[BLANK: ([^\]]*)\]\]", r'<span class="blank">[\1]</span>', esc))


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(request, "index.html", {"samples": samples(), "result": None,
                                                               "letter": "", "today": date.today().isoformat()})


@app.post("/", response_class=HTMLResponse)
def analyze(
    request: Request,
    letter: str = Form(...),
    today: str = Form(""),
    notice_date: str = Form(""),
    received: str = Form(""),
    expedited: Optional[str] = Form(None),
):
    t = date.fromisoformat(today) if today else date.today()
    r = run(letter, today=t, expedited=bool(expedited),
            notice_date=date.fromisoformat(notice_date) if notice_date else None,
            actual_receipt_date=date.fromisoformat(received) if received else None)
    return templates.TemplateResponse(request, "index.html", {
        "samples": samples(), "result": r, "letter": letter, "today": t.isoformat(),
        "notice_date": notice_date, "received": received, "expedited": bool(expedited),
        "marked": highlight(letter, r.extraction), "draft_html": blanks(r.draft.text) if r.draft else "",
    })


@app.post("/api/analyze")
def api(payload: dict):
    t = date.fromisoformat(payload["today"]) if payload.get("today") else date.today()
    r = run(payload["letter"], today=t, expedited=bool(payload.get("expedited")))
    return JSONResponse(json.loads(r.model_dump_json()))
