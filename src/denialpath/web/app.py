"""Demo web app: uvicorn denialpath.web.app:app  (then open http://127.0.0.1:8000)

Runs entirely on the machine it is started on, with the rules extractor unless DENIALPATH_EXTRACTOR
says otherwise. Nothing is stored. Logs carry sizes, timings and outcomes, never letter text.

Settings (environment variables):
  DENIALPATH_MAX_CHARS     longest letter accepted, in characters (default 50000)
  DENIALPATH_SAMPLES_ONLY  "1" to accept only the bundled synthetic letters, for a public demo
  DENIALPATH_LOG_LEVEL     logging level (default INFO)
  DENIALPATH_RATE_LIMIT    letters one client may submit per minute (default 30; 0 turns it off)
  DENIALPATH_TRUST_PROXY   "1" to take the client address from X-Forwarded-For (behind a host's proxy)
  DENIALPATH_VECTOR_STORE  memory (default) or pgvector; see denialpath/retrieval/service.py

JSON API:
  POST /api/analyze        a letter in, the extraction, deadlines, passages and cited draft out
  POST /api/v1/retrieve    a letter or a short question in, ranked corpus passages out
  GET  /healthz            the process is up
  GET  /readyz             the retrieval store is reachable and indexed (503 if not)
"""
from __future__ import annotations

import html
import json
import logging
import os
import re
import time
import uuid
from collections import defaultdict, deque
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Form, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from markupsafe import Markup
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from denialpath.extract import extract
from denialpath.extract.classify import classify_reason
from denialpath.models import DenialExtraction, Extracted
from denialpath.pipeline import run
from denialpath.retrieval.search import search
from denialpath.retrieval.service import get_retriever
from denialpath.rules.engine import load_ruleset

HERE = Path(__file__).parent
ROOT = HERE.parent.parent.parent
LETTERS = Path(os.environ.get("DENIALPATH_SAMPLES_DIR", ROOT / "data" / "letters"))

MAX_CHARS = int(os.environ.get("DENIALPATH_MAX_CHARS", "50000"))
# Form encoding can triple a character's size; anything far past that is refused before it is read.
MAX_BODY_BYTES = MAX_CHARS * 4 + 4096
SAMPLES_ONLY = os.environ.get("DENIALPATH_SAMPLES_ONLY", "") in ("1", "true", "yes")
RATE_LIMIT = int(os.environ.get("DENIALPATH_RATE_LIMIT", "30"))
TRUST_PROXY = os.environ.get("DENIALPATH_TRUST_PROXY", "") in ("1", "true", "yes")
_recent: dict[str, deque] = defaultdict(deque)

log = logging.getLogger("denialpath.web")
logging.basicConfig(level=os.environ.get("DENIALPATH_LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")

templates = Jinja2Templates(directory=str(HERE / "templates"))


def longdate(value) -> str:
    """Show a date as "April 5, 2026"; leave anything else as it is."""
    if isinstance(value, str):
        try:
            value = date.fromisoformat(value)
        except ValueError:
            return value
    if hasattr(value, "strftime"):
        return f"{value.strftime('%B')} {value.day}, {value.year}"
    return value


templates.env.filters["longdate"] = longdate
app = FastAPI(title="DenialPath (demo)", docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=str(HERE / "static")), name="static")

CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; form-action 'self'; "
       "frame-ancestors 'none'; base-uri 'none'; object-src 'none'")
SECURITY_HEADERS = {
    "Content-Security-Policy": CSP,
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Cache-Control": "no-store",
}


class InputError(Exception):
    """A problem with what the person sent, shown back to them in plain words."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message, self.status = message, status


@app.middleware("http")
async def guard_and_log(request: Request, call_next):
    rid = uuid.uuid4().hex[:12]
    start = time.perf_counter()
    length = request.headers.get("content-length")
    if length and length.isdigit() and int(length) > MAX_BODY_BYTES:
        response = _too_large(request)
    elif request.method == "POST" and _over_rate(request):
        response = _plain(request, "Too many letters in a short time. Please wait a minute and try again.", 429)
        response.headers["Retry-After"] = "60"
    else:
        try:
            response = await call_next(request)
        except Exception as exc:  # last resort; route handlers catch their own errors first
            log.exception("unhandled error rid=%s path=%s type=%s", rid, request.url.path, type(exc).__name__)
            response = HTMLResponse("Something went wrong on our side. Please try again.", status_code=500)
    for k, v in SECURITY_HEADERS.items():
        response.headers.setdefault(k, v)
    response.headers["X-Request-ID"] = rid
    log.info("request rid=%s method=%s path=%s status=%s ms=%.1f bytes_in=%s", rid, request.method,
             request.url.path, response.status_code, (time.perf_counter() - start) * 1000, length or 0)
    return response


def _client(request: Request) -> str:
    if TRUST_PROXY and request.headers.get("x-forwarded-for"):
        return request.headers["x-forwarded-for"].split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _over_rate(request: Request) -> bool:
    """A sliding one-minute window per client, kept in memory (one process, demo scale)."""
    if RATE_LIMIT <= 0:
        return False
    now, q = time.monotonic(), _recent[_client(request)]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        return True
    q.append(now)
    if len(_recent) > 10_000:  # forget idle clients so memory stays bounded
        for k in [k for k, v in _recent.items() if not v or now - v[-1] > 60]:
            del _recent[k]
    return False


def _plain(request: Request, msg: str, status: int):
    if request.url.path.startswith("/api/"):
        return JSONResponse({"error": msg}, status_code=status)
    return HTMLResponse(f"<!doctype html><html lang=\"en\"><title>DenialPath</title><p>{html.escape(msg)}</p>"
                        '<p><a href="/">Back to the demo</a></p></html>', status_code=status)


def _too_large(request: Request):
    return _plain(request, f"That letter is too long. The limit is {MAX_CHARS:,} characters.", 413)


DEMO_DAYS_AFTER_NOTICE = 7

# What a visitor sees in the sample picker, one per reason category. Sample ids stay internal.
REASON_LABELS = {
    "insufficient_information": "Medical records were missing",
    "not_medically_necessary": "Not medically necessary",
    "not_covered_benefit": "Not a covered benefit",
    "out_of_network": "Provider is out of network",
    "internal_criteria_not_met": "Plan's own criteria not met",
    "lower_level_of_care": "A lower level of care would do",
    "other": "Other reason",
}


@lru_cache(maxsize=1)
def samples() -> list[dict]:
    path = LETTERS / "dev.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    pick = {}
    for r in rows:  # one example per reason category
        pick.setdefault(r["labels"]["reason_category"], r)
    return [{"id": r["id"], "label": f"Sample {n}: {REASON_LABELS.get(cat, cat.replace('_', ' ').capitalize())}",
             "text": r["text"], "demo_today": demo_today(r["labels"].get("notice_date"))}
            for n, (cat, r) in enumerate(pick.items(), 1)]


def demo_today(notice_date: Optional[str]) -> str:
    """A date a week after a sample's notice date, inside its appeal window.

    The samples are dated early in 2026, so measuring them against the real date would show
    every deadline as passed and hide the deadline feature. A visitor can still pick any date.
    """
    if not notice_date:
        return ""
    return (date.fromisoformat(notice_date) + timedelta(days=DEMO_DAYS_AFTER_NOTICE)).isoformat()


def default_today(letter: str, sample_id: str) -> date:
    """The date used when the date field is left blank: inside the window for a sample, else today."""
    if SAMPLES_ONLY or (sample_id and not letter.strip()):
        chosen = next((s for s in samples() if s["id"] == sample_id), None)
        if chosen and chosen["demo_today"]:
            return date.fromisoformat(chosen["demo_today"])
    return date.today()


def sample_text(sample_id: str) -> Optional[str]:
    return next((s["text"] for s in samples() if s["id"] == sample_id), None)


def parse_date(value: Optional[str], what: str) -> Optional[date]:
    if not value:
        return None
    try:
        d = date.fromisoformat(value)
    except ValueError:
        raise InputError(f"{what[:1].upper()}{what[1:]} isn't a date I can read. Please use the date picker or YYYY-MM-DD.")
    if not 2000 <= d.year <= 2100:
        raise InputError(f"{what[:1].upper()}{what[1:]} should be between the years 2000 and 2100.")
    return d


def choose_letter(letter: str, sample_id: str) -> str:
    if SAMPLES_ONLY or (sample_id and not letter.strip()):
        text = sample_text(sample_id)
        if text is None:
            raise InputError("Please choose one of the sample letters." if SAMPLES_ONLY
                             else "That sample letter doesn't exist.")
        return text
    if not letter.strip():
        raise InputError("Please paste the text of the notice, or choose a sample letter.")
    if len(letter) > MAX_CHARS:
        raise InputError(f"That letter is too long. The limit is {MAX_CHARS:,} characters.", status=413)
    return letter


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
        label = name.replace("_", " ")
        out.append(html.escape(letter[pos:s]))
        out.append(f'<mark title="{label}" class="f-{name}">{html.escape(letter[s:e])}'
                   f'<span class="sr-only"> ({label})</span></mark>')
        pos = e
    out.append(html.escape(letter[pos:]))
    return Markup("".join(out))


def blanks(text: str) -> Markup:
    esc = html.escape(text)
    return Markup(re.sub(r"\[\[BLANK: ([^\]]*)\]\]", r'<span class="blank">[\1]</span>', esc))


def page(request: Request, status: int = 200, **ctx) -> HTMLResponse:
    base = {"samples": samples(), "samples_only": SAMPLES_ONLY, "max_chars": MAX_CHARS, "result": None,
            "letter": "", "sample_id": "", "today": "", "error": None}
    return templates.TemplateResponse(request, "index.html", {**base, **ctx}, status_code=status)


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return page(request)


@app.get("/healthz")
def healthz():
    return {"status": "ok", "ruleset": load_ruleset()["version"], "samples_only": SAMPLES_ONLY}


@app.post("/", response_class=HTMLResponse)
def analyze(
    request: Request,
    letter: str = Form(""),
    sample_id: str = Form(""),
    today: str = Form(""),
    notice_date: str = Form(""),
    received: str = Form(""),
    expedited: Optional[str] = Form(None),
):
    form = {"letter": "" if SAMPLES_ONLY else letter[:MAX_CHARS], "sample_id": sample_id,
            "notice_date": notice_date, "received": received, "expedited": bool(expedited),
            "today": today}
    try:
        text = choose_letter(letter, sample_id)
        t = parse_date(today, "the date you entered for today") or default_today(letter, sample_id)
        nd = parse_date(notice_date, "the corrected notice date")
        rd = parse_date(received, "the date the letter arrived")
    except InputError as e:
        log.info("input rejected status=%s reason=%s", e.status, e.message)
        return page(request, status=e.status, error=e.message, **form)
    started = time.perf_counter()
    try:
        r = run(text, today=t, expedited=bool(expedited), notice_date=nd, actual_receipt_date=rd)
    except Exception as exc:
        log.exception("pipeline failed type=%s chars=%d", type(exc).__name__, len(text))
        return page(request, status=500, error="Something went wrong reading this letter. Nothing was saved. "
                                                "Please check the dates and try again.", **form)
    log.info("analyzed chars=%d ms=%.1f extractor=%s deadline=%s flags=%d", len(text),
             (time.perf_counter() - started) * 1000, r.extraction.extractor, bool(r.deadline), len(r.safety_flags))
    return page(request, result=r, marked=highlight(text, r.extraction),
                draft_html=blanks(r.draft.text) if r.draft else "",
                blank_count=r.draft.text.count("[[BLANK:") if r.draft else 0,
                **{**form, "letter": "" if SAMPLES_ONLY else text, "today": t.isoformat()})


class AnalyzeRequest(BaseModel):
    letter: str = ""
    sample_id: str = ""
    today: Optional[str] = None
    notice_date: Optional[str] = None
    received: Optional[str] = None
    expedited: bool = False


@app.post("/api/analyze")
def api(payload: AnalyzeRequest):
    try:
        text = choose_letter(payload.letter, payload.sample_id)
        t = parse_date(payload.today, "the date you entered for today") or default_today(payload.letter, payload.sample_id)
        nd = parse_date(payload.notice_date, "the corrected notice date")
        rd = parse_date(payload.received, "the date the letter arrived")
    except InputError as e:
        return JSONResponse({"error": e.message}, status_code=e.status)
    try:
        r = run(text, today=t, expedited=payload.expedited, notice_date=nd, actual_receipt_date=rd)
    except Exception as exc:
        log.exception("pipeline failed type=%s chars=%d", type(exc).__name__, len(text))
        return JSONResponse({"error": "Something went wrong reading this letter."}, status_code=500)
    return JSONResponse(json.loads(r.model_dump_json()))


MAX_QUERY_CHARS = 2000


class RetrieveRequest(BaseModel):
    query: str = Field("", description="a short description of the denial reason, instead of a letter")
    letter: str = ""
    sample_id: str = ""
    k: int = Field(5, ge=1, le=20)
    mode: str = Field("hybrid", pattern="^(hybrid|bm25|char|facet|dense)$")


@app.get("/readyz")
def readyz():
    """Whether retrieval can answer: the store is reachable and holds the corpus."""
    try:
        info = get_retriever().info()
    except Exception as exc:
        log.warning("not ready type=%s", type(exc).__name__)
        return JSONResponse({"status": "not ready", "reason": type(exc).__name__}, status_code=503)
    return {"status": "ready", **info}


@app.post("/api/v1/retrieve")
def retrieve(payload: RetrieveRequest):
    """Rank the corpus passages that bear on a denial, from a letter or a one-line question."""
    if payload.query.strip() and not (payload.letter.strip() or payload.sample_id):
        if len(payload.query) > MAX_QUERY_CHARS:
            return JSONResponse({"error": f"The question is too long. The limit is {MAX_QUERY_CHARS:,} characters."},
                                status_code=413)
        cat, conf = classify_reason(payload.query)
        ex = DenialExtraction(stated_reason=Extracted(value=payload.query, confidence=1.0),
                              reason_category=Extracted(value=cat.value, confidence=conf))
    else:
        try:
            ex = extract(choose_letter(payload.letter, payload.sample_id))
        except InputError as e:
            return JSONResponse({"error": e.message}, status_code=e.status)
    try:
        retriever = get_retriever()
        hits = search(ex, k=payload.k, mode=payload.mode, retriever=retriever)
    except Exception as exc:
        log.exception("retrieval failed type=%s", type(exc).__name__)
        return JSONResponse({"error": "Search isn't available right now."}, status_code=503)
    return {
        "store": retriever.store.name,
        "embedder": retriever.embedder.name,
        "mode": payload.mode,
        "reason_category": ex.reason_category.value,
        "passages": [{"rank": h.rank, "score": h.score, "id": h.passage.id, "title": h.passage.title,
                      "citation": h.passage.citation, "source_url": h.passage.source_url,
                      "text": h.passage.text, "paraphrased": h.passage.paraphrased} for h in hits],
    }


@app.exception_handler(RequestValidationError)
async def bad_request(request: Request, exc: RequestValidationError):
    # Don't echo the submitted values back: they may be a letter.
    fields = sorted({".".join(str(p) for p in e.get("loc", [])[1:]) for e in exc.errors()})
    return JSONResponse({"error": "The request was not in the expected form.", "fields": fields}, status_code=422)


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, exc: StarletteHTTPException):
    if request.url.path.startswith("/api/"):
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code)
    return HTMLResponse(f"<!doctype html><title>{exc.status_code}</title><p>{html.escape(str(exc.detail))}</p>"
                        '<p><a href="/">Back to the demo</a></p>', status_code=exc.status_code)
