import json
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from denialpath.web.app import app

LETTER = json.loads(Path(__file__).resolve().parent.parent.joinpath("data/letters/dev.jsonl").open().readline())["text"]
client = TestClient(app)


def test_home_page_loads_with_samples_and_warning():
    r = client.get("/")
    assert r.status_code == 200
    assert "not legal advice" in r.text and "patient advocate" in r.text
    assert "Load a synthetic sample" in r.text


def test_form_shows_deadline_draft_and_evidence():
    r = client.post("/", data={"letter": LETTER, "today": "2026-02-01"})
    assert r.status_code == 200
    assert "File by March 31, 2026" in r.text
    assert 'class="blank"' in r.text
    assert "<mark" in r.text


def test_notice_date_can_be_corrected():
    r = client.post("/", data={"letter": LETTER, "today": "2026-02-01", "notice_date": "2026-01-30"})
    assert "File by April 5, 2026" in r.text


def test_letter_text_is_escaped():
    r = client.post("/", data={"letter": LETTER + "\n<script>alert(1)</script>", "today": "2026-02-01"})
    assert "<script>alert(1)</script>" not in r.text


def test_json_api():
    r = client.post("/api/analyze", json={"letter": LETTER, "today": "2026-02-01"})
    assert r.json()["deadline"]["filing_deadline"] == "2026-03-31"


# ---------------------------------------------------------------- hardening
import logging

import denialpath.web.app as webapp


def test_healthz():
    r = client.get("/healthz")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["ruleset"]


def test_security_headers_and_request_id():
    r = client.get("/")
    assert "script-src 'self'" in r.headers["content-security-policy"]
    assert "frame-ancestors 'none'" in r.headers["content-security-policy"]
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["cache-control"] == "no-store"
    assert len(r.headers["x-request-id"]) == 12


def test_page_has_no_inline_script_or_style():
    # The CSP forbids inline code, so the page must not rely on any.
    text = client.get("/").text
    assert "<script>" not in text and "<style" not in text and "onchange=" not in text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/app.css").status_code == 200


def test_accessibility_basics():
    text = client.get("/").text
    assert '<html lang="en">' in text
    assert 'href="#main"' in text and 'id="main"' in text
    for field in ("sample_id", "letter", "today", "notice_date", "received", "expedited"):
        assert f'for="{field}"' in text and f'id="{field}"' in text
    assert 'aria-live="polite"' in text


def test_too_long_letter_is_refused_with_a_message():
    r = client.post("/", data={"letter": "x" * (webapp.MAX_CHARS + 1)})
    assert r.status_code == 413 and "too long" in r.text
    r = client.post("/api/analyze", json={"letter": "x" * (webapp.MAX_CHARS + 1)})
    assert r.status_code == 413 and "too long" in r.json()["error"]


def test_huge_body_is_refused_before_it_is_read():
    r = client.post("/", content=b"letter=" + b"x" * (webapp.MAX_BODY_BYTES + 10),
                    headers={"content-type": "application/x-www-form-urlencoded"})
    assert r.status_code == 413


def test_bad_dates_are_explained_not_crashed():
    r = client.post("/", data={"letter": LETTER, "today": "2026-02-31"})
    assert r.status_code == 400 and "a date I can read" in r.text and 'role="alert"' in r.text
    r = client.post("/", data={"letter": LETTER, "notice_date": "1850-01-01"})
    assert r.status_code == 400 and "between the years 2000 and 2100" in r.text
    r = client.post("/api/analyze", json={"letter": LETTER, "received": "soon"})
    assert r.status_code == 400


def test_empty_letter_uses_the_chosen_sample():
    sid = webapp.samples()[0]["id"]
    r = client.post("/", data={"letter": "", "sample_id": sid, "today": "2026-02-01"})
    assert r.status_code == 200 and "File by" in r.text
    r = client.post("/", data={"letter": "  "})
    assert r.status_code == 400 and "paste the text" in r.text


def test_samples_only_mode_ignores_pasted_text(monkeypatch):
    monkeypatch.setattr(webapp, "SAMPLES_ONLY", True)
    page = client.get("/").text
    assert 'id="letter"' not in page and "only reads the sample letters" in page
    r = client.post("/", data={"letter": "Dear Pat, private text", "today": "2026-02-01"})
    assert r.status_code == 400 and "choose one of the sample letters" in r.text
    assert "private text" not in r.text
    sid = webapp.samples()[0]["id"]
    r = client.post("/api/analyze", json={"letter": "private text", "sample_id": sid, "today": "2026-02-01"})
    assert r.status_code == 200 and "private text" not in r.text


def test_pipeline_failure_is_a_friendly_500(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret letter text")
    monkeypatch.setattr(webapp, "run", boom)
    r = client.post("/", data={"letter": LETTER})
    assert r.status_code == 500 and "Something went wrong" in r.text and "secret letter text" not in r.text


def test_logs_never_contain_letter_text(caplog):
    caplog.set_level(logging.INFO, logger="denialpath.web")
    client.post("/", data={"letter": LETTER + "\nUNIQUE-MARKER-1234", "today": "2026-02-01"})
    client.post("/", data={"letter": "UNIQUE-MARKER-1234", "today": "bad"})
    assert caplog.records, "expected request logs"
    assert all("UNIQUE-MARKER-1234" not in r.getMessage() for r in caplog.records)


def test_validation_errors_do_not_echo_input():
    r = client.post("/api/analyze", json={"letter": ["UNIQUE-MARKER-5678"]})
    assert r.status_code == 422 and "UNIQUE-MARKER-5678" not in r.text


def test_rate_limit_per_client(monkeypatch):
    monkeypatch.setattr(webapp, "RATE_LIMIT", 2)
    webapp._recent.clear()
    codes = [client.post("/", data={"letter": "", "today": "2026-02-01"}).status_code for _ in range(3)]
    assert codes[:2] == [400, 400] and codes[2] == 429
    assert client.get("/").status_code == 200  # reading the page isn't limited
    webapp._recent.clear()


def test_deadline_shows_days_left_and_readable_fields():
    r = client.post("/", data={"letter": LETTER, "today": "2026-02-01"})
    assert "58 days left" in r.text
    assert "January 25, 2026" in r.text  # notice date shown in words, not 2026-01-25
    assert "Insufficient information" in r.text


def test_late_deadline_is_marked_passed():
    r = client.post("/", data={"letter": LETTER, "today": "2026-04-10"})
    assert "Deadline passed: March 31, 2026" in r.text
    assert "10 days ago" in r.text


def test_home_page_has_empty_results_state_and_step_flow():
    r = client.get("/")
    assert "Your results will show here" in r.text
    assert 'aria-label="How it works"' in r.text


def test_results_open_with_a_summary_strip_and_step_links():
    r = client.post("/", data={"letter": LETTER, "today": "2026-02-01"})
    assert 'aria-labelledby="h-summary"' in r.text
    assert "blanks for you to fill in" in r.text
    assert '<a href="#h-deadline">' in r.text
    # the copy button only appears once the script finds a clipboard
    assert 'id="copy-draft" hidden' in r.text


def test_sample_picker_uses_plain_labels_not_internal_ids():
    r = client.get("/")
    assert "Sample 1: Medical records were missing" in r.text
    assert ">insufficient information (dev-000)<" not in r.text
    assert "(dev-0" not in r.text


@pytest.mark.parametrize("samples_only", [True, False])
def test_default_demo_date_keeps_every_sample_deadline_open(monkeypatch, samples_only):
    monkeypatch.setattr(webapp, "SAMPLES_ONLY", samples_only)
    for s in webapp.samples():
        r = client.post("/", data={"sample_id": s["id"], "today": ""})
        assert r.status_code == 200, s["id"]
        assert "File by " in r.text and "days left" in r.text, s["id"]
        assert "Deadline passed" not in r.text, s["id"]
        assert f'value="{s["demo_today"]}"' in r.text  # the date used is shown and can be changed


def test_a_later_date_still_shows_a_passed_deadline_for_a_sample():
    s = webapp.samples()[0]
    r = client.post("/", data={"sample_id": s["id"], "today": "2026-12-12"})
    assert "Deadline passed" in r.text and "The filing deadline has passed" in r.text


def test_pasted_letter_with_blank_date_uses_the_real_date():
    r = client.post("/", data={"letter": LETTER, "today": ""})
    assert f'value="{date.today().isoformat()}"' in r.text


def test_api_uses_the_demo_date_for_a_sample():
    s = webapp.samples()[0]
    body = client.post("/api/analyze", json={"sample_id": s["id"]}).json()
    assert body["deadline"]["is_late"] is False
