import json
from pathlib import Path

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
    assert "File by April 05, 2026" in r.text


def test_letter_text_is_escaped():
    r = client.post("/", data={"letter": LETTER + "\n<script>alert(1)</script>", "today": "2026-02-01"})
    assert "<script>alert(1)</script>" not in r.text


def test_json_api():
    r = client.post("/api/analyze", json={"letter": LETTER, "today": "2026-02-01"})
    assert r.json()["deadline"]["filing_deadline"] == "2026-03-31"
