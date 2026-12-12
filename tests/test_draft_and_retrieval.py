from datetime import date

from denialpath.draft.verify import check_sentence
from denialpath.extract.rules_extractor import extract
from denialpath.models import DraftSentence
from denialpath.pipeline import run
from denialpath.retrieval.search import is_process, load_index, search
from denialpath.rules.engine import compute_deadlines

SNF_LETTER = """Bluewren Senior Advantage (HMO)
Date: February 10, 2026
Name: Maria Okafor
We denied the medical coverage you or your doctor asked for: a skilled nursing facility (SNF) stay after your hospital discharge.
We denied this request because you do not need daily skilled nursing or skilled rehabilitation services.
"""


def test_corpus_entries_are_sourced_and_marked_paraphrased():
    for p in load_index().passages:
        assert p.source_url.startswith("https://")
        assert p.citation and p.retrieved
        assert p.paraphrased is True


def test_retrieval_finds_snf_criteria_and_skips_process_passages():
    hits = search(extract(SNF_LETTER), k=5)
    ids = [h.passage.id for h in hits]
    assert "SNF-LEVEL" in ids
    assert not any(is_process(h.passage) for h in hits)


def test_draft_cites_every_claim_and_leaves_clinical_facts_blank():
    r = run(SNF_LETTER, today=date(2026, 2, 20))
    claims = [s for s in r.draft.sentences if s.kind in ("claim", "request")]
    assert claims and all(s.citations for s in claims)
    assert r.draft.unsupported == []
    assert any("doctor" in b for b in r.draft.blanks)
    assert "Signature: [[BLANK: your signature]]" in r.draft.text
    assert "my hospital discharge" in r.draft.text


def test_late_request_asks_for_good_cause():
    r = run(SNF_LETTER, today=date(2026, 6, 1))
    assert r.deadline.is_late
    assert "good cause" in r.draft.text


def test_expedited_paragraph_only_when_asked():
    assert "expedited decision" not in run(SNF_LETTER, today=date(2026, 2, 20)).draft.text
    assert "expedited decision" in run(SNF_LETTER, today=date(2026, 2, 20), expedited=True).draft.text


def _check(text, cites, dl=None):
    return check_sentence(DraftSentence(text=text, citations=cites), letter=SNF_LETTER, dl=dl)


def test_verifier_accepts_a_faithful_sentence():
    c = _check("Skilled nursing facility coverage applies when a person needs skilled nursing or skilled "
               "rehabilitation services on a daily basis (42 CFR 409.31(b)).", ["SNF-LEVEL"])
    assert c.ok, c.problems


def test_verifier_rejects_uncited_wrong_number_wrong_cfr_and_unknown_id():
    assert not _check("Plans must decide within 30 days.", []).ok
    assert "numbers" in " ".join(_check("A request must be filed within 90 calendar days after receipt.",
                                        ["MA-RECON-DEADLINE"]).problems)
    assert "cfr" in " ".join(_check("Skilled nursing facility coverage applies when a person needs skilled "
                                    "services daily (42 CFR 409.33).", ["SNF-LEVEL"]).problems)
    assert "known_ids" in " ".join(_check("Plans must follow NCDs.", ["MA-MADE-UP"]).problems)


def test_verifier_rejects_a_date_nobody_computed():
    dl = compute_deadlines(date(2026, 2, 10))
    assert _check("This request is due by April 16, 2026 (42 CFR 422.582(b)).",
                  ["MA-RECON-DEADLINE"], dl).ok
    assert not _check("This request is due by April 30, 2026 (42 CFR 422.582(b)).",
                      ["MA-RECON-DEADLINE"], dl).ok


def test_verifier_rejects_a_misquote_of_the_letter():
    assert not _check('The notice gives this reason: "you need more physical therapy"', ["LETTER"]).ok


def test_verifier_flags_a_sentence_that_drifts_from_its_source():
    c = _check("Insurers routinely deny claims to save money and most denials are overturned.", ["SNF-LEVEL"])
    assert any(p.startswith("overlap") for p in c.problems)


def test_summary_always_states_the_deadline_and_passes_the_verifier():
    # Regression: the clause-level overlap check silently dropped the deadline line.
    for today in (date(2026, 2, 11), date(2026, 3, 1), date(2026, 9, 1)):
        r = run(SNF_LETTER, today=today, expedited=True)
        assert any("April 16, 2026" in s.text for s in r.summary)
        assert not any(f.startswith("Could not fully check") for f in r.safety_flags), r.safety_flags
