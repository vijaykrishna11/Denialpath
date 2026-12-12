"""Label-value reading must work whatever the separator or label wording."""
from denialpath.extract import extract
from denialpath.extract.fields import best_pairs, field_for


def test_labels_map_to_fields_by_their_words():
    assert field_for("Beneficiary's name")[0] == "member_name"
    assert field_for("Enrollee")[0] == "member_name"
    assert field_for("Decision date")[0] == "notice_date"
    assert field_for("Date request received")[0] == "request_received_date"
    assert field_for("Procedure / item")[0] == "service_denied"
    assert field_for("Ordering physician")[0] == "requesting_provider"
    assert field_for("Denial reason")[0] == "stated_reason"
    # A label about the service that mentions the physician is still about the service.
    assert field_for("Services that you or your physician requested")[0] == "service_denied"
    assert field_for("Member ID Number") is None
    assert field_for("Status") is None


def test_pipe_and_spaced_tables():
    text = ("Received | 01/24/2026\nDecision date | Jan. 30, 2026\nEnrollee | Pat Lee\n"
            "Item      a power wheelchair\nStatus | Denied\n")
    p = best_pairs(text)
    assert p["member_name"].value == "Pat Lee"
    assert p["service_denied"].value == "a power wheelchair"
    assert p["notice_date"].value == "Jan. 30, 2026"


def test_value_on_the_next_line():
    text = "We denied this request because:\nThe records do not show it is needed.\n"
    assert best_pairs(text)["stated_reason"].value == "The records do not show it is needed."


def test_narrative_letter_with_request_date():
    text = ("Mailed: 2026-01-21\n\nDear Dolores Petrov:\n\nOn January 14, 2026, Dr. Elena Marsh asked "
            "Bluewren Senior Advantage (HMO) to cover a continuous glucose monitor. We have decided to deny this\n"
            "request. The reason is that the records do not show it is medically necessary.\n")
    ex = extract(text)
    assert ex.notice_date.value == "2026-01-21"
    assert ex.request_received_date.value == "2026-01-14"
    assert ex.member_name.value == "Dolores Petrov"
    assert ex.service_denied.value == "a continuous glucose monitor"
    assert ex.stated_reason.value.startswith("the records do not show")
    assert ex.requesting_provider.value == "Dr. Elena Marsh"


def test_received_date_is_not_taken_as_notice_date():
    text = "We received your request on March 2, 2026.\nWe are writing on March 9, 2026 about it.\n"
    assert extract(text).notice_date.value == "2026-03-09"


def test_evidence_points_at_the_letter():
    text = "Enrollee | Pat Lee\nItem | a power wheelchair\nRationale | Not needed based on the notes.\n"
    ex = extract(text)
    for f in ("member_name", "service_denied", "stated_reason"):
        ev = getattr(ex, f).evidence
        assert text[ev.start:ev.end] == ev.text


def test_scan_broken_label_and_value():
    text = ("Enrollee | Jordan Haddad\nItem\n| continued stay at a skilled nursing facility\n"
            "Rationale | The request does\nnot meet Medicare's\nmedical necessity requirements.\n")
    ex = extract(text)
    assert ex.service_denied.value == "continued stay at a skilled nursing facility"
    assert ex.stated_reason.value == "The request does not meet Medicare's medical necessity requirements."
    assert ex.reason_category.value == "not_medically_necessary"


def test_scan_confused_characters_in_reason():
    from denialpath.extract.classify import classify_reason
    assert classify_reason("This service is cxcluded fromcoverage")[0].value == "not_covered_benefit"
