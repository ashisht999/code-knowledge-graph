from ckg.render import authorship, decision_lines

BASE = {"created_by": "Ashish", "created_at": "2026-11-09T18:28:00+00:00", "version": 1, "status": "draft"}


def test_claude_wrote_it_in_someones_session():
    assert authorship({**BASE, "source": "agent"}) == \
        "written by Claude in Ashish's session, 2026-11-09; not approved yet"


def test_a_person_wrote_it():
    assert authorship({**BASE, "source": "human", "status": "active"}) == "written by Ashish, 2026-11-09"


def test_changed_and_approved():
    n = {**BASE, "source": "agent", "version": 3, "version_by": "Priya", "version_at": "2026-11-10T09:00:00+00:00",
         "version_reason": "limit removed", "approved_by": "Lead", "status": "active"}
    assert authorship(n) == ("written by Claude in Ashish's session, 2026-11-09; "
                             "last changed by Priya, 2026-11-10: limit removed; approved by Lead")


def test_approval_alone_is_not_shown_as_a_change():
    n = {**BASE, "source": "agent", "version": 2, "version_by": "Lead", "version_at": "2026-11-10T09:00:00+00:00",
         "version_reason": "approved by Lead", "approved_by": "Lead", "status": "active"}
    assert authorship(n) == "written by Claude in Ashish's session, 2026-11-09; approved by Lead"


def test_decision_lines_carry_the_author():
    d = {**BASE, "id": "dec_1", "title": "Retry 3x", "chosen": "3 retries", "source": "agent"}
    assert decision_lines(d)[1] == "  by: written by Claude in Ashish's session, 2026-11-09; not approved yet"
