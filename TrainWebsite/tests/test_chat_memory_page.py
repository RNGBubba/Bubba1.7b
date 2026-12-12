"""The Chat page lists the actual memory records under the answer, not in a card."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import sync_playwright  # noqa: E402

SITE = Path(__file__).resolve().parents[1] / "web" / "site" / "site.js"
PAGES = Path(__file__).resolve().parents[1] / "web" / "site" / "pages.js"


def test_each_answer_has_its_own_evidence_list() -> None:
    messages = [
        {
            "role": "assistant",
            "content": "Two records answer this.",
            "memory": {
                "used": [
                    {
                        "id": "rec_aaaaaaaaaaaaaaaa",
                        "project_id": "alpha",
                        "created_at": "2026-12-10T08:00:00Z",
                        "first_line": "The lighthouse access code is ZX-41.",
                        "score": 0.81,
                        "matched_terms": ["lighthouse"],
                        "channels": ["lexical"],
                        "matched_only_subject": False,
                        "check_status": "verified",
                        "checked_at": "2026-12-12T09:15:00Z",
                        "check_reason": "",
                        "source_kind": "file",
                    },
                    {
                        "id": "rec_bbbbbbbbbbbbbbbb",
                        "project_id": "beta",
                        "created_at": "2026-12-11T08:00:00Z",
                        "first_line": "The harbor gate opens at 06:00.",
                        "score": 0.42,
                        "matched_terms": ["harbor"],
                        "channels": [],
                        "matched_only_subject": True,
                        "check_status": "",
                        "checked_at": "",
                        "check_reason": "",
                        "source_kind": "file",
                    },
                ]
            },
        },
        {
            "role": "assistant",
            "content": "The record failed its check.",
            "memory": {
                "used": [
                    {
                        "id": "rec_cccccccccccccccc",
                        "project_id": "alpha",
                        "created_at": "2026-12-09T08:00:00Z",
                        "first_line": "The north buoy is red.",
                        "score": 0.33,
                        "matched_terms": ["buoy"],
                        "channels": ["vector"],
                        "matched_only_subject": False,
                        "check_status": "unverified",
                        "checked_at": "2026-12-12T09:25:00Z",
                        "check_reason": "live check could not run: the file is missing",
                        "source_kind": "file",
                    }
                ]
            },
        },
        {
            "role": "assistant",
            "content": "The tide is out.",
            "memory": {"used": [], "refused": False},
        },
    ]
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.set_content("<div id='messages'></div><div id='toasts'></div>")
        page.add_script_tag(path=str(SITE))
        page.add_script_tag(path=str(PAGES))
        page.evaluate(
            """(messages) => {
              document.getElementById('messages').innerHTML =
                messages.map((message) => B.renderChatMessage(message, () => '')).join('');
            }""",
            messages,
        )

        answers = page.locator("#messages .msg")
        assert answers.count() == 3
        first = answers.nth(0)
        assert first.locator(".body").inner_text() == "Two records answer this."
        # The evidence is a sibling after the answer body, not a card or panel.
        evidence = first.locator(".body + .memory-evidence")
        assert evidence.count() == 1
        assert first.locator(".card, .panel").count() == 0
        assert evidence.locator("li").count() == 2
        body_box = first.locator(".body").bounding_box()
        evidence_box = evidence.bounding_box()
        assert body_box is not None and evidence_box is not None
        assert evidence_box["y"] >= body_box["y"] + body_box["height"] - 1

        first_text = evidence.inner_text()
        assert "rec_aaaaaaaaaaaaaaaa" in first_text
        assert "project alpha" in first_text
        assert "2026-12-10" in first_text
        assert "The lighthouse access code is ZX-41." in first_text
        assert "match score 0.8100" in first_text
        assert "matched words: lighthouse" in first_text
        assert "checked against the file at 2026-12-12 09:15" in first_text
        assert "rec_bbbbbbbbbbbbbbbb" in first_text
        assert "used only because it shares a subject word" in first_text
        assert "not re-checked; no live check is recorded" in first_text

        second_text = answers.nth(1).locator(".memory-evidence").inner_text()
        assert "rec_cccccccccccccccc" in second_text
        assert "check attempted at 2026-12-12 09:25; not verified: live check could not run: the file is missing" in second_text
        assert "checked against" not in second_text

        none = answers.nth(2).locator(".memory-evidence")
        assert none.count() == 1
        assert none.locator("ul, .card, .panel").count() == 0
        assert "No memory records were used." in none.inner_text()
        assert "The model answered from its weights." in none.inner_text()
        browser.close()
