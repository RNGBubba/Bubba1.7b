"""The Snapshots page must say what it will change before a click changes it."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import sync_playwright  # noqa: E402

SITE = Path(__file__).resolve().parents[1] / "web" / "site" / "site.js"


def test_the_snapshot_buttons_show_the_snapshot_run_and_consequences() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.set_content(
            "<div id='app'><div id='train-body'></div></div><div id='toasts'></div>"
        )
        page.add_script_tag(path=str(SITE))
        page.evaluate(
            """
            window.B.trainTab = 'snapshots';
            window.B.trainData = {
              defaults: {},
              datasets: { items: [] },
              runs: { items: [] },
              snapshots: {
                items: [
                  { id: 'm1-20261212-120000', name: 'M1 run-1', folder: 'm1',
                    run_id: 'run-1', bytes: 2048, path: 'E:/snapshots/m1-20261212-120000',
                    created_at: '2026-12-12T12:00:00Z', delete_blocked: false },
                  { id: 'm1-20261212-110000', name: 'M1 older', folder: 'm1',
                    run_id: 'run-0', bytes: 2048, path: 'E:/snapshots/m1-20261212-110000',
                    created_at: '2026-12-12T11:00:00Z', delete_blocked: true,
                    dependent_run_id: 'run-1' }
                ],
                backup_budget: { used_bytes: 4096, under_cap: true }
              }
            };
            window.B.renderTrainTab();
            window.__prompts = [];
            window.confirm = (text) => { window.__prompts.push(text); return false; };
            """
        )

        page.locator("[data-rollback='m1-20261212-120000']").click()
        rollback = next(
            text for text in page.evaluate("window.__prompts")
            if text and "Roll back" in text
        )
        assert "Roll back m1 to snapshot m1-20261212-120000" in rollback
        assert "from run-1" in rollback
        assert "Runs made after this snapshot stay on disk and in Runs" in rollback
        assert "stop being the current lineage" in rollback
        assert "run run-" not in rollback

        page.locator("[data-delete-snapshot='m1-20261212-120000']").click()
        delete = next(
            text for text in page.evaluate("window.__prompts")
            if text and "Delete snapshot" in text
        )
        assert "Delete snapshot m1-20261212-120000" in delete
        assert "This removes only its folder at" in delete
        assert "Model weights, runs, checkpoints and the other snapshots stay." in delete

        blocked = page.locator("[data-snapshot-depends='m1-20261212-110000']").inner_text()
        assert "Current base: run-1" in blocked
        assert "delete refused" in blocked
        browser.close()
