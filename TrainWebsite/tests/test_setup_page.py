"""The first-run page must show a failed check's plain reason and next action."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import sync_playwright  # noqa: E402

SITE = Path(__file__).resolve().parents[1] / "web" / "site" / "site.js"
PAGES = Path(__file__).resolve().parents[1] / "web" / "site" / "pages.js"
INDEX = Path(__file__).resolve().parents[1] / "web" / "site" / "index.html"


def test_the_header_keeps_a_way_back_to_setup() -> None:
    html = INDEX.read_text(encoding="utf-8")
    assert 'id="setup-link"' in html
    assert 'href="/setup"' in html
    assert 'data-nav="setup"' in html


def test_start_entry_requires_a_completed_venv_marker() -> None:
    root = Path(__file__).resolve().parents[2]
    start = (root / "Start-TrainWebsite.cmd").read_text(encoding="utf-8")
    setup = (root / "TrainWebsite" / "setup.ps1").read_text(encoding="utf-8")
    assert ".bubba-ready" in start
    assert "import sys, fastapi, uvicorn" in start
    assert ".bubba-ready" in setup


def test_the_page_shows_quant_sizes_fit_verdicts_and_contexts() -> None:
    state = {
        "project": "E:/BubbaAIv2",
        "base_model": "F:/bubba-cache/lfm3",
        "store": "E:/BubbaAIv2/store/memory.sqlite3",
        "port": 8765,
        "ready": False,
        "completed": False,
        "first_run": True,
        "needs": [{"label": "Card", "detail": "One NVIDIA card; the fit test reads its free memory."}],
        "selection": {"quant": "Q4_K_M", "context": 4096, "built": True, "gguf": "F:/bubba-cache/gguf-speed/LFM3-1.7B-Q4_K_M.gguf"},
        "context_choices": [4096, 8192],
        "quant_options": [
            {"label": "Q4_K_M", "built": True, "bytes": 1099627808, "needs_bytes": 1103000000, "verdict": "fits", "fits_context": None, "detail": "Fits at 4,096 tokens."},
            {"label": "Q3_K_M", "built": False, "bytes": None, "needs_bytes": None, "verdict": "not_built", "fits_context": None, "detail": "Not built yet. There is no file to measure."},
        ],
        "fit": {"ok": True, "status": "fits", "detail": "Q4_K_M at 4,096 tokens needs 1.1 GB; Test card has 8.0 GB free. Fits.", "action": ""},
        "checks": [{"key": "fit", "label": "Quant fit", "ok": True, "state": "found", "detail": "Fits.", "action": ""}],
        "summary": "This PC is ready.",
        "first_failure": None,
    }
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.set_content("<main id='app'></main><div id='toasts'></div>")
        page.add_script_tag(path=str(SITE))
        page.add_script_tag(path=str(PAGES))
        page.evaluate(
            """async (state) => {
              B.api = async () => state;
              await B.pages.setup();
            }""",
            state,
        )
        text = page.locator("#app").inner_text()
        assert "Quant and context" in text
        assert "Q4_K_M" in text
        assert "not built yet" in text
        assert "fits" in text.lower()
        assert "Use this fit" in text
        assert "4,096" in text
        assert page.locator("select#setup-quant").count() == 1
        assert page.locator("select#setup-context").count() == 1
        browser.close()


def test_a_failed_check_shows_its_reason_and_action() -> None:
    state = {
        "project": "E:/BubbaAIv2",
        "base_model": "F:/bubba-cache/lfm3",
        "model_source": "example/model",
        "store": "E:/BubbaAIv2/store/memory.sqlite3",
        "port": 8765,
        "ready": False,
        "completed": False,
        "first_run": True,
        "needs": [{"label": "Card", "detail": "One NVIDIA card."}],
        "checks": [
            {
                "key": "torch",
                "label": "PyTorch with CUDA",
                "ok": False,
                "state": "missing",
                "detail": "PyTorch is installed, but it cannot see a CUDA card.",
                "action": "Install the CUDA build of PyTorch and update the NVIDIA driver.",
            }
        ],
        "summary": "1 check(s) need attention. Fix PyTorch with CUDA first.",
        "first_failure": {
            "key": "torch",
            "label": "PyTorch with CUDA",
            "ok": False,
            "detail": "PyTorch is installed, but it cannot see a CUDA card.",
            "action": "Install the CUDA build of PyTorch and update the NVIDIA driver.",
        },
    }
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.set_content("<main id='app'></main><div id='toasts'></div>")
        page.add_script_tag(path=str(SITE))
        page.add_script_tag(path=str(PAGES))
        page.evaluate(
            """async (state) => {
              B.api = async () => state;
              await B.pages.setup();
            }""",
            state,
        )
        text = page.locator("#app").inner_text()
        assert "Set up this PC before the model starts." in text
        assert "PyTorch with CUDA" in text
        assert "PyTorch is installed, but it cannot see a CUDA card." in text
        assert "What to do:" in text
        assert "Install the CUDA build of PyTorch and update the NVIDIA driver." in text
        assert "example/model" in text
        assert "no account or token" in text
        assert "LFM Open License v1.0" in text
        assert "Set up what is missing" in text
        assert page.locator("button[data-setup-run]").count() == 1
        browser.close()
