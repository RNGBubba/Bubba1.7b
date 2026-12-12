"""The routing contract, run against the real functions from ``app.js``.

A refresh, a bookmark and the back button all land on a hash. These tests take
the routing functions out of ``app.js`` and run them in node with a stub
``location``, so what is checked is the code the browser runs, not a copy of it.

Skipped when node is not installed.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parent.parent / "TrainWebsite" / "web" / "app.js"
NODE = shutil.which("node")


def _function(source: str, name: str) -> str:
    """Take one top-level ``function name(...) { ... }`` out of the source."""

    start = source.index(f"function {name}(")
    depth = 0
    for index in range(source.index("{", start), len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return source[start : index + 1]
    raise AssertionError(f"{name} has no closing brace")


def _run(cases: list[dict]) -> list[dict]:
    source = APP.read_text(encoding="utf-8")
    parts = "\n".join(_function(source, name) for name in ("routeParts", "go", "goRun"))
    script = f"""
const location = {{ hash: '#overview' }};
{parts}
const out = [];
for (const item of {json.dumps(cases)}) {{
  location.hash = item.hash;
  const before = location.hash;
  if (item.call === 'goRun') goRun(item.id);
  if (item.call === 'go') go(item.view);
  out.push({{ ...routeParts(), hash: location.hash, changed: location.hash !== before }});
}}
console.log(JSON.stringify(out));
"""
    done = subprocess.run(
        [NODE, "-e", script], capture_output=True, text=True, timeout=60, check=False
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_a_run_id_and_a_chat_id_are_read_from_the_hash():
    out = _run(
        [
            {"hash": "#run/20261210-024615-6c43"},
            {"hash": "#chat/abc-123"},
            {"hash": "#overview"},
            {"hash": "#run/a%2Fb"},
            {"hash": "#run/%E0%A4%A"},
        ]
    )
    assert out[0] == {
        "head": "run",
        "detail": "20261210-024615-6c43",
        "hash": "#run/20261210-024615-6c43",
        "changed": False,
    }
    assert out[1]["head"] == "chat" and out[1]["detail"] == "abc-123"
    assert out[2]["detail"] == ""
    assert out[3]["detail"] == "a/b", "a slash in an id must survive the round trip"
    assert out[4]["detail"] == "%E0%A4%A", "a bad escape must not throw"


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_opening_the_same_thing_again_does_not_add_a_history_entry():
    out = _run(
        [
            {"hash": "#run/abc", "call": "goRun", "id": "abc"},
            {"hash": "#overview", "call": "goRun", "id": "abc"},
            {"hash": "#chat", "call": "go", "view": "chat"},
        ]
    )
    assert out[0]["changed"] is False, "the same run must not push a second entry"
    assert out[1]["hash"] == "#run/abc" and out[1]["changed"] is True
    assert out[2]["changed"] is False


def test_the_page_listens_for_back_and_forward_and_says_when_an_id_is_missing():
    source = APP.read_text(encoding="utf-8")
    assert "addEventListener('hashchange'" in source, "back and forward need a hashchange listener"
    assert "That run is not here. Pick one from the list." in source
    assert "That chat is not here. Pick one from the list." in source
    # A refresh must read the hash before the first render.
    assert "applyRoute()" in source
