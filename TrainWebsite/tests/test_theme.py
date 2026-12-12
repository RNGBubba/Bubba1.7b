"""Piece C3: every console page uses the one theme sheet.

The pages must not carry a colour of their own. These tests read the files, so
they catch a page that grows a private palette or a page that forgets the sheet.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[1] / "web"
PAGES = ["index.html", "internals.html"]
SHEETS = ["styles.css", "snapshots.css", "chat.css", "code.css"]
COMMENT = re.compile(r"/\*.*?\*/", re.S)
COLOUR = re.compile(r"#[0-9a-fA-F]{3,8}\b|rgba?\(")
TOKEN_USE = re.compile(r"var\((--color-[a-z0-9-]+)\)")
TOKEN_DEF = re.compile(r"^\s*(--color-[a-z0-9-]+)\s*:", re.M)


def read(name: str) -> str:
    return (WEB / name).read_text(encoding="utf-8")


def without_comments(text: str) -> str:
    return COMMENT.sub("", text)


def test_each_page_links_the_theme_sheet_once_and_first():
    for page in PAGES:
        html = read(page)
        assert html.count('href="theme.css') == 1, f"{page} must link theme.css once"
        theme_at = html.index('href="theme.css')
        styles_at = html.index('href="styles.css')
        assert theme_at < styles_at, f"{page} must load theme.css before styles.css"


def test_each_page_can_switch_between_light_and_dark():
    assert 'id="cw-theme"' in read("index.html")
    assert 'id="int-theme"' in read("internals.html")
    for page in PAGES:
        html = read(page)
        assert "bubba.theme" in html, f"{page} must remember the theme choice"
        assert "dataset.theme" in html, f"{page} must apply the theme before paint"


@pytest.mark.parametrize("sheet", SHEETS)
def test_no_page_sheet_writes_a_colour(sheet):
    text = without_comments(read(sheet))
    found = sorted(set(COLOUR.findall(text)))
    assert not found, f"{sheet} writes colour values: {found}"


def test_no_page_markup_carries_an_inline_style():
    for page in PAGES:
        assert 'style="' not in read(page), f"{page} still has an inline style"


def test_every_colour_token_a_page_uses_is_defined_by_the_theme():
    theme = read("theme.css")
    defined = set(TOKEN_DEF.findall(theme))
    used: set[str] = set()
    for sheet in SHEETS:
        used.update(TOKEN_USE.findall(without_comments(read(sheet))))
    missing = sorted(used - defined)
    assert not missing, f"theme.css does not define: {missing}"


def test_light_and_dark_define_the_same_tokens():
    theme = read("theme.css")
    blocks = {}
    for name, marker in (
        ("light", ':root[data-theme="light"] {'),
        ("dark", ':root[data-theme="dark"] {'),
    ):
        start = theme.index(marker)
        blocks[name] = set(TOKEN_DEF.findall(theme[start : theme.index("}", start)]))
    assert blocks["light"] == blocks["dark"]
    assert "--color-bg" in blocks["light"]


def test_the_theme_carries_the_console_colours():
    theme = read("theme.css")
    for token in (
        "--color-bg",
        "--color-surface",
        "--color-text",
        "--color-accent",
        "--color-danger",
        "--color-warning",
        "--color-success",
        "--color-violet",
        "--color-code-bg",
    ):
        assert theme.count(f"{token}:") >= 4, (
            f"{token} must be set for light, dark and both choices"
        )
