"""CONTRACT.md must list every route the app serves.

A route that is not written down is a route the next person breaks.
"""

from __future__ import annotations

from pathlib import Path

from app.main import app


def _routes() -> list[str]:
    found: list[str] = []
    for route in app.routes:
        path = getattr(route, "path", "")
        if not path.startswith("/api"):
            continue
        for method in sorted((getattr(route, "methods", None) or set()) - {"HEAD", "OPTIONS"}):
            found.append(f"{method} {path}")
    return sorted(found)


def test_every_route_is_in_contract_md():
    text = (Path(__file__).resolve().parent.parent / "CONTRACT.md").read_text(encoding="utf-8")
    # The route index is a table ("| GET | `/api/x` |"), prose is a bullet
    # ("- `GET /api/x` -> ..."): strip both to one shape before the search.
    plain = " ".join(text.replace("`", "").replace("|", " ").split())
    missing = [item for item in _routes() if item not in plain]
    assert not missing, "routes missing from CONTRACT.md: " + ", ".join(missing)
