"""A collapsed answer is scored as a failure, kept in the report, and fails the run.

No model is loaded: ``_finish`` is the function that decides the score summary,
the report fields and the exit code. The loader is the same file the CLI runs.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "run_eval_under_test", ROOT / "scripts" / "run_eval.py"
)
assert SPEC is not None and SPEC.loader is not None
run_eval = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = run_eval
SPEC.loader.exec_module(run_eval)


def _args(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        eval=tmp_path / "eval.jsonl",
        out=tmp_path / "report.json",
        gguf=None,
        raw_prompt=False,
    )


def _pass(failures: list[dict]) -> list[dict]:
    return [
        {
            "seed": 42,
            "temperature": 0.0,
            "score": 1,
            "total": 2,
            "per_area": {"reasoning": {"pass": 1, "total": 2}},
            "notes": 0,
            "collapsed": len(failures),
            "failures": failures,
        }
    ]


def test_a_collapsed_answer_keeps_its_id_and_fails_the_run(tmp_path: Path, capsys) -> None:
    items = [{"id": "q1", "area": "reasoning"}, {"id": "q2", "area": "reasoning"}]
    rows = [
        {
            "id": "q1",
            "reason": "the last 15 tokens are the same token (id 11)",
            "answer": " Paris###############",
        }
    ]
    failures = [
        {"id": "q1", "area": "reasoning", "reasons": ["collapsed"], "notes": [], "answer": ""}
    ]
    code = run_eval._finish(
        _args(tmp_path),
        items,
        _pass(failures),
        "fake",
        "fake card",
        {},
        [42],
        0.0,
        collapse_rows=rows,
        wall_s=1.5,
    )
    assert code == 1
    printed = capsys.readouterr().out
    assert "COLLAPSED: 1 answer(s)" in printed
    assert "q1" in printed
    assert "wall 1.5s, 0.75s per item" in printed
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["collapsed"] == 1
    assert report["collapse_failures"] == rows
    assert report["failures"][0]["id"] == "q1"
    assert report["device"] == "fake card"
    assert report["wall_s"] == 1.5
    assert report["per_item_s"] == 0.75


def test_a_clean_run_returns_zero(tmp_path: Path) -> None:
    items = [{"id": "q1", "area": "reasoning"}]
    passes = _pass([])
    passes[0]["score"] = 1
    passes[0]["total"] = 1
    code = run_eval._finish(
        _args(tmp_path), items, passes, "fake", "fake card", {}, [42], 0.0, collapse_rows=[]
    )
    assert code == 0
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["collapsed"] == 0
    assert report["collapse_failures"] == []
