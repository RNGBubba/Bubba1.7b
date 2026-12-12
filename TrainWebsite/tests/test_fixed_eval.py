"""The fixed-eval panel reads reports and shows the band, never a bare percentage."""

from __future__ import annotations

import json

from app import fixed_eval


def _write(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_reports_keep_the_band_set_size_and_seeds(tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    reports.mkdir()
    _write(
        reports / "eval_bubba-7b-a1b_2026-12-11.json",
        {
            "model": "bubba-7b-a1b",
            "eval": "data/eval/fixed_v2.jsonl",
            "date": "2026-12-11",
            "score": 120,
            "total": 300,
            "seeds": [42, 7],
            "temperature": 0.3,
            "noise": {"band_points": 5.2},
            "passes": [{"per_area": {"coding": {"pass": 30, "total": 60}}}],
            "summary": "score 120/300",
            "prompt": {"raw_prompt": False},
        },
    )
    monkeypatch.setattr(fixed_eval, "PROJECT", tmp_path)

    payload = fixed_eval.reports()

    assert payload["exists"] is True
    first = payload["items"][0]
    assert first["score"] == 120
    assert first["total"] == 300
    assert first["percent"] == 40.0
    assert first["band_points"] == 5.2
    assert first["has_band"] is True
    assert first["seeds"] == [42, 7]
    assert first["per_area"]["coding"]["pass"] == 30


def test_one_report_per_model_and_a_missing_folder_is_empty(tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    reports.mkdir()
    for name, score in (("eval_m_old.json", 10), ("eval_m_new.json", 20)):
        _write(
            reports / name,
            {"model": "m", "score": score, "total": 300, "noise": {"band_points": 5.0}},
        )
    monkeypatch.setattr(fixed_eval, "PROJECT", tmp_path)
    payload = fixed_eval.reports()
    assert len(payload["items"]) == 1
    assert payload["items"][0]["score"] == 20

    monkeypatch.setattr(fixed_eval, "PROJECT", tmp_path / "gone")
    empty = fixed_eval.reports()
    assert empty["exists"] is False
    assert empty["items"] == []
