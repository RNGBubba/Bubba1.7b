"""The benchmark panel reads report folders and never starts anything."""

from __future__ import annotations

import json

from app import config, evalscope


def test_reports_reads_scores_and_skips_folders_without_them(tmp_path, monkeypatch):
    root = tmp_path / "evalscope"
    (root / "reports" / "smoke").mkdir(parents=True)
    good = root / "reports" / "bubba-7b-a1b-step000000-before-20261211-1200"
    good.mkdir()
    (good / "scores.json").write_text(
        json.dumps(
            {
                "model": "bubba-7b-a1b",
                "stage": "before",
                "steps": 0,
                "scores": {
                    "humaneval": {
                        "pretty": "HumanEval",
                        "metric": "accuracy",
                        "score": 0.2,
                        "num": 5,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "EVALSCOPE", root)

    payload = evalscope.reports()

    assert payload["exists"] is True
    assert payload["root"] == str(root / "reports")
    names = [item["name"] for item in payload["items"]]
    assert names[0] == "bubba-7b-a1b-step000000-before-20261211-1200"
    first = payload["items"][0]
    assert first["stage"] == "before"
    assert first["scores"]["humaneval"]["score"] == 0.2
    assert payload["items"][1]["has_scores"] is False


def test_reports_on_a_missing_folder_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "EVALSCOPE", tmp_path / "gone")
    payload = evalscope.reports()
    assert payload["exists"] is False
    assert payload["items"] == []
