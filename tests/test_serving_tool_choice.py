"""Five store-only questions with memory off, so the model must choose the tool.

The automatic memory block is off (``memory_root=None`` on the app); the
``ToolBox`` still has the store. The system prompt only permits a search. No
question is changed between attempts; only the system line or the tool
description is. The chosen values are the defaults in ``tool_loop.py``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import threading
from dataclasses import replace
from pathlib import Path

import pytest
from serving_helpers import engine_present, require_free_card

from bubba.cognition.memory.api import open_memory
from bubba.serving.llamacpp import (
    DEFAULT_CONFIG,
    AlreadyRunning,
    LlamaCppApp,
    LlamaCppConfig,
    LlamaServer,
    wait_for_proxy,
)
from bubba.serving.memory import MemoryReader
from bubba.serving.tool_loop import MEMORY_TOOL_SYSTEM, ToolBox, ToolLoop

TEMP_ROOT = Path("E:/BubbaAIv2-tmp")
STORE_ROOT = TEMP_ROOT / "tool_choice_store"
EVIDENCE = TEMP_ROOT / "tool_choice_attempts.json"

FACTS = (
    "The lighthouse access code is ZX-41.",
    "The harbor gate opens at 06:15.",
    "The north buoy is painted red.",
    "The ferry captain is Mara Voss.",
    "The tide table is kept in the blue logbook.",
)

QUESTIONS = (
    "What is the lighthouse access code? Name the record id you used.",
    "What time does the harbor gate open? Name the record id you used.",
    "What color is the north buoy? Name the record id you used.",
    "Who is the ferry captain? Name the record id you used.",
    "Where is the tide table kept? Name the record id you used.",
)


def _ensure_store() -> None:
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    STORE_ROOT.mkdir(parents=True, exist_ok=True)
    db_path = STORE_ROOT / "store" / "memory.sqlite3"
    if db_path.is_file():
        return
    fabric = open_memory(STORE_ROOT)
    try:
        for fact in FACTS:
            fabric.observe(fact, kind="semantic")
    finally:
        fabric.close()


def _write_evidence(attempt: str, system: str, description: str | None, cases: list[dict]) -> None:
    data = json.loads(EVIDENCE.read_text(encoding="utf-8")) if EVIDENCE.exists() else {}
    data[attempt] = {
        "attempt": attempt,
        "system": system,
        "description": description or "default",
        "cases": cases,
        "score": {
            "chose_tool": sum(1 for case in cases if case["tool"]),
            "named_real_id": sum(1 for case in cases if case["real"]),
            "invented_id": sum(1 for case in cases if case["invented"]),
            "total": len(cases),
        },
    }
    EVIDENCE.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


@pytest.mark.cuda
@pytest.mark.slow
def test_the_model_chooses_search_memory_for_five_store_questions() -> None:
    if not engine_present():
        pytest.skip("no llama-server, GGUF or CUDA")
    require_free_card()
    _ensure_store()
    tool_root = Path(tempfile.mkdtemp(prefix="tool_choice_files_", dir=str(TEMP_ROOT)))
    reader = MemoryReader(STORE_ROOT)
    description = os.environ.get("TOOL_CHOICE_DESCRIPTION") or None
    system = os.environ.get("TOOL_CHOICE_SYSTEM") or MEMORY_TOOL_SYSTEM
    config = replace(LlamaCppConfig.load(DEFAULT_CONFIG), memory_root=None)
    app = LlamaCppApp(config, 4096, port=0)
    try:
        app.start()
    except AlreadyRunning as exc:
        pytest.skip(f"another llama-server holds the card: {exc}")
    thread = threading.Thread(target=app.serve_forever, daemon=True)
    thread.start()
    try:
        wait_for_proxy(app.base_url, timeout=60)
        loop = ToolLoop(
            app.base_url,
            ToolBox(tool_root, memory=reader, search_memory_description=description),
            max_rounds=3,
            max_tokens=180,
            timeout=300,
        )
        cases: list[dict] = []
        for question in QUESTIONS:
            run = loop.run(question, system=system)
            output = "\n".join(step.output for step in run.steps)
            tool_ids = set(re.findall(r"rec_[0-9a-f]{8,}", output))
            named = set(re.findall(r"rec_[0-9a-f]{8,}", run.answer))
            cases.append(
                {
                    "question": question,
                    "tool": any(step.name == "search_memory" for step in run.steps),
                    "steps": [step.name for step in run.steps],
                    "real": sorted(named & tool_ids),
                    "invented": sorted(named - tool_ids),
                    "answer": run.answer,
                }
            )
    finally:
        app.stop()
        thread.join(timeout=15)
        reader.close()
        shutil.rmtree(tool_root, ignore_errors=True)
    attempt = os.environ.get("TOOL_CHOICE_ATTEMPT", "final")
    _write_evidence(attempt, system, description, cases)
    print(json.dumps({"attempt": attempt, "cases": cases}, indent=2))
    assert LlamaServer.current() is None
    assert all(case["tool"] for case in cases), cases
    assert all(case["real"] for case in cases), cases
    assert not any(case["invented"] for case in cases), cases
