"""Piece C1d: the Chat page model picker and the model a chat records.

The store keeps the model in the conversation file, the state payload carries the
models with their token line, and a turn for a model that is not on the port is
refused before any request reaches the server.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import chat  # noqa: E402

MODEL = "bubba-1_785b-256k-with-moe"


@pytest.fixture()
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(chat, "CHAT_DIR", tmp_path / "chat")
    (tmp_path / "chat").mkdir(parents=True, exist_ok=True)
    return chat.ChatStore()


def test_a_new_chat_records_its_model(store):
    created = store.create("Hello", MODEL)
    assert created["model"] == MODEL
    saved = json.loads((chat.CHAT_DIR / f"{created['id']}.json").read_text(encoding="utf-8"))
    assert saved["model"] == MODEL
    assert store.list()[0]["model"] == MODEL


def test_a_save_without_a_model_keeps_the_recorded_one(store):
    created = store.create("Hello", MODEL)
    store.save(created["id"], "Hello", [{"role": "user", "content": "hi"}])
    assert store.load(created["id"])["model"] == MODEL
    # A save that names another model does change it.
    store.save(created["id"], "Hello", [], model="other-model")
    assert store.load(created["id"])["model"] == "other-model"


def test_state_lists_the_models_with_their_token_line(store, monkeypatch):
    models = [
        {
            "folder": MODEL,
            "label": "Bubba 1.785B MoE",
            "local": True,
            "token_line": "1.887B params, 0 / 22T tokens, 0%",
        },
    ]
    monkeypatch.setattr(
        chat.serving,
        "manager",
        SimpleNamespace(
            models=lambda: {"models": models, "selected": MODEL, "port": 8000},
            status=lambda: {"running": False, "hint": chat.NO_SERVER},
        ),
    )
    state = store.state()
    assert state["models"] == models
    assert state["models"][0]["token_line"].endswith("0%")


def test_a_turn_for_another_model_is_refused(store, monkeypatch):
    monkeypatch.setattr(
        chat,
        "store",
        SimpleNamespace(
            server=lambda: {
                "running": True,
                "model": "exports/bubba-1_785b-256k-with-moe",
                "model_id": "exports/bubba-1_785b-256k-with-moe",
                "base_url": "http://127.0.0.1:8000/v1",
            }
        ),
    )
    turn = SimpleNamespace(
        messages=[SimpleNamespace(role="user", content="hi")],
        model="exports/bubba-154m-hf",
        system="",
        temperature=0.0,
        max_tokens=4,
        use_memory=False,
    )
    with pytest.raises(HTTPException) as caught:
        import asyncio

        asyncio.run(chat.stream(turn, SimpleNamespace()))
    assert caught.value.status_code == 409
    assert "not the model the server is running" in caught.value.detail
