"""Fast tests for the moved lock, state store and compatibility paths."""

from __future__ import annotations

from bubba.serving.llama_lifecycle import ServerState, _FileLock
from bubba.serving.llamacpp import LlamaCppConfig, LlamaServer


def test_state_round_trip_and_tail(tmp_path):
    store = ServerState(tmp_path)
    assert store.current() is None
    store.write({"pid": 7, "port": 9000})
    assert store.current() == {"pid": 7, "port": 9000}
    store.log_path.write_text("first\nlast\n", encoding="utf-8")
    assert store.tail(1) == "last"
    store.clear()
    assert store.current() is None


def test_file_lock_is_exclusive_and_releases(tmp_path):
    first = _FileLock(tmp_path / "server.lock")
    second = _FileLock(tmp_path / "server.lock")
    try:
        assert first.acquire()
        assert not second.acquire()
    finally:
        first.release()
    try:
        assert second.acquire()
    finally:
        second.release()


def test_server_keeps_the_log_path_compatibility(tmp_path):
    config = LlamaCppConfig.load()
    server = LlamaServer(config, 4096)
    assert server.log_path == server.store.log_path
    assert server.state_path == server.store.path
    assert server.lock_path == server.store.lock_path
