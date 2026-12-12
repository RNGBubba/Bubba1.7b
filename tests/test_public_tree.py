"""The public tree guard: no weights, stores, artifacts or home paths in git.

The list comes from the plan. `.gitignore` stops a new file; this test also
catches a file that was already tracked before the rule existed.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BANNED = {
    ".gguf",
    ".safetensors",
    ".pt",
    ".bin",
    ".sqlite3",
    ".sqlite",
    ".db",
    ".parquet",
    ".npz",
}

# One or two backslashes, because JSON escapes a Windows path and plain text
# does not. Forward slashes are not matched: C:/Users/Public is a test value,
# not a home folder.
HOME = re.compile(
    r"AppData\\+Local\\+Temp"
    r"|C:\\+Users\\+[A-Za-z0-9._-]+\\"
    r"|/home/[a-z_][A-Za-z0-9._-]*/"
)


def tracked() -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files"],
        capture_output=True,
        text=True,
        check=True,
    )
    return [line for line in out.stdout.splitlines() if line]


def test_no_weights_or_store_files_are_tracked():
    bad = [path for path in tracked() if Path(path).suffix.lower() in BANNED]
    assert bad == []


def test_no_run_artifacts_are_tracked():
    bad = [path for path in tracked() if path.startswith("TrainWebsite/artifacts/")]
    assert bad == []


def test_no_env_file_is_tracked():
    bad = [
        path
        for path in tracked()
        if Path(path).name.startswith(".env") and Path(path).name != ".env.example"
    ]
    assert bad == []


def test_the_home_pattern_sees_escaped_paths():
    escaped = (
        "C:"
        + "\\" * 4
        + "Users"
        + "\\" * 4
        + "someone"
        + "\\" * 4
        + "AppData"
        + "\\" * 4
        + "Local"
        + "\\" * 4
        + "Temp"
    )
    assert HOME.search(escaped)
    assert not HOME.search("C:/Users/Public/tools")


def test_no_home_path_in_tracked_text():
    hits = []
    for path in tracked():
        try:
            text = (ROOT / path).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if HOME.search(text):
            hits.append(path)
    assert hits == []


# The public name rule. The strings are split so this file can be scanned by
# its own test without matching itself.
PRIVATE = re.compile(
    r"jona" r"than|peter" r"man|(?<![a-z0-9])mr" r"bub(?![a-z0-9])",
    re.IGNORECASE,
)
PRIVATE_BYTES = re.compile(
    b"jona" b"than|peter" b"man|(?<![a-z0-9])mr" b"bub(?![a-z0-9])",
    re.IGNORECASE,
)


def public_files() -> list[str]:
    out = subprocess.run(
        [
            "git",
            "-C",
            str(ROOT),
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return [line for line in out.stdout.splitlines() if line]


def _private_hits(paths: list[Path]) -> list[str]:
    hits = []
    for path in paths:
        try:
            data = path.read_bytes()
        except OSError:
            continue
        text = data.decode("utf-8", errors="ignore")
        if PRIVATE.search(text) or PRIVATE_BYTES.search(data):
            hits.append(path.as_posix())
    return hits


def test_no_private_name_in_public_files():
    hits = _private_hits([ROOT / path for path in public_files()])
    assert hits == [], "private name in public files: " + ", ".join(hits)


def test_the_private_name_pattern_sees_each_name():
    for name in (
        "jona" + "than",
        "JONA" + "THAN",
        "peter" + "man",
        "mr" + "bub",
        "MR" + "BUB",
    ):
        assert PRIVATE.search(name)
    assert PRIVATE.search("mr" + "bub" + "'s")
    assert not PRIVATE.search("mr" + "bub" + "ba")


def test_the_private_name_scan_finds_a_bad_file(tmp_path):
    clean = tmp_path / "clean.md"
    dirty = tmp_path / "dirty.md"
    clean.write_text("mr" + "bub" + "ba says so", encoding="utf-8")
    dirty.write_text("Jona" + "than says so", encoding="utf-8")
    assert _private_hits([clean]) == []
    assert _private_hits([dirty]) == [dirty.as_posix()]


def test_the_private_name_scan_finds_a_binary_file(tmp_path):
    binary = tmp_path / "bad.bin"
    binary.write_bytes(b"Jona" + b"than")
    assert _private_hits([binary]) == [binary.as_posix()]
