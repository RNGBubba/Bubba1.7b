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
    r"AppData\\{1,4}Local\\{1,4}Temp"
    r"|C:\\{1,4}Users\\{1,4}[A-Za-z0-9._-]+\\"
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
