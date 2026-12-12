"""The path and command guard for the Code tab (piece 5).

Every file the model touches goes through :func:`resolve_inside`. It refuses a
path that leaves the chosen folder, a path with ``..``, an absolute path, and any
path whose real location (after symlinks and junctions) leaves the folder or
lands in a folder that is read-only for this feature.

Reads are allowed in more places than writes, but neither enters ``.git``,
``.venv``, ``__pycache__``, ``store/``, ``vault/``, ``checkpoints/``, ``runs/``,
``exports/`` or ``audit/``: a task that could read the memory store or a training
export would leak the owner's data into a prompt.

Commands come from an allowlist with no shell: no pipes, no redirects, no
chaining, no delete or move.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from . import config

# Never read or written by a task, at any depth.
BLOCKED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        "store",
        "vault",
        "checkpoints",
        "runs",
        "exports",
        "audit",
        ".mypy_cache",
        ".pytest_cache",
        "node_modules",
    }
)
BLOCKED_LOWER = frozenset(name.lower() for name in BLOCKED_DIRS)
MAX_READ_BYTES = 200_000
MAX_WRITE_BYTES = 200_000
MAX_LIST_ENTRIES = 400
TEXT_SNIFF_BYTES = 4096

INTERPRETERS = frozenset({"python", "py", "pytest", "ruff", "npm", "node"})
GIT_SUBCOMMANDS = frozenset({"status", "diff", "log"})
# Commands that cannot change a file: the owner may let these run alone.
SAFE_COMMANDS = frozenset({("git", "status"), ("git", "diff"), ("git", "log"), ("ruff", "check")})
# Inline code turns an allowlisted interpreter into a shell.
FORBIDDEN_FLAGS = frozenset({"-c", "-e", "--eval", "-Command", "-EncodedCommand", "/c", "-exec"})
# Flags that write a file or read outside the folder: a safe command stops
# being safe with any of them (git diff --output=x wrote anywhere).
WRITING_FLAGS = ("--output", "--output-file", "--add-noqa", "--fix", "--unsafe-fixes")
OUTSIDE_FLAGS = ("--no-index", "--ext-diff", "--exec-path", "--config-env")
# A ``-m`` module that installs code or opens a network port is not a check.
FORBIDDEN_MODULES = frozenset({"pip", "ensurepip", "venv", "http.server", "webbrowser", "idlelib"})
FORBIDDEN_NPM = frozenset({"install", "ci", "exec", "publish", "link", "adduser"})
FORBIDDEN_TOKENS = frozenset(
    {
        "|",
        ">",
        "<",
        "&",
        ";",
        "&&",
        "||",
        "`",
        "$(",
        "\n",
        "\r",
        "rm",
        "del",
        "erase",
        "rd",
        "rmdir",
        "mv",
        "move",
        "ren",
        "rename",
        "format",
        "shutdown",
        "taskkill",
        "start",
        "call",
        "powershell",
        "cmd",
        "bash",
        "sh",
        "curl",
        "wget",
    }
)
WINDOWS_RESERVED = re.compile(r"^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?$", re.I)


class GuardError(Exception):
    """A refusal with a message a person can read on the page."""


def resolve_root(folder: str) -> Path:
    """The chosen folder, as a real directory. It must already exist."""

    raw = str(folder or "").strip().strip('"')
    if not raw:
        raise GuardError("choose a folder first")
    if "\x00" in raw:
        raise GuardError("that path is not valid")
    root = Path(raw).expanduser()
    try:
        if not root.is_dir():
            raise GuardError(f"{raw} is not a folder")
        return root.resolve()
    except OSError as exc:
        raise GuardError(f"cannot open {raw}: {exc}") from exc


def _relative_parts(raw: str) -> tuple[Path, list[str]]:
    """Check the written path itself: no drive, no absolute, no ``..``."""

    text = str(raw or "").strip()
    if not text:
        text = "."
    if "\x00" in text:
        raise GuardError("that path is not valid")
    if len(text) > 400:
        raise GuardError("that path is too long")
    candidate = Path(text)
    if candidate.drive or candidate.is_absolute():
        raise GuardError("use a path inside the folder, not an absolute path")
    parts: list[str] = []
    for part in text.replace("\\", "/").split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            raise GuardError("a path may not contain ..")
        if part.lower() in BLOCKED_LOWER:
            raise GuardError(f"{part} is read-only for this feature")
        if WINDOWS_RESERVED.match(part):
            raise GuardError(f"{part} is a reserved name")
        if os.name == "nt":
            # ``a.txt:stream`` writes a hidden alternate data stream: no diff,
            # no undo, and the page cannot show it.
            if ":" in part:
                raise GuardError("a path may not hold ':'")
            if part != part.rstrip(" ."):
                raise GuardError("a name may not end with a dot or a space")
        parts.append(part)
    return candidate, parts


def display(rel: Path | str) -> str:
    """A path as the page shows it: forward slashes, relative to the folder."""

    text = str(rel).replace("\\", "/").strip("/")
    return text or "."


def resolve_inside(root: Path, raw: str, *, write: bool = False) -> Path:
    """Absolute real path inside ``root``, or a plain refusal.

    ``Path.resolve()`` follows symlinks and junctions, so a link that points out
    of the folder fails the containment test rather than being trusted.
    """

    _, parts = _relative_parts(raw)
    root = root.resolve()
    # A small model often repeats the open folder's name in the path it asks
    # for, so "code-audit/hello.py" inside "code-audit" means "hello.py". One
    # leading part is dropped, and the result is checked like any other path:
    # it still has to resolve inside the folder, and ".." and absolute paths
    # are refused before this line.
    if len(parts) > 1 and root.name and parts[0].casefold() == root.name.casefold():
        parts = parts[1:]
    target = root.joinpath(*parts) if parts else root
    try:
        real = target.resolve()
    except OSError as exc:
        raise GuardError(f"cannot resolve {display(raw)}: {exc}") from exc
    if not real.is_relative_to(root):
        raise GuardError(f"{display(raw)} points outside the chosen folder")
    relative = real.relative_to(root)
    for part in relative.parts:
        if part.lower() in BLOCKED_LOWER:
            raise GuardError(f"{part} is read-only for this feature")
    if write:
        if real == root:
            raise GuardError("write a file, not the folder itself")
        if target.is_symlink():
            raise GuardError(f"{display(raw)} is a link; writing through a link is refused")
        if not real.parent.is_dir():
            raise GuardError(f"the folder for {display(raw)} does not exist")
        if relative.suffix in {".pem", ".key", ".pfx", ".p12"}:
            raise GuardError("key files cannot be written by a task")
    return real


def _is_text(data: bytes) -> bool:
    return b"\x00" not in data[:TEXT_SNIFF_BYTES]


def read_file(root: Path, raw: str) -> dict[str, Any]:
    """Read one text file inside the folder, bounded in size."""

    path = resolve_inside(root, raw)
    if not path.is_file():
        raise GuardError(f"{display(raw)} is not a file")
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            data = handle.read(MAX_READ_BYTES + 1)
    except OSError as exc:
        raise GuardError(f"cannot read {display(raw)}: {exc}") from exc
    if not _is_text(data):
        raise GuardError(f"{display(raw)} looks like a binary file")
    truncated = len(data) > MAX_READ_BYTES
    text = data[:MAX_READ_BYTES].decode("utf-8", errors="replace")
    return {
        "path": display(path.relative_to(root)),
        "text": text,
        "bytes": size,
        "truncated": truncated,
    }


def write_file(root: Path, raw: str, content: Any) -> dict[str, Any]:
    """Write one text file inside the folder. Returns the byte sizes."""

    if not isinstance(content, str):
        raise GuardError("the content must be a string")
    blob = content.encode("utf-8")
    if len(blob) > MAX_WRITE_BYTES:
        raise GuardError(f"the content is larger than {MAX_WRITE_BYTES} bytes")
    path = resolve_inside(root, raw, write=True)
    before = b""
    if path.exists():
        if not _is_text(path.read_bytes()[:TEXT_SNIFF_BYTES]):
            raise GuardError(f"{display(raw)} is binary; refusing to overwrite it")
        before = path.read_bytes()
    try:
        path.write_bytes(blob)
    except OSError as exc:
        raise GuardError(f"cannot write {display(raw)}: {exc}") from exc
    return {
        "path": display(path.relative_to(root.resolve())),
        "bytes_before": len(before),
        "bytes_after": len(blob),
        "created": not before,
        "before": before.decode("utf-8", errors="replace"),
        "after": content,
    }


def list_folder(root: Path, raw: str) -> dict[str, Any]:
    """One folder inside the chosen folder: names, sizes, no blocked entries."""

    path = resolve_inside(root, raw)
    if not path.is_dir():
        raise GuardError(f"{display(raw)} is not a folder")
    entries: list[dict[str, Any]] = []
    try:
        children = sorted(path.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower()))
    except OSError as exc:
        raise GuardError(f"cannot list {display(raw)}: {exc}") from exc
    for child in children:
        if child.name.lower() in BLOCKED_LOWER:
            continue
        try:
            is_dir = child.is_dir()
            size = 0 if is_dir else child.stat().st_size
        except OSError:
            continue
        entries.append({"name": child.name, "dir": is_dir, "bytes": size})
        if len(entries) >= MAX_LIST_ENTRIES:
            break
    return {"path": display(path.relative_to(root.resolve())), "entries": entries}


def tree_summary(root: Path, *, max_entries: int = 60, depth: int = 2) -> str:
    """A short tree for the model's prompt: two levels, no blocked folders."""

    lines: list[str] = []

    def walk(folder: Path, prefix: str, level: int) -> None:
        if len(lines) >= max_entries:
            return
        try:
            children = sorted(
                folder.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower())
            )
        except OSError:
            return
        for child in children:
            if len(lines) >= max_entries:
                return
            if child.name.lower() in BLOCKED_LOWER:
                continue
            if child.is_dir():
                lines.append(f"{prefix}{child.name}/")
                if level < depth:
                    walk(child, prefix + "  ", level + 1)
            else:
                lines.append(f"{prefix}{child.name}")

    if root.is_dir():
        walk(root, "", 1)
    if not lines:
        return "(empty folder)"
    return "\n".join(lines)


def _refuse_outside_word(word: str) -> None:
    """No command word may name a path outside the folder."""

    lowered = word.lower()
    for flag in OUTSIDE_FLAGS:
        if lowered.startswith(flag):
            raise GuardError(f"{word} is not allowed: it can read outside the folder")
    values = [word]
    if "=" in word:
        values.append(word.split("=", 1)[1])
    for value in values:
        text = value.replace("\\", "/")
        if re.match(r"^[A-Za-z]:", text) or text.startswith("//"):
            raise GuardError(f"{word} points outside the folder")
        if ".." in text.split("/"):
            raise GuardError(f"{word} points outside the folder")


def check_command(argv: Any) -> tuple[list[str], str]:
    """Validate one command. Returns ``(argv, kind)`` with kind ``safe``/``ask``."""

    if isinstance(argv, str):
        raise GuardError("give the command as a list of words, not one string")
    if not isinstance(argv, list) or not argv:
        raise GuardError("the command must be a non-empty list of words")
    words: list[str] = []
    for item in argv:
        if not isinstance(item, str):
            raise GuardError("every command word must be a string")
        word = item.strip()
        if not word:
            raise GuardError("a command word is empty")
        lowered = word.lower()
        if lowered in FORBIDDEN_TOKENS or any(token in word for token in ("|", ";", "`", "$(")):
            raise GuardError(f"{word!r} is not allowed in a command")
        if lowered in FORBIDDEN_FLAGS:
            raise GuardError(f"{word} runs inline code, which this feature does not allow")
        if "\n" in word or "\r" in word:
            raise GuardError("a command word may not hold a line break")
        _refuse_outside_word(word)
        words.append(word)
    program = Path(words[0]).name.lower()
    if program.endswith(".exe"):
        program = program[:-4]
    if program in {"python", "py"}:
        program = "python"
    if program in INTERPRETERS:
        if len(words) > 1 and words[1].startswith("-") and words[1].lower() in FORBIDDEN_FLAGS:
            raise GuardError("that interpreter flag is not allowed")
        if program in {"python", "py"} and len(words) > 2 and words[1] == "-m":
            module = words[2].lower()
            installs = module in FORBIDDEN_MODULES or module.split(".")[0] in {
                "pip",
                "ensurepip",
                "venv",
            }
            if installs:
                raise GuardError(f"python -m {module} is not a check; this feature does not run it")
        if program == "npm" and len(words) > 1 and words[1].lower() in FORBIDDEN_NPM:
            raise GuardError(f"npm {words[1].lower()} is not a check; this feature does not run it")
        # A flag that rewrites files is a write, and writes go through the
        # ``write`` action: ``ruff check --fix`` is refused, not approved.
        if any(word.lower().startswith(WRITING_FLAGS) for word in words[1:]):
            raise GuardError("that option writes files; a task writes with the write action")
        first = words[1].lower() if len(words) > 1 else ""
        safe = (program, first) in SAFE_COMMANDS
        return words, "safe" if safe else "ask"
    if program == "git":
        if len(words) < 2 or words[1].lower() not in GIT_SUBCOMMANDS:
            raise GuardError("git is allowed only for status, diff and log")
        if any(word.lower().startswith(WRITING_FLAGS) for word in words[2:]):
            raise GuardError("that git option writes a file, which is not allowed")
        return words, "safe"
    raise GuardError(
        "that program is not in the allowlist: python, py, pytest, ruff, npm, node, "
        "git status, git diff, git log"
    )


def command_program(argv: list[str]) -> list[str]:
    """The argv to run, using the console's own Python and tools.

    ``python`` and ``py`` become the interpreter that runs the console, and
    ``pytest``/``ruff`` resolve to the ones beside it, so a task does not fail
    only because those tools are not on PATH.
    """

    if not argv:
        return argv
    name = Path(argv[0]).name.lower()
    if name.endswith(".exe"):
        name = name[:-4]
    if name in {"python", "py"}:
        return [sys.executable, *argv[1:]]
    if name in {"pytest", "ruff"} and shutil.which(argv[0]) is None:
        beside = Path(sys.executable).with_name(f"{name}.exe")
        if beside.is_file():
            return [str(beside), *argv[1:]]
    return list(argv)


def default_folder() -> str:
    """The suggestion the picker shows: the project, else the home folder."""

    project = Path(config.PROJECT)
    if project.is_dir():
        return str(project)
    return str(Path.home())


def _drives() -> list[str]:
    if os.name != "nt":
        return ["/"]
    found = []
    for letter in "CDEFGHIJKLMNOPQRSTUVWXYZ":
        root = f"{letter}:\\"
        if Path(root).is_dir():
            found.append(root)
    return found


def browse(raw: str) -> dict[str, Any]:
    """Folders one level below ``raw``, for the page's folder picker.

    This lists the computer, not the task folder: the owner chooses the task
    folder here. Files are not listed and not read.
    """

    text = str(raw or "").strip().strip('"')
    path = Path(text).expanduser() if text else Path(default_folder())
    if not path.is_absolute():
        raise GuardError(f"the picker needs a full path such as {default_folder()}")
    try:
        path = path.resolve()
    except OSError as exc:
        raise GuardError(f"cannot open {text}: {exc}") from exc
    if not path.is_dir():
        raise GuardError(f"{path} is not a folder")
    entries: list[dict[str, Any]] = []
    try:
        children = sorted(path.iterdir(), key=lambda item: item.name.lower())
    except OSError as exc:
        raise GuardError(f"cannot list {path}: {exc}") from exc
    for child in children:
        try:
            if not child.is_dir():
                continue
        except OSError:
            continue
        entries.append({"name": child.name, "path": str(child)})
        if len(entries) >= 500:
            break
    parent = path.parent if path.parent != path else None
    return {
        "path": str(path),
        "parent": str(parent) if parent is not None else None,
        "roots": _drives(),
        "entries": entries,
    }
