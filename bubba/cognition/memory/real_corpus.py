"""Read the project's real words into fixed-size, traceable chunks.

The real-content store is built from the vault, root docs, plan and report
notes, and code comments/docstrings. It is not built from this module's own
tests or from generated build output.

Chunk rule: 96 characters of body with 16 characters of overlap. Each stored
chunk carries the relative file path and the Markdown heading (or code
docstring/comment owner) in both its text and its metadata. The body hash is
used for exact de-duplication, so two overlapping windows that produce the
same normalized text are stored once.

The chunker is deterministic: the same checkout gives the same chunks in the
same order.
"""

from __future__ import annotations

import ast
import hashlib
import io
import re
import tokenize
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from ...util import normalize_text

CHUNK_CHARS = 96
OVERLAP = 16
MIN_CHUNK_CHARS = 32
MAX_RECORDS = 10_000

_EXCLUDED_PARTS = {
    ".git",
    ".venv",
    ".cache",
    ".pytest_cache",
    "__pycache__",
    "store",
    "real-store",
    "data",
    "tools",
    "proofs",
    "node_modules",
}
_CODE_ROOTS = ("bubba", "scripts", "tests", "TrainWebsite")
_DOC_ROOTS = (
    "vault",
    "plans",
    "reports",
    "toolbox",
    "inbox",
)
_ROOT_DOCS = (
    "README.md",
    "INVENTORY.md",
    "bubba-ai-the-end-goal-and-the-plan-to-it.md",
    "TrainWebsite/CONTRACT.md",
)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass(frozen=True)
class RealChunk:
    ordinal: int
    path: str
    heading: str
    body: str
    text: str
    body_hash: str
    source_label: str

    def meta(self) -> dict:
        return {
            "path": self.path,
            "heading": self.heading,
            "chunk": self.ordinal,
            "source": self.source_label,
            "corpus": "real-project-content",
        }


def _included_file(path: Path, root: Path) -> bool:
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        return False
    if any(part in _EXCLUDED_PARTS for part in parts):
        return False
    if path.name.startswith("."):
        return False
    return path.suffix.lower() in {".md", ".txt", ".py"}


def _markdown_sections(text: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    sections: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    body: list[str] = []

    def flush() -> None:
        if not body:
            return
        heading = " > ".join(title for _level, title in stack) or "preamble"
        content = "\n".join(body).strip()
        if content:
            sections.append((heading, content))
        body.clear()

    for line in lines:
        match = _HEADING_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            title = match.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
        else:
            body.append(line)
    flush()
    return sections


def _code_sections(text: str) -> list[tuple[str, str]]:
    """Comments and docstrings, each with a stable owner heading."""

    sections: list[tuple[str, str]] = []
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return sections

    def owner(node: ast.AST) -> str:
        names: list[str] = []
        current = node
        while current is not None:
            name = getattr(current, "name", None)
            if name:
                names.append(str(name))
            current = getattr(current, "parent", None)
        return ".".join(reversed(names)) or "module"

    for node in ast.walk(tree):
        setattr(node, "parent", getattr(node, "parent", None))
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            setattr(child, "parent", node)
    for node in ast.walk(tree):
        if not isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            continue
        doc = ast.get_docstring(node, clean=False)
        if doc:
            sections.append((owner(node), doc.strip()))

    comments: dict[str, list[str]] = defaultdict(list)
    try:
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type != tokenize.COMMENT:
                continue
            line = token.start[0]
            candidates = [
                node
                for node in ast.walk(tree)
                if isinstance(
                    node,
                    (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
                )
                and getattr(node, "lineno", 1) <= line <= getattr(node, "end_lineno", line)
            ]
            chosen = candidates[-1] if candidates else tree
            comments[owner(chosen)].append(token.string.lstrip("# ").rstrip())
    except (tokenize.TokenError, IndentationError):
        pass
    for heading, lines in comments.items():
        content = "\n".join(line for line in lines if line).strip()
        if content:
            sections.append((f"comments: {heading}" if heading != "module" else "comments", content))
    return sections


def _windows(body: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP) -> Iterator[str]:
    if len(body) <= size:
        if len(body) >= MIN_CHUNK_CHARS:
            yield body
        return
    step = max(1, size - overlap)
    for start in range(0, len(body), step):
        window = body[start : start + size].strip()
        if len(window) >= MIN_CHUNK_CHARS:
            yield window
        if start + size >= len(body):
            break


def _make_chunk(
    ordinal: int,
    path: str,
    heading: str,
    body: str,
    *,
    keep_heading: bool = True,
) -> RealChunk:
    normalized = normalize_text(body)
    body_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    label = f"{path}#{heading}"
    header = (
        f"[source: {path} | heading: {heading}]\n"
        if keep_heading
        else f"[source: {path}]\n"
    )
    return RealChunk(
        ordinal=ordinal,
        path=path,
        heading=heading,
        body=body,
        text=header + body,
        body_hash=body_hash,
        source_label=label,
    )


def _source_files(root: Path) -> list[Path]:
    files: set[Path] = set()
    for name in _ROOT_DOCS:
        path = root / name
        if path.is_file():
            files.add(path)
    for directory in _DOC_ROOTS:
        base = root / directory
        if not base.is_dir():
            continue
        for suffix in ("*.md", "*.txt"):
            files.update(path for path in base.rglob(suffix) if _included_file(path, root))
    for directory in _CODE_ROOTS:
        base = root / directory
        if base.is_dir():
            files.update(path for path in base.rglob("*.py") if _included_file(path, root))
    def priority(path: Path) -> tuple[int, str]:
        relative = path.relative_to(root).as_posix()
        if relative.startswith("vault/"):
            return (0, relative)
        if relative in _ROOT_DOCS:
            return (1, relative)
        if relative.startswith("plans/"):
            return (2, relative)
        if relative.startswith("reports/") or relative.startswith("toolbox/"):
            return (3, relative)
        return (4, relative)

    # The first 10,000 records must include every vault note named by the real
    # question set. Vault and root docs therefore lead; code comments fill the
    # remaining room. Lexicographic order alone would put vault last.
    return sorted(files, key=priority)


def iter_real_chunks(
    root: Path,
    *,
    dedupe: bool = True,
    chunk_chars: int = CHUNK_CHARS,
    overlap: int = OVERLAP,
    keep_heading: bool = True,
) -> Iterator[RealChunk]:
    """Yield chunks in stable path/heading/offset order.

    ``dedupe=False`` yields duplicate bodies so the ingest can count and
    report them. ``chunk_chars`` and ``overlap`` are the measured rule; the
    defaults are the adopted 96/16 rule. ``keep_heading=False`` drops the
    heading from the text but keeps it in ``meta()`` so a hit stays traceable
    and the same gold heading can still be checked.
    """

    size = int(chunk_chars)
    step_overlap = int(overlap)
    if size < MIN_CHUNK_CHARS:
        raise ValueError(f"chunk_chars must be at least {MIN_CHUNK_CHARS}")
    if step_overlap < 0 or step_overlap >= size:
        raise ValueError("overlap must be at least 0 and smaller than chunk_chars")
    seen: set[str] = set()
    ordinal = 0
    for path in _source_files(root):
        relative = path.relative_to(root).as_posix()
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if path.suffix.lower() == ".py":
            sections = _code_sections(text)
        else:
            sections = _markdown_sections(text)
        for heading, body in sections:
            for window in _windows(body, size=size, overlap=step_overlap):
                chunk = _make_chunk(
                    ordinal + 1,
                    relative,
                    heading,
                    window,
                    keep_heading=keep_heading,
                )
                if dedupe:
                    if chunk.body_hash in seen:
                        continue
                    seen.add(chunk.body_hash)
                ordinal += 1
                yield chunk


def chunk_count(
    root: Path,
    limit: int | None = None,
    *,
    dedupe: bool = True,
    chunk_chars: int = CHUNK_CHARS,
    overlap: int = OVERLAP,
    keep_heading: bool = True,
) -> int:
    count = 0
    for _chunk in iter_real_chunks(
        root,
        dedupe=dedupe,
        chunk_chars=chunk_chars,
        overlap=overlap,
        keep_heading=keep_heading,
    ):
        count += 1
        if limit is not None and count >= limit:
            break
    return count


def corpus_digest(root: Path) -> dict[str, object]:
    """Hash the exact source files used by the real corpus.

    The digest covers the relative path and bytes of every file that
    ``_source_files`` accepts, so a chunk experiment can prove it read one
    frozen snapshot rather than a tree another owner was editing.
    """

    root = Path(root).resolve()
    digest = hashlib.sha256()
    files: list[str] = []
    for path in _source_files(root):
        relative = path.relative_to(root).as_posix()
        data = path.read_bytes()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(data)
        digest.update(b"\0")
        files.append(relative)
    return {
        "root": str(root),
        "sha256": digest.hexdigest(),
        "files": files,
        "file_count": len(files),
    }


__all__ = [
    "CHUNK_CHARS",
    "MAX_RECORDS",
    "MIN_CHUNK_CHARS",
    "OVERLAP",
    "RealChunk",
    "chunk_count",
    "corpus_digest",
    "iter_real_chunks",
]
