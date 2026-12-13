#!/usr/bin/env python3
"""Answer one question: is this tree fit to publish?

The report is short. Exit 0 means every rule passed. Exit 1 means at least one
rule failed; the report names the rule and the evidence.

The public-file and secret checks reuse the standing guards in ``tests/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

import test_public_tree as tree_guard  # noqa: E402
import test_secrets_hygiene as secret_guard  # noqa: E402

MAX_BYTES = 10 * 1024 * 1024
MIN_NOTE_BODY = 200
HISTORY_MARKER = "release/PUBLISHED_ID"
LOCAL_ID_MARKER = "release/PUBLISHED_LOCAL"
SIZE_REASON = "source and notes are far below this; weights are gigabytes"

EXTRA_WEIGHT_SUFFIXES = {".ckpt", ".pth", ".onnx"}
FORBIDDEN_PREFIXES = (
    "checkpoints/",
    "exports/",
    "snapshots/",
    "store/",
    "real-store/",
    "TrainWebsite/artifacts/",
    "TrainWebsite/data/",
    "TrainWebsite/exports/",
    "TrainWebsite/runs/",
)
REQUIRED_SECTIONS = (
    "What this is",
    "What you need",
    "How to run it",
    "How to train your own",
    "How memory works",
    "Licence and status",
)
README_LIMIT = 90
README_WARN = 80
MAX_FENCE_LINES = 8
MAX_TABLE_ROWS = 4
MAX_BADGES = 3
HASH40 = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{40}(?![0-9a-fA-F])")
TEST_COUNT = re.compile(
    r"(?i)\b\d[\d,]*\s+(?:tests?|passed|failed|skipped)\b|"
    r"\b(?:tests?|passed|failed|skipped)\s*[:=]?\s*\d[\d,]*\b|"
    r"\btest[- ]counts?\b"
)
RUN_PROOF_PATH = re.compile(
    r"(?i)(?:\b(?:runs?|proofs?|artifacts?)/|"
    r"(?:[A-Za-z]:[\\/]|/)[^\s`<>|]*\b(?:runs?|proofs?|artifacts?)\b)"
)
BADGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
VAULT_LINK = re.compile(r"\]\(vault/[^)]+\)")
NUMBER = re.compile(
    r"(?<![\w.])\$?\d[\d,]*(?:\.\d+)?"
    r"(?:\s*(?:GB|MB|MiB|GiB|M|B|ms|s|%|million|tokens?|records?|tests?))?"
)
ESTIMATE = re.compile(r"(?i)\bestimat(?:e|ed|es|ing)?\b|\bnot measured\b")
MODEL_OR_QUANT = re.compile(
    r"(?i)\b1\.7B\b|\b(?:F\d+|Q\d+(?:_[A-Z0-9]+)+)\b"
)
SECTION_TERM = re.compile(r"(?i)\bSection\s+\d+[a-z]?\b")
LICENCE_NUMBER = re.compile(
    r"(?i)\$?10\s*million(?:\s+US\s+dollars\s+a\s+year)?|\$?10M\b|"
    r"LFM Open License v\d+(?:\.\d+)*"
)
CODE_NOTE_FALLBACK = (
    ("scripts/", "vault/80 Release/Publish Routine 2026-12-12.md"),
    ("configs/", "vault/50 Website/Pages/Setup.md"),
    ("TrainWebsite/app/", "vault/50 Website/Pages/Setup.md"),
    ("TrainWebsite/web/", "vault/50 Website/Pages/Setup.md"),
    ("TrainWebsite/tests/", "vault/50 Website/Pages/Setup.md"),
    ("bubba/", "vault/10 Architecture/The llama.cpp Serving Path.md"),
    ("tests/", "vault/60 Testing/60 Testing.md"),
    ("tools/", "vault/10 Architecture/The llama.cpp Serving Path.md"),
    ("Start-TrainWebsite.cmd", "vault/00 Start Here/How to Run It.md"),
    ("setup.ps1", "vault/00 Start Here/How to Run It.md"),
    ("start.ps1", "vault/00 Start Here/How to Run It.md"),
)
ENV_CODE_SUFFIXES = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".sh", ".ps1", ".bat", ".cmd",
    ".c", ".h", ".cpp", ".rs", ".go", ".java", ".rb",
}

TOKEN_PATTERNS = {
    name: re.compile(pattern.pattern, re.IGNORECASE)
    for name, pattern in secret_guard.PATTERNS.items()
}
PRIVATE_KEY = re.compile(
    r"-----BEGIN " + r"(?:RSA |EC |OPENSSH )?PRIVATE " + r"KEY-----"
)
ENV_ASSIGN = re.compile(
    r"(?m)^\s*[A-Z][A-Z0-9_]*(?:TOKEN|SECRET|KEY|PASSWORD)\s*=\s*"
    r"[\"']?[A-Za-z0-9_./:+-]{6,}[\"']?\s*$"
)
BROAD_HISTORY = (
    r"jona.?than|peter.?man|mr.?bub|appdata|/home/|[a-z]:\\+users|"
    r"hf_|sk-|ghp_|akia|private key|token|secret|password|key="
)
PERFORMANCE = re.compile(
    r"tok(?:en)?s?\s*/\s*s\b|tokens?\s+per\s+second\b|\bGiB\b|"
    r"\b\d[\d,.]*\s*(?:ms|milliseconds?|seconds?|s)\b|"
    r"\btimes\s+slower\b|\b\d[\d,.]*\s*steps?\b",
    re.IGNORECASE,
)
MEMORY_UNIT = re.compile(r"\bMiB\b", re.IGNORECASE)
MEMORY_CONTEXT = re.compile(
    r"\b(?:peak|memory|VRAM|cache|spills?|fits?|cost|budget)\b",
    re.IGNORECASE,
)
CARD_WORD = re.compile(r"\b(?:RTX|GPU|NVIDIA|card)\b", re.IGNORECASE)
DATE = re.compile(r"\b20\d\d-\d\d-\d\d\b")

# The five files that carry the licence credit. Their bytes and this sentence
# are protected by the rename pass; the release check fails on either change.
PROTECTED_CREDITS = {
    "NOTICE.md": "554bebe591938ef5d31e2143d901b9262c9f15d10b36496dbee8ecbd593867ae",
    "MODEL_CARD.md": "8f9692651fa0cd1156203ec7ca7152a6454f6d38ab671da507e617dd0a64cc8f",
    "release/DERIVATIVE_STATEMENT.md": "bb8817b6f702ee8788021ca628c7a5b1ffbade6e1ac6c23722b99c066749446e",
    "release/HF_MODEL_CARD.md": "cd13f87b403feafdbbbec614d39e0536147c5022a635fb878e588be7f512a7be",
    "vault/80 Release/Licence.md": "8f058891e8fb64381ea3873dc4ffb10ccb0087a7c6a200f67e29581752833e89",
}
LICENCE_CREDIT = (
    "Bubba 1.7B is a derivative of LFM3-1.7B by Liquid AI, Inc., "
    "used under the LFM Open License v1.0"
)
OLD_PRODUCT_STRINGS = (
    "LFM3 1.7B",
    "LFM3-1.7B folder",
    "folder that holds LFM3",
    "LFM3 estimate",
)
# Historical logs and the generated inventory are not product copy. The five
# protected files are handled by the credit check; current page notes are
# scanned separately below.
RENAME_SKIP = (
    "vault/",
    "data/",
    "inventory",
    "INVENTORY",
    "TrainWebsite/CONTRACT.md",
    "scripts/check_release.py",
)


def git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(ROOT), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def env_assign_applies(path: str) -> bool:
    name = Path(path)
    return name.name.startswith(".env") or name.suffix.lower() not in ENV_CODE_SUFFIXES


def relative_links(text: str) -> list[tuple[str, str, int]]:
    links = []
    for match in re.finditer(r"\[([^\]]*)\]\(([^)]+)\)", text):
        raw = match.group(2).strip()
        if not raw or raw.startswith(("#", "http://", "https://", "mailto:")):
            continue
        target = urllib.parse.unquote(raw.split("#", 1)[0].split("?", 1)[0])
        if target:
            line = text.count("\n", 0, match.start()) + 1
            links.append((match.group(1).strip(), target, line))
    return links


def note_body(text: str) -> str:
    text = re.sub(r"^---\s*\n.*?\n---\s*\n", "", text, count=1, flags=re.S)
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    return " ".join(lines)


def token_name(text: str) -> str | None:
    if PRIVATE_KEY.search(text):
        return "private key"
    for name, pattern in TOKEN_PATTERNS.items():
        if pattern.search(text):
            return name
    return None


def check_files() -> tuple[list[str], str]:
    fails = []
    tracked = tree_guard.tracked()
    for path in tracked:
        full = ROOT / path
        suffix = full.suffix.lower()
        if suffix in tree_guard.BANNED or suffix in EXTRA_WEIGHT_SUFFIXES:
            fails.append(f"banned file type: {path}")
        if path.lower().endswith((".sqlite3-wal", ".sqlite3-shm", ".db-wal")):
            fails.append(f"banned store sidecar: {path}")
        if any(path.startswith(prefix) for prefix in FORBIDDEN_PREFIXES):
            fails.append(f"forbidden path: {path}")
        try:
            size = full.stat().st_size
        except OSError:
            fails.append(f"tracked file missing: {path}")
            continue
        if size > MAX_BYTES:
            fails.append(f"over {MAX_BYTES // (1024 * 1024)} MiB: {path} ({size} bytes)")
    summary = (
        f"{len(tracked)} tracked; {len(fails)} banned or oversized; "
        f"limit {MAX_BYTES // (1024 * 1024)} MiB ({SIZE_REASON})"
    )
    return fails, summary


def check_licence(readme: str) -> tuple[list[str], str]:
    fails = []
    licence_path = ROOT / "LICENSE"
    if not licence_path.is_file():
        fails.append("LICENSE is missing")
    else:
        licence = read_text(licence_path)
        if "MIT License" not in licence:
            fails.append("LICENSE is not the planned MIT licence")
    words = (
        ("base LFM3-1.7B", re.compile(r"LFM3-1\.7B")),
        ("not open source", re.compile(r"not open source", re.IGNORECASE)),
        ("revenue cap", re.compile(r"revenue cap", re.IGNORECASE)),
        ("10 million US dollars a year", re.compile(r"10 million US dollars a year", re.IGNORECASE)),
    )
    for label, pattern in words:
        if not pattern.search(readme):
            fails.append(f"README does not state {label}")
    summary = "MIT; README states the base, the closed licence and the 10M revenue cap"
    return fails, summary


def check_notice() -> tuple[list[str], str]:
    """If a notice or licence copy is in the repo, keep the three texts aligned."""
    notice_path = ROOT / "NOTICE.md"
    copies = [
        path
        for path in ROOT.glob("LICENSE*")
        if path.is_file() and path.name not in {"LICENSE", "LICENSE.md"}
    ]
    if not notice_path.is_file() and not copies:
        return [], "no repo licence copy or notice"
    if not notice_path.is_file():
        return ["NOTICE.md is missing while a licence copy is in the repo"], "notice missing"

    notice = read_text(notice_path)
    readme = read_text(ROOT / "README.md")
    card = read_text(ROOT / "MODEL_CARD.md")
    fails = []

    attribution = re.search(r'^Attribution:\s*"([^"]+)"\s*$', notice, re.M)
    if not attribution:
        fails.append("NOTICE.md has no Attribution line")
    else:
        sentence = attribution.group(1).strip()
        for name, text in (("README.md", readme), ("MODEL_CARD.md", card)):
            if sentence not in text:
                fails.append(f"{name} does not contain the notice attribution")

    facts = ("LFM Open License v1.0", "10 million US dollars a year", "not open source")
    for fact in facts:
        for name, text in (("NOTICE.md", notice), ("README.md", readme), ("MODEL_CARD.md", card)):
            if fact not in text:
                fails.append(f"{name} does not state {fact}")

    marker = "Weights and GGUFs publish to Hugging Face"

    def weight_paragraph(text: str) -> str:
        for part in re.split(r"\n\s*\n", text):
            if marker in part:
                return " ".join(part.split())
        return ""

    readme_weight = weight_paragraph(readme)
    card_weight = weight_paragraph(card)
    if not readme_weight:
        fails.append("README.md has no weight publication paragraph")
    if not card_weight:
        fails.append("MODEL_CARD.md has no weight publication paragraph")
    if readme_weight and card_weight and readme_weight != card_weight:
        fails.append("README.md and MODEL_CARD.md weight paragraphs differ")

    for copy in copies:
        if "LFM Open License v1.0" not in read_text(copy):
            fails.append(f"licence copy does not name the LFM Open License v1.0: {rel(copy)}")

    summary = "NOTICE.md; README and card agree" if not fails else "notice drift"
    return fails, summary


def check_protected_credit() -> tuple[list[str], str]:
    """The five licence-credit files are byte-exact and name the credit."""

    fails = []
    for name, expected in PROTECTED_CREDITS.items():
        path = ROOT / name
        if not path.is_file():
            fails.append(f"protected credit file missing: {name}")
            continue
        data = path.read_bytes()
        found = hashlib.sha256(data).hexdigest()
        if found != expected:
            fails.append(
                f"protected credit changed: {name} (expected {expected[:12]}..., "
                f"found {found[:12]}...)"
            )
        if LICENCE_CREDIT not in data.decode("utf-8", errors="replace"):
            fails.append(f"protected credit sentence missing: {name}")
    summary = f"{len(PROTECTED_CREDITS)} files; SHA-256 and credit exact"
    return fails, summary


def check_rename() -> tuple[list[str], str]:
    """Our product surfaces say Bubba; upstream and legal LFM3 stay."""

    fails: list[str] = []
    files = [
        path
        for path in tree_guard.public_files()
        if not path.startswith(RENAME_SKIP)
        and path not in PROTECTED_CREDITS
    ]
    for relative in files:
        text = read_text(ROOT / relative)
        for old in OLD_PRODUCT_STRINGS:
            start = 0
            while True:
                index = text.find(old, start)
                if index < 0:
                    break
                line = text.count("\n", 0, index) + 1
                fails.append(f"line {line}: old product name {old!r} in {relative}")
                start = index + len(old)

    serving = ROOT / "configs" / "serving-llamacpp.json"
    try:
        payload = json.loads(read_text(serving))
    except (OSError, ValueError):
        fails.append("serving config is missing or not JSON")
    else:
        if payload.get("alias") != "bubba":
            fails.append(f"serving alias is {payload.get('alias')!r}, not 'bubba'")
        if payload.get("model_name") != "Bubba 1.7B":
            fails.append(f"serving model_name is {payload.get('model_name')!r}, not 'Bubba 1.7B'")

    source = ROOT / "bubba" / "serving" / "llamacpp.py"
    try:
        source_text = read_text(source)
    except OSError:
        fails.append("serving defaults source is missing")
    else:
        for old in (
            'alias: str = "lfm3"',
            'or "lfm3"',
            'model_name: str = "LFM3 1.7B"',
            'or "LFM3 1.7B"',
        ):
            if old in source_text:
                fails.append(f"serving default still uses {old!r}")
        if 'alias: str = "bubba"' not in source_text:
            fails.append("serving default alias is not 'bubba'")
        if 'model_name: str = "Bubba 1.7B"' not in source_text:
            fails.append("serving default model_name is not 'Bubba 1.7B'")

    page_dir = ROOT / "vault" / "50 Website" / "Pages"
    page_files = sorted(page_dir.glob("*.md")) if page_dir.is_dir() else []
    for note in page_files:
        relative = rel(note)
        for number, line in enumerate(read_text(note).splitlines(), 1):
            if "LFM3" not in line:
                continue
            # Keep the upstream model id and the actual local folder/file
            # names; a bare product name is the old display name.
            if "LFM3-1.7B" in line or "lfm3" in line:
                continue
            fails.append(f"line {number}: old product name 'LFM3' in {relative}")

    summary = (
        f"{len(files)} product files and {len(page_files)} page notes; "
        "old display name absent; serving uses Bubba"
    )
    return fails, summary


def scan_current(files: list[str]) -> list[str]:
    fails = []
    paths = [ROOT / path for path in files]
    for hit in tree_guard._private_hits(paths):
        fails.append(f"private name: {rel(Path(hit))}")
    for path, full in zip(files, paths):
        try:
            data = full.read_bytes()
        except OSError:
            continue
        text = data.decode("utf-8", errors="ignore")
        if tree_guard.HOME.search(text):
            fails.append(f"home path: {path}")
        key = token_name(text)
        if key:
            fails.append(f"{key} shape: {path}")
        if env_assign_applies(path) and ENV_ASSIGN.search(text):
            fails.append(f".env content: {path}")
        name = Path(path).name
        if name.startswith(".env") and name != ".env.example":
            fails.append(f"environment file: {path}")
    return fails


def scan_history(base: str | None = None, full: bool = False) -> tuple[list[str], str]:
    """Scan the current tree always; scan new commits by default.

    The marker is the last published id.  A normal publish scans only the
    commits after it.  ``--full-history`` is for a release or a suspicion, not
    for every publish.
    """
    fails = []
    shallow = git("rev-parse", "--is-shallow-repository").stdout.strip()
    if shallow == "true":
        return ["history is shallow; fetch the full history before this check"], "shallow"

    if full:
        commits = git("rev-list", "HEAD").stdout.split()
        label = f"full history ({len(commits)} commits)"
        log_range = "HEAD"
    else:
        if base is None:
            marker = git("show", f"HEAD:{HISTORY_MARKER}", check=False)
            if marker.returncode != 0:
                return [], "current tree only (no published id marker)"
            base = marker.stdout.strip()
        if not base or not re.fullmatch(r"[0-9a-f]{40}", base):
            return [f"published id is not a commit id: {base!r}"], "bad published id"
        if git("cat-file", "-e", base + "^{commit}", check=False).returncode != 0:
            return [f"published id is not in this clone: {base[:12]}"], "bad published id"
        if git("merge-base", "--is-ancestor", base, "HEAD", check=False).returncode != 0:
            return [f"published id is not an ancestor of HEAD: {base[:12]}"], "bad published id"
        commits = git("rev-list", f"{base}..HEAD").stdout.split()
        label = f"new since {base[:12]} ({len(commits)} commits)"
        log_range = f"{base}..HEAD"

    if not commits:
        return [], label

    for sha in commits:
        tree = git("ls-tree", "-r", "--name-only", sha).stdout.splitlines()
        for path in tree:
            if tree_guard.PRIVATE.search(path) or tree_guard.HOME.search(path):
                fails.append(f"private path in {sha[:8]}: {path}")
            name = Path(path).name
            if name.startswith(".env") and name != ".env.example":
                fails.append(f"environment file in {sha[:8]}: {path}")
        grep = git(
            "grep",
            "-I",
            "-i",
            "-n",
            "-E",
            BROAD_HISTORY,
            sha,
            "--",
            ".",
            check=False,
        )
        if grep.returncode not in (0, 1):
            fails.append(f"git grep failed in {sha[:8]}")
            continue
        for line in grep.stdout.splitlines():
            parts = line.split(":", 3)
            if len(parts) != 4:
                continue
            path, text = parts[1], parts[3]
            if tree_guard.PRIVATE.search(text):
                fails.append(f"private name in {sha[:8]}: {path}")
            elif tree_guard.HOME.search(text):
                fails.append(f"home path in {sha[:8]}: {path}")
            else:
                key = token_name(text)
                if key:
                    fails.append(f"{key} shape in {sha[:8]}: {path}")
                if env_assign_applies(path) and ENV_ASSIGN.search(text):
                    fails.append(f".env content in {sha[:8]}: {path}")

    messages = git("log", log_range, "--format=%B").stdout
    if tree_guard.PRIVATE.search(messages):
        fails.append("private name in a commit message")
    if tree_guard.HOME.search(messages):
        fails.append("home path in a commit message")
    if token_name(messages):
        fails.append("token or key shape in a commit message")
    if ENV_ASSIGN.search(messages):
        fails.append(".env content in a commit message")
    diff = git("log", log_range, "-p", "--format=commit %H").stdout
    if tree_guard.PRIVATE.search(diff):
        fails.append("private name in a history diff")
    if tree_guard.HOME.search(diff):
        fails.append("home path in a history diff")
    if token_name(diff):
        fails.append("token or key shape in a history diff")
    authors = git("log", log_range, "--format=%an <%ae>%n%cn <%ce>").stdout
    if tree_guard.PRIVATE.search(authors):
        fails.append("private name in commit author metadata")
    if tree_guard.HOME.search(authors):
        fails.append("home path in commit author metadata")
    if token_name(authors):
        fails.append("token or key shape in commit author metadata")
    return fails, label


def check_published_ids() -> tuple[list[str], str]:
    """Read both id files and require one true, reachable content id."""
    id_path = ROOT / HISTORY_MARKER
    local_path = ROOT / LOCAL_ID_MARKER
    if not id_path.exists() and not local_path.exists():
        return [], "not published yet (no id files)"
    if not id_path.is_file() or not local_path.is_file():
        return ["both release/PUBLISHED_ID and release/PUBLISHED_LOCAL are required"], "id files incomplete"

    values = {}
    fails = []
    for path in (id_path, local_path):
        value = read_text(path).strip()
        values[path.name] = value
        if not re.fullmatch(r"[0-9a-f]{40}", value):
            fails.append(f"{path.name} is not a commit id: {value!r}")
    if fails:
        return fails, "id files malformed"
    if values[id_path.name] != values[local_path.name]:
        fails.append(
            f"id files disagree: {id_path.name}={values[id_path.name][:12]} "
            f"{local_path.name}={values[local_path.name][:12]}"
        )
        return fails, "id files disagree"

    published = values[id_path.name]
    parent = git("rev-parse", "HEAD^", check=False).stdout.strip()
    if git("cat-file", "-e", published + "^{commit}", check=False).returncode != 0:
        fails.append(f"published id is not in this clone: {published[:12]}")
    elif parent != published:
        fails.append(
            f"published id {published[:12]} is not the direct parent of HEAD "
            f"{git('rev-parse', 'HEAD').stdout.strip()[:12]}"
        )
    summary = (
        f"both files {published[:12]}; content is the direct parent of HEAD"
        if not fails
        else "published id is not the direct parent"
    )
    return fails, summary


def check_privacy(history_base: str | None = None, full: bool = False) -> tuple[list[str], str]:
    files = tree_guard.public_files()
    fails = scan_current(files)
    history_fails, history_summary = scan_history(history_base, full)
    fails.extend(history_fails)
    summary = f"{len(files)} public files; history {history_summary}; {len(fails)} hits"
    return fails, summary


def frontmatter_fields(text: str) -> dict[str, str]:
    """Read the small YAML frontmatter the vault uses, without a YAML dependency."""
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, flags=re.S)
    if not match:
        return {}
    fields = {}
    for line in match.group(1).splitlines():
        key, separator, value = line.partition(":")
        key = key.strip().lower()
        if separator and re.fullmatch(r"[a-z_][a-z0-9_-]*", key):
            fields[key] = value.strip()
    return fields


def mask_fences(lines: list[str]) -> list[str]:
    """Blank fenced code so structure scans read prose only."""
    masked: list[str] = []
    in_fence = False
    for line in lines:
        if re.match(r"^\s*(```|~~~)", line):
            in_fence = not in_fence
            masked.append(" " * len(line))
            continue
        masked.append(" " * len(line) if in_fence else line)
    return masked


def readme_paragraphs(lines: list[str]) -> list[list[tuple[int, str]]]:
    """Blank-line paragraphs with line numbers; fenced code is not prose."""
    paragraphs: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] = []
    in_fence = False
    for number, line in enumerate(lines, 1):
        if re.match(r"^\s*(```|~~~)", line):
            in_fence = not in_fence
            if current:
                paragraphs.append(current)
                current = []
            continue
        if in_fence:
            continue
        if not line.strip():
            if current:
                paragraphs.append(current)
                current = []
            continue
        current.append((number, line))
    if current:
        paragraphs.append(current)
    return paragraphs


def visible_text(text: str) -> str:
    """Drop link targets and inline code before the number scan."""
    text = re.sub(r"\]\([^)]+\)", "]", text)
    return re.sub(r"`[^`]*`", "", text)


def number_problem(paragraph: list[tuple[int, str]]) -> tuple[int, str] | None:
    """A number needs a date and a vault link on its line, or estimate there."""
    for number, line in paragraph:
        visible = visible_text(line)
        if TEST_COUNT.search(visible):
            continue
        if ESTIMATE.search(visible):
            continue
        clean = LICENCE_NUMBER.sub("", visible)
        clean = MODEL_OR_QUANT.sub("", clean)
        clean = DATE.sub("", clean)
        clean = SECTION_TERM.sub("", clean)
        if not NUMBER.search(clean):
            continue
        if DATE.search(visible) and VAULT_LINK.search(line):
            continue
        return number, " ".join(line.split())[:120]
    return None


def table_at(lines: list[str], index: int) -> tuple[int, int] | None:
    """Return (last line index, data-row count) for a Markdown table."""
    if "|" not in lines[index] or index + 1 >= len(lines):
        return None
    separator = lines[index + 1].strip()
    if "|" not in separator or not re.match(r"^\|?\s*:?-{3,}", separator):
        return None
    end = index + 2
    rows = 0
    while end < len(lines) and lines[end].strip() and "|" in lines[end]:
        rows += 1
        end += 1
    return end - 1, rows


def check_readme_shape() -> tuple[list[str], str, list[tuple[str, str, int]]]:
    fails: list[str] = []
    readme = read_text(ROOT / "README.md")
    lines = readme.splitlines()
    masked_lines = mask_fences(lines)
    masked = "\n".join(masked_lines)
    count = len(lines)
    if count > README_LIMIT:
        fails.append(
            f"README has {count} lines; limit {README_LIMIT} "
            f"(warn above {README_WARN})"
        )
    if not readme.lstrip().startswith("# Bubba"):
        fails.append("line 1: README has no title")

    heading_matches = list(re.finditer(r"^##\s+(.+?)\s*$", masked, flags=re.M))
    headings = [
        (masked.count("\n", 0, match.start()) + 1, match.group(1))
        for match in heading_matches
    ]
    if len(headings) != 6:
        fails.append(f"README has {len(headings)} sections; exactly 6 are required")
    for number, heading in headings:
        if heading not in REQUIRED_SECTIONS:
            fails.append(f"line {number}: extra README section: {heading}")
    for index, section in enumerate(REQUIRED_SECTIONS):
        found = next(
            ((number, heading) for number, heading in headings if heading == section),
            None,
        )
        if found is None:
            fails.append(f"missing README section: {section}")
            continue
        number, _ = found
        if index < len(headings) and headings[index][1] != section:
            fails.append(f"line {number}: README section {section} is out of order")
        body_end = (
            heading_matches[index + 1].start()
            if index + 1 < len(heading_matches)
            else len(masked)
        )
        body = " ".join(masked[heading_matches[index].end():body_end].split())
        if len(body) < 40:
            fails.append(f"line {number}: empty README section: {section}")

    links = relative_links(readme)
    broken = 0
    for label, target, line in links:
        path = (ROOT / target).resolve()
        if not path.is_relative_to(ROOT.resolve()) or not path.is_file():
            broken += 1
            fails.append(f"line {line}: broken link: {label or target} -> {target}")

    fence_start = 0
    fence_lines = 0
    in_fence = False
    for number, line in enumerate(lines, 1):
        marker = re.match(r"^\s*(```|~~~)", line)
        if marker and not in_fence:
            in_fence = True
            fence_start = number
            fence_lines = 0
        elif marker and in_fence:
            if fence_lines > MAX_FENCE_LINES:
                fails.append(
                    f"line {fence_start}: fenced block has {fence_lines} lines; "
                    f"limit {MAX_FENCE_LINES}"
                )
            in_fence = False
        elif in_fence:
            fence_lines += 1
    if in_fence:
        fails.append(f"line {fence_start}: unclosed fenced block")

    performance_tables: list[int] = []
    index = 0
    while index < len(lines):
        table = table_at(lines, index)
        if table is None:
            index += 1
            continue
        end, rows = table
        if rows > MAX_TABLE_ROWS:
            fails.append(
                f"line {index + 1}: table has {rows} data rows; limit {MAX_TABLE_ROWS}"
            )
        body = "\n".join(lines[index:end + 1])
        if PERFORMANCE.search(body) or (
            MEMORY_UNIT.search(body) and MEMORY_CONTEXT.search(body)
        ):
            performance_tables.append(index + 1)
        index = end + 1
    if len(performance_tables) > 1:
        fails.append(
            f"line {performance_tables[1]}: repeated performance table"
        )

    badge_lines = [
        (number, line)
        for number, line in enumerate(masked_lines, 1)
        if BADGE.search(line)
    ]
    if len(badge_lines) >= MAX_BADGES:
        fails.append(
            f"line {badge_lines[0][0]}: badge wall ({len(badge_lines)} badges)"
        )

    for number, line in enumerate(masked_lines, 1):
        if HASH40.search(line):
            fails.append(f"line {number}: bare 40-character hash")
        if re.search(r"(?i)\bcommit\b", line) and re.search(
            r"(?<![0-9a-f])[0-9a-f]{7,40}(?![0-9a-f])", line, re.I
        ):
            fails.append(f"line {number}: commit id in the README")
        if TEST_COUNT.search(line):
            fails.append(f"line {number}: test-count sentence in the README")
        if RUN_PROOF_PATH.search(line):
            fails.append(f"line {number}: run or proof file path in the README")

    for paragraph in readme_paragraphs(lines):
        problem = number_problem(paragraph)
        if problem is not None:
            number, snippet = problem
            fails.append(
                f"line {number}: number without a date and adjacent vault-note "
                f"link, or estimate: {snippet}"
            )

    section_count = len(headings)
    line_state = f"{count} lines/90"
    if README_WARN < count <= README_LIMIT:
        line_state += " WARNING above 80"
    summary = (
        f"{section_count}/6 sections; {len(links)} relative links, {broken} broken; "
        f"{line_state}"
    )
    return fails, summary, links


def changed_paths(base: str | None) -> set[str]:
    """Paths changed by the new commits, or an empty set without a base."""
    if not base or not re.fullmatch(r"[0-9a-f]{40}", base):
        return set()
    if git("cat-file", "-e", base + "^{commit}", check=False).returncode != 0:
        return set()
    if git("merge-base", "--is-ancestor", base, "HEAD", check=False).returncode != 0:
        return set()
    result = git("diff", "--name-only", f"{base}..HEAD", check=False)
    if result.returncode != 0:
        return set()
    return {line for line in result.stdout.splitlines() if line}


def code_note_claims(notes: dict[str, Path]) -> list[tuple[str, str]]:
    """The linked notes' own ``path:`` claims, plus the publish routine note."""
    claims: list[tuple[str, str]] = []
    candidates = dict(notes)
    extra = ROOT / "vault/80 Release/Publish Routine 2026-12-12.md"
    if extra.is_file():
        candidates[extra.relative_to(ROOT).as_posix()] = extra
    for relative, note in candidates.items():
        fields = frontmatter_fields(read_text(note))
        raw = fields.get("path", "").strip().replace("\\", "/").strip("/")
        if raw:
            claims.append((raw, relative))
    return claims


def check_vault_freshness(
    links: list[tuple[str, str, int]], history_base: str | None
) -> tuple[list[str], str]:
    """Each linked note is labelled; code changes touch their mapped note."""
    fails: list[str] = []
    notes: dict[str, Path] = {}
    for _, target, _ in links:
        if not target.startswith("vault/"):
            continue
        path = (ROOT / target).resolve()
        if path.is_file():
            notes[target] = path

    base = history_base
    if base is None:
        marker = git("show", f"HEAD:{HISTORY_MARKER}", check=False)
        if marker.returncode == 0:
            base = marker.stdout.strip()
    changed = changed_paths(base)
    changed_vault = {path for path in changed if path.startswith("vault/")}

    for target, path in notes.items():
        text = read_text(path)
        body = note_body(text)
        if len(body) < MIN_NOTE_BODY:
            fails.append(f"empty stub: {target}")
        fields = frontmatter_fields(text)
        day = fields.get("updated") or fields.get("date")
        if not day or not DATE.fullmatch(day):
            fails.append(f"note has no date: {target}")
        summary = fields.get("summary", "").strip()
        if not summary:
            fails.append(f"note has no one-line summary: {target}")

    for target, path in notes.items():
        text = read_text(path)
        for match in re.finditer(r"(\d{1,4})\s+passed", text, re.I):
            start = max(0, match.start() - 240)
            end = min(len(text), match.end() + 240)
            window = text[start:end]
            paths = [
                item
                for item in re.finditer(r"`([^`]+\.py)`", window)
                if Path(item.group(1).strip()).name.startswith("test_")
                or "/tests/" in f"/{item.group(1).strip()}"
            ]
            if not paths:
                continue
            count_position = match.start() - start
            nearby = [
                item for item in paths if abs(item.start() - count_position) <= 90
            ]
            if len(nearby) != 1:
                continue
            nearest = nearby[0]
            between = window[
                min(nearest.start(), count_position):max(nearest.end(), count_position)
            ]
            if re.search(r"[.;!?]\s", between):
                continue
            test_path = nearest.group(1).strip()
            candidates = [
                ROOT / test_path,
                ROOT / "tests" / test_path,
                ROOT / "TrainWebsite" / "tests" / test_path,
            ]
            test_file = next((item.resolve() for item in candidates if item.is_file()), None)
            if test_file is None or not test_file.is_relative_to(ROOT.resolve()):
                fails.append(
                    f"doc/test mismatch: {target} names {test_path}, which is missing"
                )
                continue
            actual = len(re.findall(r"(?m)^def test_", read_text(test_file)))
            stated = int(match.group(1))
            if actual != stated:
                display = test_file.relative_to(ROOT).as_posix()
                fails.append(
                    f"doc/test mismatch: {target} says {stated} passed in {test_path}; "
                    f"{display} has {actual} test functions; the note is wrong"
                )

    claims = code_note_claims(notes)
    for path in sorted(changed):
        if path.startswith("vault/") or path in {
            "README.md",
            "AGENTS.md",
            "MODEL_CARD.md",
            "LICENSE",
        }:
            continue
        matched = [
            (prefix, note)
            for prefix, note in claims
            if path == prefix or path.startswith(prefix + "/")
        ]
        if matched:
            longest = max(len(prefix) for prefix, _ in matched)
            matches = sorted(
                {note for prefix, note in matched if len(prefix) == longest}
            )
        else:
            matches = sorted(
                {
                    note
                    for prefix, note in CODE_NOTE_FALLBACK
                    if path == prefix or path.startswith(prefix + "/")
                }
            )
        if matches and not any(note in changed_vault for note in matches):
            fails.append(
                f"code/site change {path} needs a vault note update: "
                f"{', '.join(matches)}"
            )

    script_path = re.compile(r"\bscripts/[A-Za-z0-9_./-]+\.(?:py|ps1|cmd|sh|bat|js)\b")
    for note in (ROOT / "vault").rglob("*.md"):
        relative = note.relative_to(ROOT).as_posix()
        for match in script_path.finditer(read_text(note)):
            target = match.group(0).rstrip(".,);`")
            if not (ROOT / target).is_file():
                fails.append(f"note names missing script: {relative}: {target}")

    base_label = f"{base[:12]}" if base else "no published base"
    summary = (
        f"{len(notes)} linked notes; {len(changed)} new files since {base_label}; "
        f"{len(fails)} failures"
    )
    return fails, summary


def performance_hit(text: str) -> bool:
    if PERFORMANCE.search(text):
        return True
    return bool(MEMORY_UNIT.search(text) and MEMORY_CONTEXT.search(text) and not CARD_WORD.search(text))


def check_performance(readme: str) -> tuple[list[str], str]:
    fails = []
    checked = 0
    for paragraph in re.split(r"\n\s*\n", readme):
        if not performance_hit(paragraph):
            continue
        checked += 1
        dated = bool(DATE.search(paragraph))
        sourced = bool(re.search(r"\]\([^)]+\)", paragraph))
        estimate = bool(re.search(r"\bestimat|approx", paragraph, re.IGNORECASE))
        if not estimate and not (dated and sourced):
            snippet = " ".join(paragraph.split())[:100]
            fails.append(f"performance number without date and source: {snippet}")
    return fails, f"{checked} performance paragraphs; {len(fails)} unlabelled"


def main() -> int:
    parser = argparse.ArgumentParser(description="Check this tree before a publish.")
    parser.add_argument("--history-base", help="Scan only commits after this id.")
    parser.add_argument(
        "--full-history",
        action="store_true",
        help="Scan all history; use only on a release or a suspicion.",
    )
    args = parser.parse_args()
    checks: list[tuple[str, list[str], str]] = []
    file_fails, file_summary = check_files()
    checks.append(("files", file_fails, file_summary))
    readme = read_text(ROOT / "README.md")
    licence_fails, licence_summary = check_licence(readme)
    checks.append(("licence", licence_fails, licence_summary))
    notice_fails, notice_summary = check_notice()
    checks.append(("notice", notice_fails, notice_summary))
    protected_fails, protected_summary = check_protected_credit()
    checks.append(("protected", protected_fails, protected_summary))
    rename_fails, rename_summary = check_rename()
    checks.append(("rename", rename_fails, rename_summary))
    privacy_fails, privacy_summary = check_privacy(args.history_base, args.full_history)
    checks.append(("privacy", privacy_fails, privacy_summary))
    id_fails, id_summary = check_published_ids()
    checks.append(("ids", id_fails, id_summary))
    readme_fails, readme_summary, links = check_readme_shape()
    checks.append(("README shape", readme_fails, readme_summary))
    vault_fails, vault_summary = check_vault_freshness(links, args.history_base)
    checks.append(("vault freshness", vault_fails, vault_summary))
    performance_fails, performance_summary = check_performance(readme)
    checks.append(("performance", performance_fails, performance_summary))

    total = sum(len(fails) for _, fails, _ in checks)
    print("RELEASE CHECK: " + ("PASS" if total == 0 else "FAIL"))
    for name, fails, summary in checks:
        print(f"- {name}: {'PASS' if not fails else 'FAIL'} ({summary})")
        for failure in fails[:8]:
            print(f"  - {failure}")
        if len(fails) > 8:
            print(f"  - ... {len(fails) - 8} more")
    return 0 if total == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
