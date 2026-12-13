#!/usr/bin/env python3
"""Answer one question: is this tree fit to publish?

The report is short. Exit 0 means every rule passed. Exit 1 means at least one
rule failed; the report names the rule and the evidence.

The public-file and secret checks reuse the standing guards in ``tests/``.
"""

from __future__ import annotations

import argparse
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


def relative_links(text: str) -> list[tuple[str, str]]:
    links = []
    for match in re.finditer(r"\[([^\]]*)\]\(([^)]+)\)", text):
        raw = match.group(2).strip()
        if not raw or raw.startswith(("#", "http://", "https://", "mailto:")):
            continue
        target = urllib.parse.unquote(raw.split("#", 1)[0].split("?", 1)[0])
        if target:
            links.append((match.group(1).strip(), target))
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


def check_readme() -> tuple[list[str], str, list[tuple[str, str]]]:
    fails = []
    readme = read_text(ROOT / "README.md")
    if not readme.lstrip().startswith("# Bubba"):
        fails.append("README has no title")
    heading_matches = list(re.finditer(r"^##\s+(.+?)\s*$", readme, flags=re.M))
    headings = [match.group(1) for match in heading_matches]
    for section in REQUIRED_SECTIONS:
        found = [i for i, heading in enumerate(headings) if heading == section]
        if not found:
            fails.append(f"missing README section: {section}")
            continue
        index = found[0]
        body_end = heading_matches[index + 1].start() if index + 1 < len(heading_matches) else len(readme)
        body = " ".join(readme[heading_matches[index].end():body_end].split())
        if len(body) < 40:
            fails.append(f"empty README section: {section}")
    links = relative_links(readme)
    for label, target in links:
        path = (ROOT / target).resolve()
        if not path.is_relative_to(ROOT.resolve()) or not path.is_file():
            fails.append(f"broken link: {label or target} -> {target}")
    sections = len(headings)
    summary = (
        f"{sections}/6 sections; {len(links)} relative links, "
        f"{len([f for f in fails if f.startswith('broken link')])} broken"
    )
    return fails, summary, links


def check_vault(links: list[tuple[str, str]]) -> tuple[list[str], str]:
    fails = []
    notes = {}
    for _, target in links:
        if not target.startswith("vault/"):
            continue
        path = (ROOT / target).resolve()
        if not path.is_file():
            continue
        notes[target] = path
    for target, path in notes.items():
        body = note_body(read_text(path))
        if len(body) < MIN_NOTE_BODY:
            fails.append(f"empty stub: {target}")
    return fails, f"{len(notes)} linked vault notes; {len(fails)} empty stubs"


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
    privacy_fails, privacy_summary = check_privacy(args.history_base, args.full_history)
    checks.append(("privacy", privacy_fails, privacy_summary))
    id_fails, id_summary = check_published_ids()
    checks.append(("ids", id_fails, id_summary))
    readme_fails, readme_summary, links = check_readme()
    checks.append(("README", readme_fails, readme_summary))
    vault_fails, vault_summary = check_vault(links)
    checks.append(("vault", vault_fails, vault_summary))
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
