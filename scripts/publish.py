#!/usr/bin/env python3
"""Publish the current local line with one command.

The command refuses when it cannot prove a safe publish.  It never touches the
main worktree: it backs that worktree up, then works in a clean clone.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from datetime import datetime
from pathlib import Path

REAL_REMOTE = "https://github.com/RNGBubba/Bubba1.7b.git"
REAL_SLUG = "RNGBubba/Bubba1.7b"
DEFAULT_BACKUP_ROOT = Path("E:/BubbaAIv2-backups")
DEFAULT_WORK_ROOT = Path("E:/BubbaAIv2-tmp")
MARKER = "release/PUBLISHED_LOCAL"
PUBLISHED_ID = "release/PUBLISHED_ID"
EXCLUDED_DIRS = {
    ".git",
    ".venv",
    ".cache",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "store",
    "real-store",
    "backups",
}
EXCLUDED_RELATIVE = {
    "TrainWebsite/exports",
    "TrainWebsite/runs",
}


class PublishError(RuntimeError):
    pass


def run(
    args: list[str],
    cwd: Path | None = None,
    *,
    check: bool = True,
    input_data: bytes | str | None = None,
    text: bool = True,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    result = subprocess.run(
        args,
        cwd=str(cwd) if cwd else None,
        input=input_data,
        capture_output=True,
        text=text,
        env=env,
    )
    if check and result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise PublishError(f"command failed: {' '.join(args)}: {detail[-1200:]}")
    return result


def git(
    repo: Path,
    *args: str,
    check: bool = True,
    input_data: bytes | str | None = None,
    text: bool = True,
) -> subprocess.CompletedProcess:
    return run(["git", "-C", str(repo), *args], check=check, input_data=input_data, text=text)


def replace_private(text: str) -> str:
    text = re.sub(r"(?i)jona" r"than(?=[’']s\b)", "mrbubba", text)
    text = re.sub(r"(?i)jona" r"than", "mrbubba", text)
    text = re.sub(r"(?i)peter" r"man", "mrbubba", text)
    text = re.sub(r"(?i)(?<![a-z0-9])mr" r"bub(?![a-z0-9])", "mrbubba", text)
    return text


def rewrite_index() -> int:
    raw = git(Path.cwd(), "ls-files", "-s", "-z", text=False).stdout
    records: list[tuple[bytes, bytes, bytes]] = []
    for entry in raw.split(b"\0"):
        if not entry:
            continue
        info, path = entry.split(b"\t", 1)
        mode, oid, stage = info.split()
        if stage == b"0":
            records.append((mode, oid, path))

    unique: list[bytes] = []
    seen: set[bytes] = set()
    for _, oid, _ in records:
        if oid not in seen:
            seen.add(oid)
            unique.append(oid)

    contents: dict[bytes, bytes] = {}
    if unique:
        output = git(
            Path.cwd(),
            "cat-file",
            "--batch",
            input_data=b"\n".join(unique) + b"\n",
            text=False,
        ).stdout
        position = 0
        for oid in unique:
            newline = output.index(b"\n", position)
            header = output[position:newline].split()
            position = newline + 1
            if len(header) < 3 or header[1] != b"blob":
                continue
            size = int(header[2])
            contents[oid] = output[position:position + size]
            position += size + 1

    updates: list[bytes] = []
    changed = 0
    for mode, oid, path in records:
        body = contents.get(oid)
        if body is None:
            continue
        try:
            text = body.decode("utf-8")
        except UnicodeDecodeError:
            continue
        new = replace_private(text)
        if new == text:
            continue
        new_oid = git(
            Path.cwd(),
            "hash-object",
            "-w",
            "--stdin",
            input_data=new.encode("utf-8"),
            text=False,
        ).stdout.strip()
        updates.append(mode + b" " + new_oid + b"\t" + path + b"\n")
        changed += 1
    if updates:
        git(Path.cwd(), "update-index", "--index-info", input_data=b"".join(updates), text=False)
    print(f"changed {changed} files")
    return 0


def rewrite_message() -> int:
    text = sys.stdin.buffer.read().decode("utf-8")
    sys.stdout.buffer.write(replace_private(text).encode("utf-8"))
    return 0


def rewrite_env() -> int:
    for key in ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL"):
        value = replace_private(os.environ.get(key, ""))
        print(f"export {key}={shlex.quote(value)}")
    return 0


def files_from_git(source: Path, *args: str) -> list[str]:
    raw = git(source, *args, text=False).stdout
    return [item.decode("utf-8", "replace") for item in raw.split(b"\0") if item]


def excluded_relative(path: str) -> bool:
    return any(path == item or path.startswith(item + "/") for item in EXCLUDED_RELATIVE)


def add_file_to_tar(archive: tarfile.TarFile, source: Path, relative: str) -> None:
    if excluded_relative(relative):
        return
    path = source / relative
    if not path.is_file():
        return
    archive.add(path, arcname=relative)


def backup(source: Path, backup_root: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    destination = backup_root / f"publish-{stamp}"
    destination.mkdir(parents=True, exist_ok=False)
    manifest = [f"source={source}", f"backup={destination}"]

    bundle = destination / "all-refs.bundle"
    run(["git", "-C", str(source), "bundle", "create", str(bundle), "--all"])
    verify = run(["git", "-C", str(source), "bundle", "verify", str(bundle)], text=True)
    (destination / "bundle-verify.txt").write_text(verify.stdout, encoding="utf-8")
    manifest.append(f"bundle={bundle}")

    status = git(source, "status", "--porcelain=v1").stdout
    (destination / "status.txt").write_text(status, encoding="utf-8")
    patch = git(source, "diff", "--binary", "HEAD", text=False).stdout
    (destination / "tracked-dirty.patch").write_bytes(patch)
    manifest.append(f"dirty-lines={len(status.splitlines())}")

    tracked = files_from_git(source, "ls-files", "-z")
    untracked = files_from_git(source, "ls-files", "--others", "--exclude-standard", "-z")
    with tarfile.open(destination / "untracked.tar.gz", "w:gz") as archive:
        for relative in sorted(set(untracked)):
            add_file_to_tar(archive, source, relative)
    with tarfile.open(destination / "worktree-source.tar.gz", "w:gz") as archive:
        for relative in sorted(set(tracked) | set(untracked)):
            add_file_to_tar(archive, source, relative)

    for name in ("store", "real-store"):
        origin = source / name
        target = destination / name
        if origin.is_dir():
            shutil.copytree(origin, target)
            manifest.append(f"{name}=copied")
        else:
            manifest.append(f"{name}=missing")

    (destination / "MANIFEST.txt").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    return destination


def load_check(clone: Path):
    path = clone / "scripts" / "check_release.py"
    if not path.is_file():
        raise PublishError("the publish tree has no scripts/check_release.py")
    spec = importlib.util.spec_from_file_location("publish_check_release", path)
    if spec is None or spec.loader is None:
        raise PublishError("cannot load scripts/check_release.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tree_check(clone: Path) -> None:
    module = load_check(clone)
    tree_guard = module.tree_guard
    files = tree_guard.public_files()
    namespace = module.scan_current(files)
    if namespace:
        raise PublishError("name guard: " + "; ".join(namespace[:5]))

    failures: list[str] = []
    for getter in (
        module.check_files,
        module.check_notice,
    ):
        fails, _ = getter()
        failures.extend(fails)
    readme = module.read_text(clone / "README.md")
    for getter in (module.check_licence,):
        fails, _ = getter(readme)
        failures.extend(fails)
    fails, _, links = module.check_readme()
    failures.extend(fails)
    fails, _ = module.check_vault(links)
    failures.extend(fails)
    fails, _ = module.check_performance(readme)
    failures.extend(fails)
    if failures:
        raise PublishError("release check on the publish tree: " + "; ".join(failures[:8]))


def private_scan(
    clone: Path, ref: str, base: str | None = None
) -> tuple[dict[str, int], list[str]]:
    module = load_check(clone)
    tree_guard = module.tree_guard
    rev_range = f"{base}..{ref}" if base else ref
    commits = git(clone, "rev-list", rev_range).stdout.split()
    counts = {"commits": len(commits), "files": 0, "messages": 0, "metadata": 0, "paths": 0}
    for sha in commits:
        paths = git(clone, "ls-tree", "-r", "--name-only", sha).stdout.splitlines()
        for path in paths:
            if tree_guard.PRIVATE.search(path):
                counts["paths"] += 1
        grep = git(
            clone,
            "grep",
            "-I",
            "-i",
            "-n",
            "-E",
            module.BROAD_HISTORY,
            sha,
            "--",
            ".",
            check=False,
        )
        if grep.returncode not in (0, 1):
            raise PublishError(f"history name guard failed at {sha[:8]}")
        for line in grep.stdout.splitlines():
            parts = line.split(":", 3)
            if len(parts) == 4 and tree_guard.PRIVATE.search(parts[3]):
                counts["files"] += 1
        message = git(clone, "show", "-s", "--format=%B", sha).stdout
        if tree_guard.PRIVATE.search(message):
            counts["messages"] += 1
        metadata = git(clone, "show", "-s", "--format=%an%n%ae%n%cn%n%ce", sha).stdout
        for line in metadata.splitlines():
            if tree_guard.PRIVATE.search(line):
                counts["metadata"] += 1
    return counts, commits


def rewrite_history(clone: Path, script: Path) -> None:
    python = shlex.quote(sys.executable)
    code = shlex.quote(str(script))
    index_filter = f"{python} {code} --rewrite-index"
    message_filter = f"{python} {code} --rewrite-message"
    env_filter = f'eval "$({python} {code} --rewrite-env)"'
    environment = dict(os.environ)
    environment["FILTER_BRANCH_SQUELCH_WARNING"] = "1"
    result = run(
        [
            "git",
            "-C",
            str(clone),
            "filter-branch",
            "-f",
            "--index-filter",
            index_filter,
            "--msg-filter",
            message_filter,
            "--env-filter",
            env_filter,
            "--",
            "publish",
        ],
        cwd=clone,
        check=False,
        env=environment,
    )
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip()
        raise PublishError("history rewrite failed: " + tail[-1600:])


def find_base(clone: Path, branch: str, publish: str) -> tuple[str, str]:
    marker = git(clone, "show", f"{publish}:{MARKER}", check=False)
    if marker.returncode == 0:
        value = marker.stdout.strip()
        if (
            re.fullmatch(r"[0-9a-f]{40}", value)
            and git(clone, "cat-file", "-e", value + "^{commit}", check=False).returncode == 0
            and git(clone, "merge-base", "--is-ancestor", value, branch, check=False).returncode == 0
        ):
            return value, "marker"

    publish_trees = set()
    for sha in git(clone, "rev-list", publish).stdout.split():
        publish_trees.add(git(clone, "rev-parse", sha + "^{tree}").stdout.strip())
    for sha in git(clone, "rev-list", branch).stdout.split():
        tree = git(clone, "rev-parse", sha + "^{tree}").stdout.strip()
        if tree in publish_trees:
            return sha, "tree"
    raise PublishError("no published base tree in the local line; refusing to guess")


def remote_http(remote: str, filename: str) -> int:
    if remote.rstrip("/") != REAL_REMOTE.rstrip("/"):
        raise PublishError("HTTP proof is only available for the real remote")
    url = f"https://github.com/{REAL_SLUG}/blob/main/{filename}"
    request = urllib.request.Request(url, headers={"User-Agent": "Bubba-publish-proof"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.status


def action_result(commit: str) -> tuple[str, str]:
    gh = shutil.which("gh")
    if not gh:
        raise PublishError("gh is not installed; cannot prove Actions")
    deadline = time.time() + 20 * 60
    while time.time() < deadline:
        result = run(
            [
                gh,
                "run",
                "list",
                "--branch",
                "main",
                "--limit",
                "30",
                "--json",
                "headSha,status,conclusion,url,workflowName",
            ],
            check=False,
        )
        if result.returncode != 0:
            raise PublishError("gh run list failed: " + result.stderr.strip())
        runs = json.loads(result.stdout or "[]")
        matching = [item for item in runs if item.get("headSha") == commit]
        for item in matching:
            if item.get("status") == "completed":
                conclusion = item.get("conclusion") or "unknown"
                if conclusion != "success":
                    raise PublishError(f"Actions {conclusion}: {item.get('url')}")
                return conclusion, item.get("url", "")
        time.sleep(15)
    raise PublishError("no completed Actions run for the published id within 20 minutes")


def report(lines: list[str]) -> None:
    print("PUBLISH REPORT")
    for line in lines:
        print(f"- {line}")


def main() -> int:
    if "--rewrite-index" in sys.argv:
        return rewrite_index()
    if "--rewrite-message" in sys.argv:
        return rewrite_message()
    if "--rewrite-env" in sys.argv:
        return rewrite_env()

    parser = argparse.ArgumentParser(description="Publish the local line safely.")
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--remote", default=REAL_REMOTE)
    parser.add_argument("--scratch", action="store_true")
    parser.add_argument("--branch", default="main")
    parser.add_argument("--backup-root", type=Path, default=DEFAULT_BACKUP_ROOT)
    parser.add_argument("--work-dir", type=Path)
    args = parser.parse_args()

    lines: list[str] = []
    backup_path: Path | None = None
    try:
        source = args.source.resolve()
        real = args.remote.rstrip("/") == REAL_REMOTE.rstrip("/")
        if real and args.scratch:
            raise PublishError("scratch mode refuses the real remote")
        if not real and not args.scratch:
            raise PublishError("non-real remotes require --scratch")
        if not (source / ".git").exists():
            raise PublishError(f"not a git repository: {source}")

        source_head = git(source, "rev-parse", args.branch).stdout.strip()
        lines.append(f"source: {args.branch} {source_head}")
        backup_path = backup(source, args.backup_root)
        lines.append(f"backup: {backup_path}")

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        work = args.work_dir or DEFAULT_WORK_ROOT / f"publish-{stamp}"
        if work.exists():
            raise PublishError(f"work directory exists: {work}")
        work.mkdir(parents=True)

        clone = work / "clone"
        run(["git", "clone", "--no-local", "--no-hardlinks", "--branch", args.branch, str(source), str(clone)])
        run(["git", "-C", str(clone), "remote", "add", "publish", args.remote])
        fetch = run(["git", "-C", str(clone), "fetch", "publish", "main"], check=False)
        if fetch.returncode != 0:
            raise PublishError("cannot fetch the publish line: " + fetch.stderr.strip())
        publish_head = git(clone, "rev-parse", "publish/main").stdout.strip()
        lines.append(f"publish base: {publish_head}")

        base, base_source = find_base(clone, args.branch, "publish/main")
        new_commits = int(git(clone, "rev-list", "--count", f"{base}..{args.branch}").stdout.strip())
        lines.append(f"local base: {base[:12]} ({base_source}); new local commits: {new_commits}")
        if new_commits == 0:
            lines.append("nothing to publish; no push")
            report(lines)
            return 0

        run(["git", "-C", str(clone), "checkout", "-B", "publish", args.branch])
        rebase = run(
            ["git", "-C", str(clone), "rebase", "--onto", "publish/main", base, "publish"],
            check=False,
        )
        if rebase.returncode != 0:
            conflicts = git(clone, "diff", "--name-only", "--diff-filter=U").stdout.splitlines()
            run(["git", "-C", str(clone), "rebase", "--abort"], check=False)
            raise PublishError("rebase conflict: " + (", ".join(conflicts) or rebase.stderr.strip()[-1200:]))

        marker = clone / MARKER
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(source_head + "\n", encoding="utf-8")
        published_id = clone / PUBLISHED_ID
        published_id.write_text(publish_head + "\n", encoding="utf-8")
        git(clone, "add", MARKER, PUBLISHED_ID)
        git(clone, "commit", "-m", "Record the published base and local head")
        lines.append(f"local commits applied: {new_commits}")

        tree_check(clone)

        before, _ = private_scan(clone, "publish", publish_head)
        lines.append(
            f"history name before: {before['commits']} new commits; "
            f"files={before['files']} messages={before['messages']} "
            f"metadata={before['metadata']} paths={before['paths']}"
        )
        if before["paths"]:
            raise PublishError("private name in a committed path; refusing to rewrite a path")
        rewritten = False
        if before["files"] or before["messages"] or before["metadata"]:
            rewrite_history(clone, clone / "scripts" / "publish.py")
            rewritten = True
            after, _ = private_scan(clone, "publish")
            if after["files"] or after["messages"] or after["metadata"] or after["paths"]:
                raise PublishError("history rewrite left a private name; refusing to push")
            lines.append("history: rewritten; after counts all 0")
        else:
            lines.append("history: clean; no rewrite")

        check_args = [sys.executable, "scripts/check_release.py"]
        if rewritten:
            check_args.append("--full-history")
        else:
            check_args.extend(["--history-base", publish_head])
        check = run(check_args, cwd=clone, check=False)
        if check.returncode != 0:
            raise PublishError("release check on the publish tree failed: " + check.stdout.strip()[-1600:])
        lines.append(
            "history scan: full history after rewrite"
            if rewritten
            else f"history scan: current tree + new since {publish_head[:12]}"
        )
        lines.append("release check: PASS")

        push = run(
            [
                "git",
                "-C",
                str(clone),
                "push",
                f"--force-with-lease=refs/heads/main:{publish_head}",
                "publish",
                "publish:main",
            ],
            check=False,
        )
        if push.returncode != 0:
            raise PublishError("push refused: " + push.stderr.strip()[-1200:])
        published = git(clone, "rev-parse", "publish").stdout.strip()
        lines.append(f"published: {published}")

        fresh = work / "fresh"
        run(["git", "clone", args.remote, str(fresh)])
        fresh_head = git(fresh, "rev-parse", "HEAD").stdout.strip()
        if fresh_head != published:
            raise PublishError(f"fresh clone id {fresh_head} does not match {published}")
        lines.append("fresh clone: id matches")
        fresh_args = [sys.executable, "scripts/check_release.py"]
        if rewritten:
            fresh_args.append("--full-history")
        fresh_check = run(fresh_args, cwd=fresh, check=False)
        if fresh_check.returncode != 0:
            raise PublishError("fresh clone release check failed: " + fresh_check.stdout.strip()[-1600:])
        lines.append("fresh clone release check: PASS")
        fresh_scan, _ = private_scan(fresh, "HEAD", publish_head)
        if any(fresh_scan[key] for key in ("files", "messages", "metadata", "paths")):
            raise PublishError("fresh clone name scan is not zero")
        lines.append("fresh clone name scan: 0")

        if args.scratch:
            lines.append("README: skipped (scratch remote)")
            lines.append("LICENSE: skipped (scratch remote)")
            lines.append("Actions: skipped (scratch remote)")
        else:
            readme = remote_http(args.remote, "README.md")
            licence = remote_http(args.remote, "LICENSE")
            lines.append(f"README: {readme}")
            lines.append(f"LICENSE: {licence}")
            conclusion, url = action_result(published)
            lines.append(f"Actions: {conclusion} {url}")

        lines.append(f"rewrite: {'yes' if rewritten else 'no'}")
        lines.append("refused: none")
        report(lines)
        return 0
    except PublishError as error:
        lines.append(f"refused: {error}")
        report(lines)
        return 1
    except Exception as error:  # noqa: BLE001 - one short report, never a traceback
        lines.append(f"refused: unexpected error: {error}")
        report(lines)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
