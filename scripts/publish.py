#!/usr/bin/env python3
"""Publish one content commit and one id-marker commit.

The command never touches the main worktree.  It backs that worktree up, then
works in a clean clone.

The content commit is the committed local tree laid on top of the published
head.  The driver must be the copy in the checked-out source worktree, and the
source worktree's HEAD must be the branch being published.  The five protected
licence-credit files must be byte-identical to the published base before the
content commit is made; they are never part of a rebase.  The marker commit on top writes both id files to the content id and
is pushed with it.  The command reads the files back from the remote before it
continues.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from datetime import datetime
from pathlib import Path

REAL_REMOTE = "https://github.com/RNGBubba/Bubba1.7b.git"
REAL_SLUG = "RNGBubba/Bubba1.7b"
DEFAULT_BACKUP_ROOT = Path("E:/BubbaAIv2-backups")
DEFAULT_WORK_ROOT = Path("E:/BubbaAIv2-tmp")

ID_PATH = "release/PUBLISHED_ID"
LOCAL_ID_PATH = "release/PUBLISHED_LOCAL"
PROTECTED = (
    "NOTICE.md",
    "MODEL_CARD.md",
    "release/DERIVATIVE_STATEMENT.md",
    "release/HF_MODEL_CARD.md",
    "vault/80 Release/Licence.md",
)
LEGACY_A827 = "a827429bf13a6f081f3b5f2dc0fe282760cccedb"
LEGACY_ID = "b900ddcc4ed57908d19c423f8ab091628d584a17"
LEGACY_LOCAL = "3861ffd56a47b8426b76e1c470a60922031411ec"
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


def blob_at(repo: Path, ref: str, path: str) -> str | None:
    result = git(repo, "rev-parse", f"{ref}:{path}", check=False)
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def show_bytes(repo: Path, ref: str, path: str) -> bytes:
    return git(repo, "show", f"{ref}:{path}", check=False, text=False).stdout


def diff_preview(repo: Path, incoming_ref: str, current_ref: str, path: str) -> str:
    with tempfile.TemporaryDirectory(prefix="publish-protected-") as directory:
        incoming = Path(directory) / "incoming"
        current = Path(directory) / "current"
        incoming.write_bytes(show_bytes(repo, incoming_ref, path))
        current.write_bytes(show_bytes(repo, current_ref, path))
        result = run(
            [
                "git",
                "diff",
                "--no-index",
                "--unified=3",
                "--",
                str(incoming),
                str(current),
            ],
            check=False,
        )
        lines = result.stdout.splitlines()
        return "\n".join(lines[:24])


def driver_check(source: Path, branch: str, source_head: str) -> str:
    running = Path(__file__).resolve()
    expected = (source / "scripts" / "publish.py").resolve()
    if running != expected:
        raise PublishError(
            f"driver is {running}, but the source tree's driver is {expected}; "
            "run the source tree's own scripts/publish.py"
        )
    head = git(source, "rev-parse", "HEAD").stdout.strip()
    if head != source_head:
        raise PublishError(
            f"source worktree HEAD {head[:12]} is not {branch} {source_head[:12]}; "
            f"check out {branch} and run its scripts/publish.py"
        )
    return (
        f"driver: {running} (protected {len(PROTECTED)} files; "
        f"source HEAD {head[:12]} is {branch})"
    )


def protected_check(clone: Path, source_head: str, publish_head: str) -> str:
    for path in PROTECTED:
        current = blob_at(clone, source_head, path)
        incoming = blob_at(clone, publish_head, path)
        if current is None or incoming is None:
            raise PublishError(
                f"protected file missing: {path} "
                f"(current={current or 'missing'}, incoming={incoming or 'missing'})"
            )
        if current != incoming:
            preview = diff_preview(clone, publish_head, source_head, path)
            raise PublishError(
                f"protected file differs: {path}\n"
                f"  current local: {current}\n"
                f"  incoming base: {incoming}\n"
                f"  protected files must be byte-identical before publish.\n"
                f"{preview}"
            )
    return f"protected: {len(PROTECTED)} files byte-identical"


def build_content(clone: Path, source_head: str, publish_head: str) -> str:
    tree = git(clone, "rev-parse", f"{source_head}^{{tree}}").stdout.strip()
    message = (
        "Publish the local tree\n\n"
        f"source local: {source_head}\n"
        f"base: {publish_head}\n"
        "Content is one commit copied from the committed local tree. "
        "The five protected licence-credit files are byte-identical to the "
        "base and are not changed."
    )
    return run(
        ["git", "-C", str(clone), "commit-tree", tree, "-p", publish_head, "-m", message]
    ).stdout.strip()


def build_marker_commit(clone: Path, content: str) -> str:
    index_path = clone / ".git" / "publish-marker-index"
    index_path.unlink(missing_ok=True)
    environment = dict(os.environ)
    environment["GIT_INDEX_FILE"] = str(index_path)
    run(
        ["git", "-C", str(clone), "read-tree", f"{content}^{{tree}}"],
        env=environment,
        check=True,
    )
    for path in (ID_PATH, LOCAL_ID_PATH):
        blob = git(
            clone,
            "hash-object",
            "-w",
            "--stdin",
            input_data=(content + "\n").encode("utf-8"),
            text=False,
        ).stdout.strip().decode("ascii")
        run(
            [
                "git",
                "-C",
                str(clone),
                "update-index",
                "--add",
                "--cacheinfo",
                f"100644,{blob},{path}",
            ],
            env=environment,
            check=True,
        )
    tree = run(["git", "-C", str(clone), "write-tree"], env=environment).stdout.strip()
    message = (
        "Record the published id\n\n"
        f"Published content: {content}\n"
        "Both id files carry the content commit that was pushed. "
        "A commit cannot contain its own id, so this one-file-per-id marker "
        "commit records it."
    )
    commit = run(
        ["git", "-C", str(clone), "commit-tree", tree, "-p", content, "-m", message]
    ).stdout.strip()
    index_path.unlink(missing_ok=True)
    return commit


def read_id_file(repo: Path, ref: str, path: str) -> str:
    result = git(repo, "show", f"{ref}:{path}", check=False)
    if result.returncode != 0:
        return ""
    return result.stdout.strip()


def check_incoming_ids(clone: Path, publish_head: str) -> str:
    published = read_id_file(clone, publish_head, ID_PATH)
    local = read_id_file(clone, publish_head, LOCAL_ID_PATH)
    if not published and not local:
        return "incoming: no id files; first publish"
    if not published or not local:
        raise PublishError(
            "incoming id files are incomplete: "
            f"{ID_PATH}={published or 'missing'}, "
            f"{LOCAL_ID_PATH}={local or 'missing'}; refusing"
        )
    parent = git(clone, "rev-parse", f"{publish_head}^", check=False).stdout.strip()
    if parent and published == local == parent:
        return "incoming: both id files equal the content parent"
    if (
        publish_head == LEGACY_A827
        and published == LEGACY_ID
        and local == LEGACY_LOCAL
    ):
        return "incoming: legacy a827 repair; the marker will replace its bad pair"
    raise PublishError(
        "incoming id files are not a validated content/marker pair: "
        f"{ID_PATH}={published}, {LOCAL_ID_PATH}={local}, "
        f"head parent={parent or 'missing'}; refusing"
    )


def verify_remote_ids(clone: Path, content: str, remote_ref: str) -> tuple[str, str, str]:
    head = git(clone, "rev-parse", remote_ref).stdout.strip()
    parent = git(clone, "rev-parse", f"{head}^", check=False).stdout.strip()
    published = read_id_file(clone, remote_ref, ID_PATH)
    local = read_id_file(clone, remote_ref, LOCAL_ID_PATH)
    fails = []
    if published != content:
        fails.append(f"{ID_PATH}={published or 'missing'}")
    if local != content:
        fails.append(f"{LOCAL_ID_PATH}={local or 'missing'}")
    if parent != content:
        fails.append(f"content {content[:12]} is not the direct parent of {head[:12]}")
    if git(clone, "cat-file", "-e", content + "^{commit}", check=False).returncode != 0:
        fails.append(f"content {content[:12]} is not a commit")
    if fails:
        raise PublishError(
            "published id files do not agree with the remote: " + "; ".join(fails)
        )
    return head, published, local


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
    parser = argparse.ArgumentParser(description="Publish the local tree safely.")
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--remote", default=REAL_REMOTE)
    parser.add_argument("--scratch", action="store_true")
    parser.add_argument("--branch", default="main")
    parser.add_argument("--backup-root", type=Path, default=DEFAULT_BACKUP_ROOT)
    parser.add_argument("--work-dir", type=Path)
    args = parser.parse_args()

    lines: list[str] = []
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
        lines.append(driver_check(source, args.branch, source_head))
        lines.append(f"backup: {backup(source, args.backup_root)}")

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        work = args.work_dir or DEFAULT_WORK_ROOT / f"publish-{stamp}"
        if work.exists():
            raise PublishError(f"work directory exists: {work}")
        work.mkdir(parents=True)

        clone = work / "clone"
        run(
            [
                "git",
                "clone",
                "--no-local",
                "--no-hardlinks",
                "--branch",
                args.branch,
                str(source),
                str(clone),
            ]
        )
        run(["git", "-C", str(clone), "remote", "add", "publish", args.remote])
        fetch = run(["git", "-C", str(clone), "fetch", "publish", "main"], check=False)
        if fetch.returncode != 0:
            raise PublishError("cannot fetch the publish line: " + fetch.stderr.strip())
        publish_head = git(clone, "rev-parse", "publish/main").stdout.strip()
        lines.append(f"publish base: {publish_head}")

        old_id = read_id_file(clone, publish_head, ID_PATH)
        old_local = read_id_file(clone, publish_head, LOCAL_ID_PATH)
        if old_id or old_local:
            lines.append(
                f"incoming id files: {ID_PATH}={old_id or 'missing'}; "
                f"{LOCAL_ID_PATH}={old_local or 'missing'}"
            )

        lines.append(check_incoming_ids(clone, publish_head))
        lines.append(protected_check(clone, source_head, publish_head))

        content = build_content(clone, source_head, publish_head)
        marker = build_marker_commit(clone, content)
        git(clone, "checkout", "-B", "publish", marker)
        lines.append(f"content commit: {content}")
        lines.append(f"marker commit: {marker}")
        lines.append("published id files: both set to the content id")

        check_args = [
            sys.executable,
            "scripts/check_release.py",
            "--history-base",
            publish_head,
        ]
        check = run(check_args, cwd=clone, check=False)
        if check.returncode != 0:
            raise PublishError(
                "release check on the publish tree failed: " + check.stdout.strip()[-1800:]
            )
        lines.append("release check: PASS")
        scan, _ = private_scan(clone, marker, publish_head)
        if any(scan[key] for key in ("files", "messages", "metadata", "paths")):
            raise PublishError(f"name guard on new commits: {scan}")
        lines.append("new-commit name scan: 0")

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
        run(["git", "-C", str(clone), "fetch", "publish", "main"])
        remote_head, file_id, file_local = verify_remote_ids(clone, content, "publish/main")
        lines.append(f"remote head after push: {remote_head}")
        lines.append(f"{ID_PATH}: {file_id}")
        lines.append(f"{LOCAL_ID_PATH}: {file_local}")
        lines.append("read back: both id files equal the pushed content commit")

        fresh = work / "fresh"
        run(["git", "clone", args.remote, str(fresh)])
        fresh_head, fresh_id, fresh_local = verify_remote_ids(fresh, content, "HEAD")
        if fresh_head != remote_head:
            raise PublishError(f"fresh clone id {fresh_head} does not match {remote_head}")
        lines.append("fresh clone: id matches; both id files read back")
        fresh_args = [sys.executable, "scripts/check_release.py"]
        fresh_check = run(fresh_args, cwd=fresh, check=False)
        if fresh_check.returncode != 0:
            raise PublishError(
                "fresh clone release check failed: " + fresh_check.stdout.strip()[-1800:]
            )
        lines.append("fresh clone release check: PASS")
        fresh_scan, _ = private_scan(fresh, "HEAD", content)
        if any(fresh_scan[key] for key in ("files", "messages", "metadata", "paths")):
            raise PublishError(f"fresh clone name scan is not zero: {fresh_scan}")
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
            conclusion, url = action_result(remote_head)
            lines.append(f"Actions: {conclusion} {url}")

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
