"""Run the same EvalScope benchmark before training and after it, then compare.

One command, two runs, two reports side by side:

    python scripts/evalscope_bench.py --stage before
    python scripts/evalscope_bench.py --stage after
    python scripts/evalscope_bench.py --compare

Every folder comes from ``configs/paths.json``: the EvalScope install, the GGUF
the llama.cpp engine serves, and the model folder that holds the step count. No
drive letter is written here, and every cache stays beside the install.

The report folder is named by model, step count and stage, so an "after" run can
never be mistaken for a "before" run:

    <evalscope_root>/reports/bubba-7b-a1b-step000000-before-20261211-1815/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parent.parent
PATHS_FILE = PROJECT / "configs" / "paths.json"
# Four small sets, one per area, chosen to run in minutes on one 3060:
#   humaneval      coding      runs the model's Python against the tests
#   gsm8k          reasoning   exact match on the final number
#   bfcl_v4        tool use    function-call match; multi_turn_base is the agentic part
#   needle_haystack memory     finds a fact in a long text; judged by the same model
DEFAULT_DATASETS = "humaneval,gsm8k,bfcl_v4,needle_haystack"
DEFAULT_LIMIT = 20
# BFCL's multi-turn rows need more than the site's 4096 default; 8192 fits the
# 12 GB card with the Q6_K weights (about 7.0 GB used).
DEFAULT_CTX = 8192
# The needle set asks a judge, and BFCL needs UTF-8 on Windows. The judge is the
# same model on the same port: no second model is loaded, so one GPU tenant only.
DEFAULT_DATASET_ARGS = (
    '{"bfcl_v4": {"subset_list": ["simple_python", "multi_turn_base"]}, '
    '"needle_haystack": {"context_lengths_min": 800, "context_lengths_max": 1600, '
    '"context_lengths_num_intervals": 2}}'
)
ENGINE_PORTS = {"llamacpp": 8021, "pytorch": 8011}


def read_paths() -> dict[str, Any]:
    try:
        payload = json.loads(PATHS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        payload = {}
    return payload if isinstance(payload, dict) else {}


def folder(key: str, default: str) -> Path:
    raw = str(read_paths().get(key) or default).strip()
    path = Path(raw).expanduser()
    return path if path.is_absolute() else (PROJECT / path)


def model_folder(name: str) -> Path:
    roots = read_paths().get("model_roots") or ["TrainWebsite/exports"]
    for item in roots:
        path = Path(str(item)).expanduser()
        path = path if path.is_absolute() else (PROJECT / path)
        if (path / name / "config.json").is_file():
            return path / name
    first = Path(str(roots[0])).expanduser()
    return (first if first.is_absolute() else PROJECT / first) / name


def step_count(name: str) -> int:
    """The model's own step count, so the report name says which weights ran."""

    lineage = model_folder(name) / "lineage.json"
    try:
        payload = json.loads(lineage.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    try:
        return int(payload.get("steps_total") or 0)
    except (TypeError, ValueError):
        return 0


def health(port: int, timeout: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout) as reply:
            return reply.status == 200
    except (urllib.error.URLError, OSError):
        return False


def wait_health(port: int, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if health(port):
            return True
        time.sleep(1.0)
    return False


def start_llamacpp(gguf: Path, port: int, ctx: int, log_dir: Path) -> subprocess.Popen:
    exe = PROJECT / "tools" / "llama-b13132-cuda12" / "llama-server.exe"
    if not exe.is_file():
        raise SystemExit(f"llama-server is missing at {exe}")
    if not gguf.is_file():
        raise SystemExit(f"no GGUF at {gguf}; export one on the Server page first")
    log_dir.mkdir(parents=True, exist_ok=True)
    log = (log_dir / f"llama-server-{port}.log").open("w", encoding="utf-8")
    command = [
        str(exe),
        "-m",
        str(gguf),
        "-ngl",
        "99",  # every layer on the GPU: this benchmark never runs on the CPU
        "-c",
        str(int(ctx)),
        "--host",
        "127.0.0.1",
        "--port",
        str(int(port)),
        "--seed",
        "42",
    ]
    print("starting:", " ".join(command))
    return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)


def eval_env(root: Path) -> dict[str, str]:
    """Every cache beside the install, so nothing lands on the C: drive."""

    env = dict(os.environ)
    cache = root / "cache"
    for name in ("hf", "modelscope", "tmp", "pip"):
        (cache / name).mkdir(parents=True, exist_ok=True)
    env.update(
        HF_HOME=str(cache / "hf"),
        MODELSCOPE_CACHE=str(cache / "modelscope"),
        TMPDIR=str(cache / "tmp"),
        TMP=str(cache / "tmp"),
        TEMP=str(cache / "tmp"),
        PIP_CACHE_DIR=str(cache / "pip"),
        HF_HUB_DISABLE_TELEMETRY="1",
        # BFCL reads its data files as UTF-8; the Windows default code page fails.
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8",
    )
    return env


def run_eval(
    root: Path,
    model: str,
    port: int,
    datasets: str,
    limit: int,
    work_dir: Path,
    dataset_args: str | None,
    judge: str | None,
    batch_size: int | None = None,
) -> int:
    exe = root / ".venv" / "Scripts" / "evalscope.exe"
    if not exe.is_file():
        raise SystemExit(f"EvalScope is not installed at {exe}")
    command = [
        str(exe),
        "eval",
        "--model",
        model,
        "--api-url",
        f"http://127.0.0.1:{port}/v1",
        "--api-key",
        "none",
        "--eval-type",
        "openai_api",
        "--datasets",
        *[item.strip() for item in datasets.split(",") if item.strip()],
        "--limit",
        str(int(limit)),
        "--work-dir",
        str(work_dir),
        "--no-timestamp",
        # One over-long row must not throw away the sets that already finished.
        "--ignore-errors",
    ]
    if dataset_args:
        command += ["--dataset-args", dataset_args]
    if batch_size:
        # The site's server runs one generation at a time. A fan-out wider than
        # its slots only waits in the queue, and a 30 s queue wait is a 503.
        command += ["--eval-batch-size", str(int(batch_size))]
    if judge:
        command += ["--judge", judge]
    print("running:", " ".join(command))
    return subprocess.call(command, env=eval_env(root))


def collect(work_dir: Path) -> dict[str, dict[str, Any]]:
    """One line per dataset, from the report JSON EvalScope writes."""

    scores: dict[str, dict[str, Any]] = {}
    for path in sorted((work_dir / "reports").glob("*/*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        metrics = payload.get("metrics") or []
        if not metrics:
            continue
        primary = metrics[0]
        identity = primary.get("identity") or {}
        perf = payload.get("perf_metrics") or {}
        scores[payload.get("dataset_name") or path.stem] = {
            "pretty": payload.get("dataset_pretty_name") or path.stem,
            "metric": identity.get("name") or "score",
            "score": primary.get("score"),
            "num": primary.get("num"),
            "correct": primary.get("num_correct"),
            "tokens_per_second": perf.get("output_throughput")
            or perf.get("avg_output_throughput")
            or perf.get("throughput"),
        }
    return scores


def _sha256_file(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def run_record(model: str, datasets: str, limit: int) -> dict[str, Any]:
    """What makes this run comparable later: the template and the loader.

    A score means nothing without them. The template decides what the model
    reads, and the loader decides how the weights were read; either one moving
    makes an old number a different measurement.
    """

    folder_path = model_folder(model)
    template = ""
    try:
        config = json.loads((folder_path / "tokenizer_config.json").read_text(encoding="utf-8"))
        template = str(config.get("chat_template") or "")
    except (OSError, ValueError):
        pass
    model_config = folder_path / "config.json"
    version = None
    try:
        payload = json.loads(model_config.read_text(encoding="utf-8"))
        version = payload.get("version") or payload.get("bubba_version")
    except (OSError, ValueError):
        pass
    return {
        "datasets": [item.strip() for item in datasets.split(",") if item.strip()],
        "limit": int(limit),
        "chat_template": {
            "source": "tokenizer_config.json chat_template",
            "sha256": hashlib.sha256(template.encode("utf-8")).hexdigest() if template else None,
            "chars": len(template),
            "preview": " ".join(template.split())[:160],
        },
        "loader": {
            "source": "bubba/serving/backend.py + config.json",
            "backend_sha256": _sha256_file(PROJECT / "bubba" / "serving" / "backend.py"),
            "config_sha256": _sha256_file(model_config),
            "version": version,
        },
    }


def write_summary(
    work_dir: Path,
    model: str,
    stage: str,
    steps: int,
    scores: dict,
    record: dict[str, Any] | None = None,
    label: str | None = None,
) -> None:
    lines = [
        f"# EvalScope: {model}, step {steps}, {stage}",
        "",
        f"Run at {datetime.now().strftime('%Y-%m-%d %H:%M')}.",
        "",
        "| Dataset | Metric | Score | Correct | Rows |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in scores.values():
        score = item["score"]
        shown = f"{score * 100:.1f}%" if isinstance(score, (int, float)) else "-"
        lines.append(
            f"| {item['pretty']} | {item['metric']} | {shown} | "
            f"{item['correct'] if item['correct'] is not None else '-'} | {item['num'] or '-'} |"
        )
    lines += ["", f"Raw reports: `{work_dir}`", ""]
    (work_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    payload: dict[str, Any] = {
        "model": model,
        "stage": stage,
        "steps": steps,
        "label": label,
        "scores": scores,
    }
    if record:
        payload.update(record)
    (work_dir / "scores.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def latest(root: Path, model: str, stage: str) -> Path | None:
    found = sorted((root / "reports").glob(f"{model}-step*-{stage}-*"))
    return found[-1] if found else None


def compare(root: Path, model: str) -> int:
    before = latest(root, model, "before")
    after = latest(root, model, "after")
    if before is None or after is None:
        missing = "before" if before is None else "after"
        print(f"no {missing} report yet under {root / 'reports'}")
        return 2
    old = json.loads((before / "scores.json").read_text(encoding="utf-8"))
    new = json.loads((after / "scores.json").read_text(encoding="utf-8"))
    lines = [
        f"# {model}: before and after training",
        "",
        f"- before: `{before.name}` (step {old['steps']})",
        f"- after: `{after.name}` (step {new['steps']})",
        "",
        "| Dataset | Before | After | Change |",
        "| --- | --- | --- | --- |",
    ]
    for name, item in new["scores"].items():
        old_score = (old["scores"].get(name) or {}).get("score")
        new_score = item.get("score")
        if isinstance(old_score, (int, float)) and isinstance(new_score, (int, float)):
            change = f"{(new_score - old_score) * 100:+.1f} points"
            line = (
                f"| {item['pretty']} | {old_score * 100:.1f}% | {new_score * 100:.1f}% | {change} |"
            )
        else:
            line = f"| {item['pretty']} | - | - | - |"
        lines.append(line)
    lines += ["", f"Reports: `{before}` and `{after}`", ""]
    text = "\n".join(lines)
    (root / "reports" / "compare.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("before", "after", "auto"), default="auto")
    parser.add_argument("--model", default="bubba-7b-a1b")
    parser.add_argument("--engine", choices=tuple(ENGINE_PORTS), default="llamacpp")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--datasets", default=DEFAULT_DATASETS)
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--ctx", type=int, default=DEFAULT_CTX)
    parser.add_argument("--dataset-args", default=DEFAULT_DATASET_ARGS)
    parser.add_argument(
        "--judge",
        default=None,
        help="judge JSON; default is this model on this port, so no second model loads",
    )
    parser.add_argument("--no-judge", action="store_true", help="run without a judge")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="requests in flight; 1 for a server that answers one at a time",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="what this run is, in the report: 'before mix-v2', 'after mix-v2', ...",
    )
    parser.add_argument("--gguf", default=None, help="the GGUF to serve; default is the Q6_K")
    parser.add_argument("--no-server", action="store_true", help="use a server already running")
    parser.add_argument(
        "--compare", action="store_true", help="only compare the two latest reports"
    )
    args = parser.parse_args()

    root = folder("evalscope_root", "tools/evalscope")
    if args.compare:
        return compare(root, args.model)

    port = args.port or ENGINE_PORTS[args.engine]
    steps = step_count(args.model)
    stage = args.stage
    if stage == "auto":
        stage = "before" if steps == 0 else "after"
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    work_dir = root / "reports" / f"{args.model}-step{steps:06d}-{stage}-{stamp}"

    server: subprocess.Popen | None = None
    if not health(port):
        if args.no_server:
            raise SystemExit(f"nothing answers on port {port}; start a server or drop --no-server")
        if args.engine != "llamacpp":
            raise SystemExit(
                f"nothing answers on port {port}. Start the PyTorch server on the Server page first."
            )
        gguf = (
            Path(args.gguf)
            if args.gguf
            else folder("gguf_root", "cache/gguf") / (f"{args.model}-Q6_K.gguf")
        )
        server = start_llamacpp(gguf, port, args.ctx, root / "logs")
        if not wait_health(port, 180):
            server.terminate()
            raise SystemExit(f"llama-server did not answer on port {port} in 3 minutes")
        print(f"llama-server is ready on port {port}")

    judge = args.judge
    if judge is None and not args.no_judge:
        judge = json.dumps(
            {
                "models": [
                    {
                        "model_id": args.model,
                        "api_url": f"http://127.0.0.1:{port}/v1",
                        "api_key": "none",
                    }
                ]
            }
        )
    try:
        code = run_eval(
            root,
            args.model,
            port,
            args.datasets,
            args.limit,
            work_dir,
            args.dataset_args,
            judge,
            args.batch_size,
        )
    finally:
        if server is not None:
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
            print("llama-server stopped")

    if code != 0:
        print(f"EvalScope exited with {code}; see {work_dir}")
        return code
    scores = collect(work_dir)
    if not scores:
        print(f"no scores found under {work_dir}; the run may have failed")
        return 1
    write_summary(
        work_dir,
        args.model,
        stage,
        steps,
        scores,
        run_record(args.model, args.datasets, args.limit),
        args.label,
    )
    print(f"\nreport: {work_dir}")
    for item in scores.values():
        score = item["score"]
        shown = f"{score * 100:.1f}%" if isinstance(score, (int, float)) else "-"
        print(f"  {item['pretty']}: {shown} ({item['metric']}, {item['num']} rows)")
    other = latest(root, args.model, "after" if stage == "before" else "before")
    if other is not None:
        print(f"\nthe other stage is ready to compare: {other.name}")
        print(f"  python {Path(__file__).name} --compare")
    return 0


if __name__ == "__main__":
    sys.exit(main())
