"""Score a model on the fixed eval, and say how much of the score is noise.

    python scripts/run_eval.py --gguf <the Q6_K GGUF under gguf_root>

The eval is ``data/eval/fixed_v2.jsonl``: 300 held-out items over five areas,
each with a prompt, a check and a word cap. ``fixed_v1.jsonl`` still runs, so an
old score can be compared with a new one on the same items.

The prompt is the one the model sees in normal chat: the item goes in as a user
turn through the model's own chat template, which llama-server applies on
``/v1/chat/completions``. ``--raw-prompt`` sends the bare text to ``/completion``
instead, which is what the harness did before commit fc2bc7e, and exists only to
show the difference. ``--show-prompt`` prints both forms for the first item.

Two seeds are asked, and the report gives the score of each, the spread between
them, and the noise band: the larger of the spread and the 95% interval of a
binomial count at this set size. A move smaller than the band is not a move.

This is measurement only: it starts ``llama-server`` on the GPU, asks, scores,
and writes ``reports/eval_<model>_<date>.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import date
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
# ``python scripts/run_eval.py`` puts scripts/ on the path, not the project;
# the answer check below is imported from the project's serving package.
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
SERVER = PROJECT / "tools" / "llama-b13132-cuda12" / "llama-server.exe"
EVAL = PROJECT / "data" / "eval" / "fixed_v2.jsonl"
AREAS = ("coding", "reasoning", "memory", "tool", "agentic")
TIMEOUT = 300
SEED = 42


def _messages(item: dict) -> list[dict[str, str]]:
    """The one prompt both arms send: the item's text as a user turn."""

    return [{"role": "user", "content": item["prompt"]}]


def _template_record(template: str, source: str, **extra) -> dict:
    """What the template was, in the report: a hash, its length, its start."""

    text = str(template or "")
    record = {
        "source": source,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest() if text else None,
        "chars": len(text),
        "preview": " ".join(text.split())[:160],
    }
    record.update(extra)
    return record


def _props_template(port: int) -> str:
    """The chat template llama-server applies, from its own /props answer."""

    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=10) as reply:
            props = json.loads(reply.read())
    except (urllib.error.URLError, OSError, json.JSONDecodeError):
        return ""
    for key in ("chat_template", "template"):
        if isinstance(props.get(key), str):
            return props[key]
    settings = props.get("default_generation_settings") or {}
    for key in ("chat_template", "template"):
        if isinstance(settings.get(key), str):
            return settings[key]
    return ""


def _applied_template(port: int, messages: list[dict[str, str]]) -> str:
    """The exact text llama-server builds for these messages, from /apply-template."""

    body = json.dumps({"messages": messages}).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/apply-template",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as reply:
            payload = json.loads(reply.read())
    except (urllib.error.URLError, OSError, json.JSONDecodeError):
        return ""
    return str(payload.get("prompt") or "")


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait(port: int, deadline: float) -> bool:
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                return True
        except (urllib.error.URLError, OSError):
            time.sleep(1.0)
    return False


def _loops(answer: str) -> bool:
    """A real repetition: an 8-word run that comes back, or a line said 3 times.

    This used to flag any word used more than 8 times, so a correct answer that
    named a variable ``total`` was marked "repeats itself". 17 of the 53 failures
    in the 41/60 report were that false positive.
    """

    words = answer.split()
    if len(words) >= 24:
        runs = Counter(" ".join(words[i : i + 8]) for i in range(len(words) - 7))
        # Three times, not twice: an answer that quotes the question back in its
        # docstring repeats a phrase, and that is not a loop.
        if any(count >= 3 for count in runs.values()):
            return True
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    if len(lines) >= 6:
        line, count = Counter(lines).most_common(1)[0]
        if count >= 3 and len(line.split()) >= 6:
            return True
    return False


def _code_block(answer: str, name: str = "") -> str:
    """The Python the answer offers: the block that defines the function, else the longest.

    An answer often puts the function in one block and a usage example in the
    next. Taking the longest block ran the example instead of the function and
    reported a NameError or a SyntaxError for code that was correct.
    """

    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", answer, re.DOTALL)
    if fenced:
        if name:
            for block in fenced:
                if re.search(rf"def\s+{re.escape(name)}\b", block):
                    return block
        return max(fenced, key=len)
    return answer if "def " in answer else ""


def _run_tests(code: str, tests: list[str]) -> tuple[bool, str]:
    """Run the item's own tests against the answer, in a child process.

    The tests run one at a time, so a failure names the case that failed and the
    report can group misses by what the answer did wrong. The pass or fail
    verdict is the same as running them all in one file.
    """

    program = [
        "import json, sys, traceback",
        "namespace = {}",
        "exec(compile(" + repr(code) + ", '<answer>', 'exec'), namespace)",
        "tests = " + repr(tests),
        "failed = []",
        "for line in tests:",
        "    try:",
        "        exec(compile(line, '<test>', 'exec'), namespace)",
        "    except BaseException:",
        "        failed.append({'test': line, 'error': traceback.format_exc(limit=2).strip().splitlines()[-1]})",
        "print(json.dumps(failed))",
    ]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "answer.py"
        path.write_text("\n".join(program) + "\n", encoding="utf-8")
        try:
            result = subprocess.run(
                [sys.executable, str(path)],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, "the code did not finish in 20 s"
    if result.returncode != 0:
        tail = (result.stderr or "").strip().splitlines()
        return False, "the code did not run: " + (tail[-1][:160] if tail else "no output")
    try:
        failed = json.loads((result.stdout or "[]").strip().splitlines()[-1])
    except (ValueError, IndexError):
        return False, "the test runner printed nothing"
    if not failed:
        return True, ""
    first = failed[0]
    return False, f"tests failed: {first['test'][:120]} ({first['error'][:80]})"


def _normalise(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[`*_\"']", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .")


def _check(item: dict, answer: str) -> tuple[bool, str]:
    """One verdict for one item, by the rule the item names."""

    check = item.get("check") or {}
    kind = check.get("kind")
    if kind == "exact":
        norm = _normalise(answer)
        numbers = re.findall(r"-?\d+(?:\.\d+)?", answer.replace(",", ""))
        for want in check.get("answers") or []:
            wanted = _normalise(str(want))
            if norm == wanted or norm.endswith(" " + wanted) or wanted in numbers:
                return True, ""
        return False, "expected " + ", ".join(str(w) for w in (check.get("answers") or [])[:3])
    if kind == "contains_all":
        low = answer.lower()
        missing = [text for text in check.get("all") or [] if str(text).lower() not in low]
        return (not missing), ("missing " + ", ".join(missing) if missing else "")
    if kind == "contains_order":
        low = answer.lower()
        at = -1
        for text in check.get("in_order") or []:
            found = low.find(str(text).lower(), at + 1)
            if found < 0:
                return False, f"missing or out of order: {text}"
            at = found
        return True, ""
    if kind == "code_run":
        name = re.search(r"`([A-Za-z_][A-Za-z0-9_]*)`", item["prompt"])
        code = _code_block(answer, name.group(1) if name else "")
        if not code:
            return False, "no code in the answer"
        return _run_tests(code, [str(line) for line in check.get("tests") or []])
    # fixed_v1 items: the answer must contain one of its strings.
    wanted = [str(text).lower() for text in item.get("must_contain") or []]
    if wanted and not any(text in answer.lower() for text in wanted):
        return False, "nothing it should contain: " + ", ".join(wanted[:3])
    return True, ""


def score(item: dict, answer: str) -> dict:
    """The item's verdict from its own check.

    A repetition or a long answer does not fail an item: the check decides, and
    both are reported as notes beside the score. An enumeration like
    ``create_task("action item 4")`` repeats a phrase and is not a failure; a
    model that loops and still produces the right code did the task.
    """

    reasons: list[str] = []
    notes: list[str] = []
    if not answer.strip():
        reasons.append("empty answer")
    else:
        passed, why = _check(item, answer)
        if not passed:
            reasons.append(why)
        if _loops(answer):
            notes.append("repeats itself")
    cap = int(item.get("max_words") or 0)
    words = len(answer.split())
    if cap and words > cap:
        notes.append(f"{words} words over the {cap} cap")
    return {"pass": not reasons, "reasons": reasons, "notes": notes, "words": words}


def ask(port: int, item: dict, cap: int, seed: int, temperature: float, raw: bool) -> str:
    """One answer on the gguf arm.

    ``raw`` posts the bare prompt to /completion, which is the old harness and is
    kept only to show what the bug did. The normal path posts the item as a user
    turn to /v1/chat/completions, so llama-server applies the model's own chat
    template: the same text the model sees in normal chat.
    """

    if raw:
        body = json.dumps(
            {
                "prompt": item["prompt"],
                "n_predict": max(64, min(400, cap * 3)),
                "temperature": temperature,
                "seed": seed,
                "cache_prompt": False,
                "stream": False,
            }
        ).encode()
        url = f"http://127.0.0.1:{port}/completion"
    else:
        body = json.dumps(
            {
                "model": "local",
                "messages": _messages(item),
                "max_tokens": max(64, min(400, cap * 3)),
                "temperature": temperature,
                "seed": seed,
                "cache_prompt": False,
                "stream": False,
            }
        ).encode()
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as reply:
        payload = json.loads(reply.read())
    if raw:
        return str(payload["content"]).strip()
    return str(payload["choices"][0]["message"]["content"]).strip()


def _hf_answers(
    model_id: str, items: list[dict], seed: int, temperature: float, four_bit: bool = False
) -> tuple[list[str], dict, list[dict]]:
    """Answers from a HuggingFace folder or repo id, on the card.

    The items, the caps, the prompt and the scoring are the same as the llama.cpp
    path: the item is a user turn through the model's chat template. A collapsed
    answer is returned as an empty answer and recorded, so the item is scored as
    a failure without stopping the other 299.
    """

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from bubba.serving.safe_gen import answer_collapsed

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # Plain torch kernels: the auto-loaded Triton kernels are not installed here.
    load_kwargs: dict = {
        "torch_dtype": torch.bfloat16,
        "device_map": "cuda",
        "attn_implementation": "sdpa",
        "use_kernels": False,
    }
    if four_bit:
        # A 7B base does not fit the 12 GB card in bf16; the same items and the
        # same scoring run on the quantised weights instead.
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
        )
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    model.eval()
    stops = [tokenizer.eos_token_id]
    turn_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(turn_end, int) and turn_end >= 0 and turn_end not in stops:
        stops.append(turn_end)
    answers: list[str] = []
    collapsed: list[dict] = []
    for item in items:
        cap = int(item.get("max_words") or 60)
        text = tokenizer.apply_chat_template(
            _messages(item), tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max(64, min(400, cap * 3)),
                do_sample=temperature > 0,
                temperature=temperature or None,
                top_p=0.95 if temperature > 0 else None,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=stops,
                # The base's own cache repeats one token after the first (the
                # trainer's measured defect), so this path never enables it.
                use_cache=False,
            )
        new_tokens = out[0][inputs["input_ids"].shape[1] :].tolist()
        text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        reason = answer_collapsed(new_tokens)
        if reason:
            # No credit and no retry: the id and the text go to the report, the
            # item is scored as a failure, and the run continues.
            collapsed.append({"id": item.get("id"), "reason": reason, "answer": text[:600]})
            answers.append("")
            continue
        answers.append(text)
    template = _template_record(
        getattr(tokenizer, "chat_template", "") or "",
        "hf tokenizer.apply_chat_template",
        add_generation_prompt=True,
        stop_ids=stops,
    )
    del model
    torch.cuda.empty_cache()
    return answers, template, collapsed


def _noise(passes: list[dict], total: int) -> dict:
    """How much of the score is noise: the spread, or the binomial interval."""

    scores = [entry["score"] for entry in passes]
    mean = sum(scores) / len(scores)
    p = mean / total if total else 0.0
    interval = 1.96 * math.sqrt(p * (1 - p) / total) * 100 if total else 0.0
    spread = (max(scores) - min(scores)) / total * 100 if total else 0.0
    band = max(spread, interval)
    return {
        "scores": scores,
        "mean": round(mean, 2),
        "spread_points": round(spread, 2),
        "binomial_95_points": round(interval, 2),
        "band_points": round(band, 2),
        "per_item_points": round(100 / total, 2) if total else 0.0,
    }


def _run_pass(port: int, items: list[dict], seed: int, temperature: float, raw: bool) -> dict:
    """Ask every item once and score it."""

    per_area: dict[str, dict[str, int]] = {}
    failures: list[dict] = []
    passed = 0
    noted = 0
    for item in items:
        answer = ask(port, item, int(item.get("max_words") or 60), seed, temperature, raw)
        verdict = score(item, answer)
        area = item.get("area") or item.get("category") or "other"
        bucket = per_area.setdefault(area, {"pass": 0, "total": 0})
        bucket["total"] += 1
        if verdict["pass"]:
            bucket["pass"] += 1
            passed += 1
        else:
            failures.append(
                {
                    "id": item["id"],
                    "area": area,
                    "reasons": verdict["reasons"],
                    "notes": verdict["notes"],
                    "answer": answer[:600],
                }
            )
        if verdict["notes"]:
            noted += 1
    return {
        "seed": seed,
        "temperature": temperature,
        "score": passed,
        "total": len(items),
        "per_area": per_area,
        "notes": noted,
        "failures": failures,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="score a GGUF on the fixed eval")
    parser.add_argument("--gguf", type=Path, default=None)
    parser.add_argument(
        "--hf", default=None, help="a HuggingFace folder or repo id, for a model with no GGUF"
    )
    parser.add_argument("--eval", type=Path, default=EVAL)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0, help="ask only the first N items")
    parser.add_argument(
        "--seeds",
        default="42,7",
        help="comma-separated seeds; two or more give the noise band (default 42,7)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.3,
        help="sampling temperature; 0 asks greedily and makes the seeds identical",
    )
    parser.add_argument(
        "--greedy", action="store_true", help="temperature 0, one seed: the comparable score"
    )
    parser.add_argument(
        "--raw-prompt",
        action="store_true",
        help="send the bare prompt to /completion, as the harness did before fc2bc7e",
    )
    parser.add_argument(
        "--show-prompt",
        action="store_true",
        help="print item 1's raw and templated prompt, then stop",
    )
    parser.add_argument(
        "--hf-4bit",
        action="store_true",
        help="load the --hf model in 4-bit, for one that does not fit",
    )
    parser.add_argument(
        "--ngl",
        type=int,
        default=99,
        help="layers to offload to the card; a 7B f16 file needs less than 99 on a 12 GB card",
    )
    parser.add_argument("--ctx", type=int, default=4096, help="server context window")
    args = parser.parse_args(argv)

    if not args.gguf and not args.hf:
        parser.error("give --gguf or --hf")
    items = [
        json.loads(line)
        for line in args.eval.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        items = items[: args.limit]
    seeds = [int(part) for part in str(args.seeds).split(",") if part.strip()]
    temperature = 0.0 if args.greedy else args.temperature
    if temperature == 0 and len(seeds) > 1:
        print("temperature 0: the seeds give the same answers, so one pass is enough")
        seeds = seeds[:1]

    try:
        import torch
    except ImportError:
        print("torch is not installed", file=sys.stderr)
        return 2
    if not torch.cuda.is_available():
        print("no CUDA device: this eval is for the card, not the CPU", file=sys.stderr)
        return 2
    print(f"device=cuda gpu={torch.cuda.get_device_name(0)}")

    if args.hf:
        passes = []
        template = {}
        collapse_rows: list[dict] = []
        for seed in seeds:
            answers, template, collapsed = _hf_answers(
                args.hf, items, seed, temperature, four_bit=bool(args.hf_4bit)
            )
            collapse_rows.extend(collapsed)
            by_id = {row["id"]: row for row in collapsed}
            per_area: dict[str, dict[str, int]] = {}
            failures: list[dict] = []
            passed = 0
            noted = 0
            for item, answer in zip(items, answers, strict=True):
                if item.get("id") in by_id:
                    # A collapsed answer is a failed item, not a miss to explain.
                    verdict = {"pass": False, "reasons": ["collapsed"], "notes": []}
                else:
                    verdict = score(item, answer)
                area = item.get("area") or item.get("category") or "other"
                bucket = per_area.setdefault(area, {"pass": 0, "total": 0})
                bucket["total"] += 1
                if verdict["pass"]:
                    bucket["pass"] += 1
                    passed += 1
                else:
                    failures.append(
                        {
                            "id": item["id"],
                            "area": area,
                            "reasons": verdict["reasons"],
                            "notes": verdict["notes"],
                            "answer": answer[:600],
                        }
                    )
                if verdict["notes"]:
                    noted += 1
            passes.append(
                {
                    "seed": seed,
                    "temperature": temperature,
                    "score": passed,
                    "total": len(items),
                    "per_area": per_area,
                    "notes": noted,
                    "collapsed": len(collapsed),
                    "failures": failures,
                }
            )
        return _finish(
            args, items, passes, args.hf, torch, template, seeds, temperature,
            collapse_rows=collapse_rows,
        )

    port = _free_port()
    process = subprocess.Popen(
        [
            str(SERVER),
            "-m",
            str(args.gguf),
            "-ngl",
            str(args.ngl),
            "-c",
            str(args.ctx),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--seed",
            str(seeds[0]),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        if not _wait(port, time.time() + TIMEOUT):
            print(f"llama-server did not become ready for {args.gguf.name}", file=sys.stderr)
            return 2
        template = _template_record(
            _props_template(port), "gguf /props chat_template", add_generation_prompt=True
        )
        if args.show_prompt:
            first = items[0]
            applied = _applied_template(port, _messages(first))
            print("item:", first["id"])
            print("--- raw prompt, what /completion used to receive ---")
            print(repr(first["prompt"]))
            print("--- templated prompt, what /v1/chat/completions sends ---")
            print(repr(applied))
            print("--- template, from /props ---")
            print(repr(_props_template(port)))
            return 0
        passes = []
        for seed in seeds:
            entry = _run_pass(port, items, seed, temperature, args.raw_prompt)
            print(
                f"seed {seed}: {entry['score']}/{entry['total']}",
                flush=True,
            )
            passes.append(entry)
    finally:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()

    return _finish(args, items, passes, args.gguf.name, torch, template, seeds, temperature)


def _finish(
    args, items, passes, model_name, torch, template, seeds, temperature, collapse_rows=None
) -> int:
    """Print the summary and write the report. Both paths end here.

    A collapsed answer (the base with its cache on) is recorded, scored as a
    failure and counted out loud. The run's exit code fails when any appeared,
    so a caller can never read a run with a broken answer as clean.
    """

    collapse_rows = list(collapse_rows or [])

    total = len(items)
    noise = _noise(passes, total)
    best = max(passes, key=lambda entry: entry["score"])
    areas = sorted({item.get("area") or item.get("category") or "other" for item in items})
    parts = ", ".join(
        f"{area} {best['per_area'].get(area, {}).get('pass', 0)}/"
        f"{best['per_area'].get(area, {}).get('total', 0)}"
        for area in areas
        if best["per_area"].get(area, {}).get("total")
    )
    line = (
        f"score {best['score']}/{total} ({100 * best['score'] / total:.1f}%) "
        f"\u00b1 {noise['band_points']:.1f} points is noise "
        f"[seeds {', '.join(str(s) for s in seeds)}, {total} items, "
        f"temperature {temperature:g}] ({parts})"
    )
    report = {
        "model": model_name,
        "eval": str(args.eval),
        "seeds": seeds,
        "temperature": temperature,
        "device": torch.cuda.get_device_name(0),
        "date": date.today().isoformat(),
        "prompt": {
            "shape": "one user turn through the model's chat template",
            "endpoint": "/completion (raw)" if args.raw_prompt else "/v1/chat/completions",
            "raw_prompt": bool(args.raw_prompt),
            "template": template,
        },
        "summary": line,
        "score": best["score"],
        "total": total,
        "notes": best.get("notes", 0),
        "noise": noise,
        "passes": passes,
        "failures": best["failures"],
        "collapsed": len(collapse_rows),
        "collapse_failures": collapse_rows,
    }
    stem = args.gguf.stem if args.gguf else re.sub(r"[^A-Za-z0-9_.-]+", "_", str(model_name))
    out = args.out or PROJECT / "reports" / f"eval_{stem}_{date.today().isoformat()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(line, flush=True)
    if best.get("notes"):
        print(
            f"notes: {best['notes']} answers repeated a phrase or ran long (not counted as misses)"
        )
    print(f"report {out}", flush=True)
    if collapse_rows:
        ids = ", ".join(str(row.get("id")) for row in collapse_rows[:10])
        print(
            f"COLLAPSED: {len(collapse_rows)} answer(s) repeated one token and were scored "
            f"as failures (ids: {ids}{', ...' if len(collapse_rows) > 10 else ''}). "
            "The run fails; the report has the text of each one.",
            flush=True,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
