"""Score a model on the fixed eval, and say how much of the score is noise.

    python scripts/run_eval.py --gguf <the GGUF we ship>
    python scripts/run_eval.py --hf <a HuggingFace folder or repo id>

The eval is ``data/eval/fixed_v2.jsonl``: 300 held-out items over five areas,
each with a prompt, a check and a word cap. ``fixed_v1.jsonl`` still runs, so an
old score can be compared with a new one on the same items.

Two transports, one set of items, one scorer, one report shape:

* ``--gguf`` starts the shipped path: ``LlamaCppApp`` from
  ``bubba/serving/llamacpp.py`` and the config in ``configs/serving-llamacpp.json``.
  The questions reach the model through llama-server's own chat template.
* ``--hf`` loads the Python engine on the card with ``transformers``.

``--base-url`` points either transport at an already-running proxy; the tests
use it with a fake server, so the scoring, the collapse record and the exit
code need no card. ``--raw-prompt`` sends the bare text to ``/completion``
instead, which is what the harness did before commit fc2bc7e, and exists only to
show the difference. ``--show-prompt`` prints both forms for the first item.

Two seeds are asked, and the report gives the score of each, the spread between
them, and the noise band: the larger of the spread and the 95% interval of a
binomial count at this set size. A move smaller than the band is not a move.

This is measurement only: it starts one model, asks, scores, and writes
``reports/eval_<model>_<date>.json``. A collapsed answer is a failed item in the
report and makes the exit code 1; the other items still run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import replace
from datetime import date
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
# ``python scripts/run_eval.py`` puts scripts/ on the path, not the project;
# the answer check below is imported from the project's serving package.
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from bubba.serving.llamacpp import (
    DEFAULT_CONFIG,
    LlamaCppApp,
    LlamaCppConfig,
    wait_for_proxy,
)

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


def _props_template(base_url: str) -> str:
    """The chat template llama-server applies, from its own /props answer."""

    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/props", timeout=10) as reply:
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


def _applied_template(base_url: str, messages: list[dict[str, str]]) -> str:
    """The exact text llama-server builds for these messages, from /apply-template."""

    body = json.dumps({"messages": messages}).encode()
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/apply-template",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as reply:
            payload = json.loads(reply.read())
    except (urllib.error.URLError, OSError, json.JSONDecodeError):
        return ""
    return str(payload.get("prompt") or "")


def _device_name() -> str:
    """The card's name, without importing torch: the GGUF path has no torch."""

    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return names[0] if names else "unknown"


_CHAR_REPEAT = re.compile(r"(\S)\1{15,}")
_WORD_REPEAT = re.compile(r"\b(\w+)(?:\s+\1\b){7,}", re.IGNORECASE)


def _collapse_text(answer: str) -> str | None:
    """Why a proxy answer is one repeated token, or ``None``.

    The Python path has the generated token ids and uses the trainer's rule.
    The chat reply has text only, so this is the same defect seen in text: one
    character 16 or more times **that ends the answer**, one word eight or more
    times in a row (the base's measured answer was `` Paris####...``), or the
    same five-word run four or more times anywhere. A long punctuation run
    inside a code answer, such as ``print('-' * 40)``, has text after it and is
    not a collapse.
    """

    text = answer.rstrip()
    match = _CHAR_REPEAT.search(text)
    if match is not None and match.end() == len(text):
        return "one character repeated 16 or more times at the end"
    if _WORD_REPEAT.search(text):
        return "one word repeated eight or more times in a row"
    words = re.findall(r"[A-Za-z0-9']+", text.lower())
    if len(words) >= 20:
        phrases = Counter(
            " ".join(words[index : index + 5]) for index in range(len(words) - 4)
        )
        if any(count >= 4 for count in phrases.values()):
            return "one five-word phrase repeated four or more times"
    return None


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


def ask(base_url: str, item: dict, cap: int, seed: int, temperature: float, raw: bool) -> str:
    """One answer from the proxy at ``base_url``.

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
        url = f"{base_url.rstrip('/')}/completion"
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
        url = f"{base_url.rstrip('/')}/v1/chat/completions"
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


def _score_answers(
    items: list[dict], answers: list[str], collapse_rows: list[dict]
) -> dict:
    """Score one answer per item. The only scoring loop; both transports use it."""

    collapsed_ids = {row["id"] for row in collapse_rows}
    per_area: dict[str, dict[str, int]] = {}
    failures: list[dict] = []
    passed = 0
    noted = 0
    for item, answer in zip(items, answers, strict=True):
        if item.get("id") in collapsed_ids:
            # A collapsed answer is a failed item, not a miss to explain. The
            # text is in collapse_failures; here it is scored like any failure.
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
    return {
        "score": passed,
        "total": len(items),
        "per_area": per_area,
        "notes": noted,
        "collapsed": len(collapse_rows),
        "failures": failures,
    }


def _run_pass(
    base_url: str, items: list[dict], seed: int, temperature: float, raw: bool
) -> tuple[dict, list[dict]]:
    """Ask every item once; return the pass and its collapse rows."""

    answers: list[str] = []
    collapse_rows: list[dict] = []
    for item in items:
        answer = ask(base_url, item, int(item.get("max_words") or 60), seed, temperature, raw)
        reason = _collapse_text(answer)
        if reason:
            collapse_rows.append(
                {"id": item.get("id"), "reason": reason, "answer": answer[:600]}
            )
            answers.append("")
            continue
        answers.append(answer)
    entry = {
        "seed": seed,
        "temperature": temperature,
        **_score_answers(items, answers, collapse_rows),
    }
    return entry, collapse_rows


def _run_proxy(
    base_url: str, items: list[dict], seeds: list[int], temperature: float, raw: bool
) -> tuple[list[dict], list[dict]]:
    """Every seed on a running proxy; the one loop both proxy paths use."""

    passes: list[dict] = []
    collapse_rows: list[dict] = []
    for seed in seeds:
        entry, collapsed = _run_pass(base_url, items, seed, temperature, raw)
        collapse_rows.extend(collapsed)
        print(f"seed {seed}: {entry['score']}/{entry['total']}", flush=True)
        passes.append(entry)
    return passes, collapse_rows


def _print_prompt(base_url: str, first: dict) -> None:
    """Print both prompt forms and the template for one item."""

    applied = _applied_template(base_url, _messages(first))
    print("item:", first["id"])
    print("--- raw prompt, what /completion used to receive ---")
    print(repr(first["prompt"]))
    print("--- templated prompt, what /v1/chat/completions sends ---")
    print(repr(applied))
    print("--- template, from /props ---")
    print(repr(_props_template(base_url)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="score a GGUF on the fixed eval")
    parser.add_argument("--gguf", type=Path, default=None)
    parser.add_argument(
        "--hf", default=None, help="the Python engine: a HuggingFace folder or repo id"
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="an already-running llama.cpp proxy; the fake-server tests use this",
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
        default=None,
        help="override the config's GPU layers; a 7B f16 file needs fewer than 999",
    )
    parser.add_argument("--ctx", type=int, default=4096, help="server context window")
    args = parser.parse_args(argv)

    if not args.gguf and not args.hf and not args.base_url:
        parser.error("give --gguf, --hf or --base-url")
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

    started = time.time()

    if args.base_url:
        base_url = args.base_url.rstrip("/")
        template = _template_record(
            _props_template(base_url),
            "llama.cpp proxy /props chat_template",
            add_generation_prompt=True,
        )
        if args.show_prompt:
            _print_prompt(base_url, items[0])
            return 0
        passes, collapse_rows = _run_proxy(
            base_url, items, seeds, temperature, args.raw_prompt
        )
        return _finish(
            args,
            items,
            passes,
            "llama.cpp proxy",
            _device_name(),
            template,
            seeds,
            temperature,
            collapse_rows=collapse_rows,
            wall_s=time.time() - started,
        )

    if args.hf:
        try:
            import torch
        except ImportError:
            print("torch is not installed", file=sys.stderr)
            return 2
        if not torch.cuda.is_available():
            print("no CUDA device: the Python engine needs the card", file=sys.stderr)
            return 2
        device_name = torch.cuda.get_device_name(0)
        print(f"device=cuda gpu={device_name}")
        passes = []
        template = {}
        collapse_rows: list[dict] = []
        for seed in seeds:
            answers, template, collapsed = _hf_answers(
                args.hf, items, seed, temperature, four_bit=bool(args.hf_4bit)
            )
            collapse_rows.extend(collapsed)
            entry = {
                "seed": seed,
                "temperature": temperature,
                **_score_answers(items, answers, collapsed),
            }
            print(f"seed {seed}: {entry['score']}/{entry['total']}", flush=True)
            passes.append(entry)
        return _finish(
            args,
            items,
            passes,
            args.hf,
            device_name,
            template,
            seeds,
            temperature,
            collapse_rows=collapse_rows,
            wall_s=time.time() - started,
        )

    print(f"device={_device_name()}")
    config = LlamaCppConfig.load(DEFAULT_CONFIG, gguf=args.gguf)
    if args.ngl is not None:
        config = replace(config, n_gpu_layers=args.ngl)
    # This harness scores the model, not the memory. The memory path has its
    # own real tests; a live memory block would change the 300-item number.
    config = replace(config, memory_root=None)
    app = LlamaCppApp(config, args.ctx, port=0)
    thread: threading.Thread | None = None
    try:
        app.start()
        thread = threading.Thread(target=app.serve_forever, daemon=True)
        thread.start()
        wait_for_proxy(app.base_url, timeout=TIMEOUT)
        base_url = app.base_url
        template = _template_record(
            _props_template(base_url), "gguf /props chat_template", add_generation_prompt=True
        )
        if args.show_prompt:
            _print_prompt(base_url, items[0])
            return 0
        passes, collapse_rows = _run_proxy(
            base_url, items, seeds, temperature, args.raw_prompt
        )
    finally:
        app.stop()
        if thread is not None:
            thread.join(timeout=30)

    return _finish(
        args,
        items,
        passes,
        args.gguf.name,
        _device_name(),
        template,
        seeds,
        temperature,
        collapse_rows=collapse_rows,
        wall_s=time.time() - started,
    )


def _finish(
    args,
    items,
    passes,
    model_name,
    device_name,
    template,
    seeds,
    temperature,
    collapse_rows=None,
    wall_s: float = 0.0,
) -> int:
    """Print the summary and write the report. Every transport ends here.

    A collapsed answer (the base with its cache on) is recorded, scored as a
    failure and counted out loud. The run's exit code fails when any appeared,
    so a caller can never read a run with a broken answer as clean.
    """

    collapse_rows = list(collapse_rows or [])

    total = len(items)
    per_item_s = wall_s / (total * len(passes)) if total and passes else 0.0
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
        "device": device_name,
        "date": date.today().isoformat(),
        "wall_s": round(wall_s, 2),
        "per_item_s": round(per_item_s, 3),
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
    print(f"wall {wall_s:.1f}s, {per_item_s:.2f}s per item", flush=True)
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
