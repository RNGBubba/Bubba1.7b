"""Print the trainer's own preflight report for one planned run.

The site has the form values before it starts a run. This helper builds no
second estimator: it loads the tokenizer the trainer uses, hashes the base the
trainer hashes, and calls ``preflight.run_preflight``. The page shows the
returned ``plan_line`` or the refusal text word for word.

Usage:
    python trainer/preflight_report.py --config <run_dir>/config.json --run-dir <run_dir> --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from baseguard import hash_folder  # noqa: E402
from preflight import PreflightError, run_preflight  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    run_dir = Path(args.run_dir)
    model_path = Path(str(config.get("model_path") or "")).resolve()
    total_steps = int(config.get("max_steps") or 100)

    # Importing the tokenizer is the one heavy step. It is the same class and
    # folder the trainer loads; a folder without a tokenizer refuses here, not
    # after a run has started.
    from transformers import AutoTokenizer  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        report = run_preflight(
            config=config,
            run_dir=run_dir,
            base_hash=hash_folder(model_path),
            tokenizer=tokenizer,
            total_steps=total_steps,
            allow_unverified=config.get("allow_unverified") is True,
        )
    except PreflightError as exc:
        print(json.dumps({"ok": False, "reason": str(exc)}, ensure_ascii=False))
        return 2

    print(
        json.dumps(
            {
                "ok": True,
                "plan_line": report.get("plan_line"),
                "rate_note": report.get("rate_note"),
                "preflight": report,
            },
            ensure_ascii=False,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
