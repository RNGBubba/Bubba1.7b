"""Run the memory-side BGE readiness call and save its proof."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bubba.cognition.memory.readiness import check_readiness  # noqa: E402

OUT = ROOT / "data" / "eval" / "memory" / "readiness_proof.json"


def main() -> int:
    result = check_readiness()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"wrote {OUT}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
