"""Run the S0 memory retrieval evaluation.

    python scripts/eval_memory.py --validate
    python scripts/eval_memory.py --run
    python scripts/eval_memory.py --run --out data/eval/memory/results_s0.json
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bubba.evaluation.memory_eval import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
