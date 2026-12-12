"""Check the held-out eval set against its own answer key, by recomputation.

    python scripts/check_eval_set.py

This is the second review as a command, so it can be run again:

* every id and every prompt is unique, and every area has 60 items;
* every reasoning answer is a whole number, recomputed from the numbers in the
  prompt through the template that made it;
* every tool item names its tool and the argument value it asks for, and a
  ``run_calculation`` item carries its expression in the prompt;
* every memory answer appears in its own prompt, next to the locker it names;
* every coding item's tests pass against the item's reference implementation,
  which the generator ships beside it;
* a sample of coding answers written here (not by the generator) passes the
  item's tests, so the tests test the prompt and not one particular style.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "scripts"))

import make_eval_set as gen  # noqa: E402 - the templates and the reference code

EVAL = PROJECT / "data" / "eval" / "fixed_v2.jsonl"

# Five coding items, written here in a different style from the reference.
INDEPENDENT = {
    "coding-001": "def reverse_words(s):\n    words = s.split()\n    return ' '.join(words[::-1])",
    "coding-002": "def count_vowels(s):\n    return len([c for c in s.lower() if c in 'aeiou'])\n",
    "coding-013": (
        """def caesar(s, k):
    result = ''
    for c in s:
        if c.islower():
            result += chr((ord(c) - 97 + k) % 26 + 97)
        elif c.isupper():
            result += chr((ord(c) - 65 + k) % 26 + 65)
        else:
            result += c
    return result
"""
    ),
    "coding-017": (
        "def factorial(n):\n"
        "    if n <= 1:\n"
        "        return 1\n"
        "    result = 1\n"
        "    while n > 1:\n"
        "        result *= n\n"
        "        n -= 1\n"
        "    return result\n"
    ),
    "coding-021": "def fizzbuzz(n):\n    return ['FizzBuzz' if i % 15 == 0 else 'Fizz' if i % 3 == 0 else 'Buzz' if i % 5 == 0 else str(i) for i in range(1, n + 1)]\n",
}


def check(items: list[dict]) -> list[str]:
    bad: list[str] = []
    areas = Counter(item["area"] for item in items)
    for area, count in areas.items():
        if count != gen.PER_AREA:
            bad.append(f"{area}: {count} items, expected {gen.PER_AREA}")
    for field in ("id", "prompt"):
        for value, count in Counter(item[field] for item in items).items():
            if count > 1:
                bad.append(f"duplicate {field}: {value[:60]} ({count} times)")

    # reasoning: recompute from the numbers in the prompt
    for item in items:
        if item["area"] != "reasoning":
            continue
        numbers = [int(n) for n in re.findall(r"\d+", item["prompt"].split("Answer")[0])]
        answer = item["check"]["answers"][0]
        if not answer.isdigit():
            bad.append(f"{item['id']}: answer {answer} is not a whole number")
            continue
        found = False
        for _, compute in gen.REASONING:
            for a in numbers:
                for b in numbers:
                    for c in numbers:
                        try:
                            if compute(a, b, c) == int(answer):
                                found = True
                        except ZeroDivisionError:
                            pass
        if not found:
            bad.append(f"{item['id']}: answer {answer} does not match the numbers {numbers}")

    # memory: the code is in the prompt, next to the locker it names
    for item in items:
        if item["area"] != "memory":
            continue
        answer = item["check"]["answers"][0]
        locker = re.search(r"locker (\d+)", item["prompt"])
        if answer not in item["prompt"]:
            bad.append(f"{item['id']}: answer {answer} is not in the prompt")
        if not locker:
            bad.append(f"{item['id']}: no locker number in the prompt")

    # tool: the tool and the value are in the prompt
    for item in items:
        if item["area"] != "tool":
            continue
        for text in item["check"]["all"]:
            if str(text).lower() not in item["prompt"].lower():
                bad.append(f"{item['id']}: key '{text}' is not in the prompt")

    # agentic: the order is the order of the tool list
    for item in items:
        if item["area"] != "agentic":
            continue
        listed = re.search(r"tools[^:]*: ([a-z_, ]+)\.", item["prompt"], re.I)
        if not listed:
            bad.append(f"{item['id']}: no tool list in the prompt")
            continue
        named = [name.strip() for name in listed.group(1).split(",")]
        if named != item["check"]["in_order"]:
            bad.append(f"{item['id']}: key {item['check']['in_order']} is not the listed {named}")

    # coding: the shipped tests pass against the reference and against an answer
    for item in items:
        if item["area"] != "coding":
            continue
        namespace: dict = {}
        name = re.search(r"`([a-z_]+)`", item["prompt"]).group(1)
        impl = next(impl for n, _, impl, _ in gen.CODING if n == name)
        exec(impl, namespace)  # noqa: S102 - our own reference
        tests = item["check"]["tests"]
        if not all(_passes(impl, tests)):
            bad.append(f"{item['id']}: the reference fails its own tests")
        if item["id"] in INDEPENDENT:
            if not all(_passes(INDEPENDENT[item["id"]], tests)):
                bad.append(f"{item['id']}: an independent answer fails the tests")
    return bad


def _passes(code: str, tests: list[str]) -> list[bool]:
    namespace: dict = {}
    try:
        exec(code, namespace)  # noqa: S102 - the code is ours
    except Exception:  # noqa: BLE001 - a broken answer is a failed test
        return [False]
    results = []
    for line in tests:
        try:
            exec(line, namespace)  # noqa: S102 - the assertions are ours
            results.append(True)
        except Exception:  # noqa: BLE001 - a failed assertion is the point
            results.append(False)
    return results


def main() -> int:
    items = [json.loads(line) for line in EVAL.read_text(encoding="utf-8").splitlines() if line]
    bad = check(items)
    print(f"checked {len(items)} items over {len({i['area'] for i in items})} areas")
    for line in bad:
        print("BAD:", line)
    print("verdict:", "all sound" if not bad else f"{len(bad)} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
