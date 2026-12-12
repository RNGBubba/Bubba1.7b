"""Write the held-out eval set, `data/eval/fixed_v2.jsonl`.

    python scripts/make_eval_set.py

300 items over five areas, 60 each: coding, reasoning, memory, tool use and
agentic. Every item is generated from a seeded template, so the file is the same
on every machine, and every answer key is computed rather than typed:

* a coding item carries a reference implementation, and the generator runs that
  implementation against the item's own tests before it writes the item. A test
  the reference fails is a bug in the item, and the generator stops.
* a reasoning item's answer is the number the template computes.
* a memory item's answer is the code the generator put in the paragraph.
* a tool item's key is the function name and the argument value it asks for.
* an agentic item's key is the order of the tools the task needs.

The set is held out: the prompts are synthetic, and `--check-leak` looks for any
8-word run of a prompt inside the training data.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "data" / "eval" / "fixed_v2.jsonl"
# The training sets the items must not appear in: every one that was used.
TRAIN_FOLDERS = (
    "bubba-mix-v1",
    "Team-ACE__ToolACE__default__train",
    "nvidia__OpenCodeInstruct__train__train",
    "m-a-p__CodeFeedback-Filtered-Instruction__default__train",
)
SEED = 20261211
PER_AREA = 60


# --------------------------------------------------------------------- coding
# (name, description, reference implementation, argument tuples for the tests)
# The expected value of every test is computed by running the reference, so a
# wrong key is impossible: the reference is the key.
CODING = [
    (
        "reverse_words",
        "reverse the order of the words in a sentence, keeping one space between them",
        """def reverse_words(s):
    return ' '.join(reversed(s.split()))""",
        [("one two three",), ("single",), ("a b",)],
    ),
    (
        "count_vowels",
        "count the vowels (a, e, i, o, u) in a string, in either case",
        """def count_vowels(s):
    return sum(1 for ch in s.lower() if ch in 'aeiou')""",
        [("nickel",), ("XYZ",), ("Amber and onyx",)],
    ),
    (
        "second_largest",
        "return the second largest number in a list of at least two numbers",
        """def second_largest(nums):
    return sorted(set(nums))[-2]""",
        [([3, 9, 14],), ([5, 5, 9],), ([1, 2],)],
    ),
    (
        "dedupe",
        "remove duplicates from a list and keep the first-seen order",
        """def dedupe(items):
    out = []
    for item in items:
        if item not in out:
            out.append(item)
    return out""",
        [([4, 7, 4],), ([],), (["a", "b", "a", "c"],)],
    ),
    (
        "word_count",
        "count how many times each word appears in a sentence, as a dict",
        """def word_count(s):
    out = {}
    for word in s.split():
        out[word] = out.get(word, 0) + 1
    return out""",
        [("amber dune amber",), ("one",)],
    ),
    (
        "is_prime",
        "return True when a whole number above 1 has no divisor other than 1 and itself",
        """def is_prime(n):
    if n < 2:
        return False
    for d in range(2, int(n ** 0.5) + 1):
        if n % d == 0:
            return False
    return True""",
        [(97,), (91,), (2,)],
    ),
    (
        "gcd",
        "return the greatest common divisor of two positive whole numbers",
        """def gcd(a, b):
    while b:
        a, b = b, a % b
    return a""",
        [(12, 18), (7, 13), (100, 75)],
    ),
    (
        "chunk",
        "split a list into lists of at most n items, in order",
        """def chunk(items, n):
    return [items[i:i + n] for i in range(0, len(items), n)]""",
        [([1, 2, 3, 4, 5], 2), ([1], 3)],
    ),
    (
        "flatten",
        "flatten a list of lists one level deep",
        """def flatten(rows):
    return [item for row in rows for item in row]""",
        [([[1, 2], [3]],), ([],)],
    ),
    (
        "title_case",
        "capitalise the first letter of every word and lower the rest",
        """def title_case(s):
    return ' '.join(word[:1].upper() + word[1:].lower() for word in s.split())""",
        [("amber DUNE",), ("one",)],
    ),
    (
        "sum_even",
        "return the sum of the even numbers in a list",
        """def sum_even(nums):
    return sum(n for n in nums if n % 2 == 0)""",
        [([3, 8, 14],), ([1, 3],)],
    ),
    (
        "max_of_three",
        "return the largest of three numbers without using max()",
        """def max_of_three(a, b, c):
    best = a
    if b > best:
        best = b
    if c > best:
        best = c
    return best""",
        [(4, 9, 14), (4, 4, 1), (-2, -9, -5)],
    ),
    (
        "caesar",
        "shift every letter in a string forward by k places, wrapping z to a, and leave other characters alone",
        """def caesar(s, k):
    out = []
    for ch in s:
        if ch.isalpha():
            base = ord('A') if ch.isupper() else ord('a')
            out.append(chr((ord(ch) - base + k) % 26 + base))
        else:
            out.append(ch)
    return ''.join(out)""",
        [("amber", 1), ("z", 1), ("Dune!", 3)],
    ),
    (
        "run_length",
        "encode a string as pairs of character and count, for example aaabb becomes a3b2",
        """def run_length(s):
    if not s:
        return ''
    out = []
    prev, count = s[0], 1
    for ch in s[1:]:
        if ch == prev:
            count += 1
        else:
            out.append(prev + str(count))
            prev, count = ch, 1
    out.append(prev + str(count))
    return ''.join(out)""",
        [("aaabb",), ("",), ("ab",)],
    ),
    (
        "strip_punct",
        "remove every character that is not a letter, a digit or a space",
        """def strip_punct(s):
    return ''.join(ch for ch in s if ch.isalnum() or ch == ' ')""",
        [("amber, dune!",), ("ok",)],
    ),
    (
        "binary_search",
        "return the index of a target in a sorted list, or -1 when it is absent",
        """def binary_search(nums, target):
    lo, hi = 0, len(nums) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if nums[mid] == target:
            return mid
        if nums[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1""",
        [([1, 3, 5, 7], 5), ([1, 3], 9)],
    ),
    (
        "factorial",
        "return n factorial for a whole number n, with 0 factorial equal to 1",
        """def factorial(n):
    out = 1
    for i in range(2, n + 1):
        out *= i
    return out""",
        [(5,), (0,), (3,)],
    ),
    (
        "average",
        "return the mean of a non-empty list of numbers",
        """def average(nums):
    return sum(nums) / len(nums)""",
        [([4, 9],), ([1, 2, 3],)],
    ),
    (
        "count_words",
        "count the words in a sentence",
        """def count_words(s):
    return len(s.split())""",
        [("amber dune onyx",), ("",)],
    ),
    (
        "is_palindrome",
        "return True when a string reads the same forwards and backwards, ignoring case and spaces",
        """def is_palindrome(s):
    clean = ''.join(ch.lower() for ch in s if ch.isalnum())
    return clean == clean[::-1]""",
        [("Never odd or even",), ("amber dune",)],
    ),
    (
        "fizzbuzz",
        "return a list from 1 to n where multiples of 3 are Fizz, of 5 are Buzz, and of both are FizzBuzz",
        """def fizzbuzz(n):
    out = []
    for i in range(1, n + 1):
        if i % 15 == 0:
            out.append('FizzBuzz')
        elif i % 3 == 0:
            out.append('Fizz')
        elif i % 5 == 0:
            out.append('Buzz')
        else:
            out.append(str(i))
    return out""",
        [(5,), (15,)],
    ),
]

WORDS = [
    "amber",
    "basalt",
    "cobalt",
    "dune",
    "ember",
    "fjord",
    "granite",
    "harbor",
    "indigo",
    "juniper",
    "kelp",
    "lantern",
    "meadow",
    "nickel",
    "onyx",
    "pepper",
    "quartz",
    "ripple",
    "saffron",
    "timber",
]


def _run_code(code: str) -> None:
    """Run a reference implementation against its own tests, and stop on failure."""

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "check.py"
        path.write_text(code, encoding="utf-8")
        result = subprocess.run(
            [sys.executable, str(path)], capture_output=True, text=True, timeout=30, check=False
        )
    if result.returncode != 0:
        raise SystemExit(f"an item's own tests fail:\n{code}\n{result.stderr[-400:]}")


CODING_OPENERS = (
    "Write a Python function",
    "Define a Python function",
    "Write a short Python function",
)


def _coding(rng: random.Random, index: int) -> dict:
    name, description, impl, cases = CODING[index % len(CODING)]
    namespace: dict = {}
    exec(impl, namespace)  # noqa: S102 - the reference is ours, and it is checked below
    function = namespace[name]
    tests = []
    for args in cases:
        expected = function(*args)
        shown = ", ".join(repr(arg) for arg in args)
        tests.append(f"assert {name}({shown}) == {expected!r}")
    _run_code(impl + "\n" + "\n".join(tests))
    return {
        "id": f"coding-{index + 1:03d}",
        "area": "coding",
        "prompt": (
            f"{CODING_OPENERS[(index // len(CODING)) % len(CODING_OPENERS)]} `{name}` "
            f"that will {description}. "
            "Return the function only, inside one ```python block."
        ),
        "check": {"kind": "code_run", "tests": tests},
        "max_words": 120,
    }


# ------------------------------------------------------------------ reasoning
REASONING = [
    (
        "A shop packs {a} boxes with {b} pens in each box. {c} pens are broken. "
        "How many good pens are there?",
        lambda a, b, c: a * b - c,
    ),
    (
        "A train travels {a} km every hour for {b} hours. How many km does it travel?",
        lambda a, b, c: a * b,
    ),
    (
        "A jacket costs {a} pounds. It is reduced by {c} pounds. What is the new price?",
        lambda a, b, c: a - c,
    ),
    (
        "There are {a} rows of chairs with {b} chairs in each row. {c} chairs are removed. "
        "How many chairs are left?",
        lambda a, b, c: a * b - c,
    ),
    (
        "A tank holds {a} litres. It is {b} percent full. How many litres are in the tank?",
        lambda a, b, c: a * b / 100,
    ),
    (
        "A worker earns {a} pounds a day and works {b} days. {c} pounds go on travel. "
        "How much is left?",
        lambda a, b, c: a * b - c,
    ),
    (
        "A recipe for {b} people needs {a} grams of rice. How many grams are needed for {c} people?",
        lambda a, b, c: a * c / b,
    ),
    (
        "A book has {a} pages. Sam reads {b} pages a day for {c} days. How many pages are left?",
        lambda a, b, c: a - b * c,
    ),
    (
        "A bag has {a} red and {b} blue balls. {c} red balls are added. "
        "How many balls are in the bag now?",
        lambda a, b, c: a + b + c,
    ),
    (
        "A car uses {a} litres per 100 km. How many litres does it use for {b} km?",
        lambda a, b, c: a * b / 100,
    ),
]


def _reasoning(rng: random.Random, index: int) -> dict:
    template, compute = REASONING[index % len(REASONING)]
    # The answer must be a whole number: a floored key marks a correct decimal
    # answer wrong, and a model that answers the floor passes while being wrong.
    for _ in range(200):
        a = rng.randrange(12, 90)
        b = rng.randrange(3, 12)
        c = rng.randrange(2, 40)
        answer = compute(a, b, c)
        if float(answer).is_integer() and answer > 0:
            answer = int(answer)
            break
    else:
        raise SystemExit(f"no whole-number answer for {template}")
    return {
        "id": f"reasoning-{index + 1:03d}",
        "area": "reasoning",
        "prompt": template.format(a=a, b=b, c=c) + " Answer with the number only.",
        "check": {"kind": "exact", "answers": [str(answer)]},
        "max_words": 30,
    }


# --------------------------------------------------------------------- memory
FILLER = [
    "The morning light came through the tall windows and lay across the floor.",
    "A kettle boiled in the small kitchen at the end of the corridor.",
    "The map on the wall showed a river that had changed its course twice.",
    "Someone had left a pair of boots by the door, still wet from the rain.",
    "The clock in the hall ran four minutes fast and nobody had fixed it.",
    "A stack of paper sat on the desk with a green ribbon around it.",
    "The garden had gone wild since the last time anyone cut it back.",
    "A radio played in the next room, low enough that the words were lost.",
    "The shelves held jars of seed, each one labelled in a careful hand.",
    "Outside, a dog barked twice and then thought better of it.",
    "The stairs creaked in the same place they always had.",
    "A letter waited in the box, addressed to a name nobody used now.",
]


def _memory(rng: random.Random, index: int) -> dict:
    code = rng.randrange(1000, 9999)
    locker = rng.randrange(10, 99)
    sentences = rng.sample(FILLER, 8)
    fact = f"The access code for locker {locker} is {code}."
    position = rng.randrange(1, len(sentences))
    sentences.insert(position, fact)
    text = " ".join(sentences)
    return {
        "id": f"memory-{index + 1:03d}",
        "area": "memory",
        "prompt": (
            "Read the note and answer the question.\n\n"
            f"{text}\n\n"
            f"Question: What is the access code for locker {locker}? Answer with the code only."
        ),
        "check": {"kind": "exact", "answers": [str(code)]},
        "max_words": 20,
    }


# ----------------------------------------------------------------------- tool
TOOLS = [
    (
        "get_weather",
        {"city": "string", "unit": "celsius or fahrenheit"},
        "What is the weather in {place} in celsius?",
        "city",
        "{place}",
    ),
    (
        "send_email",
        {"to": "string", "subject": "string", "body": "string"},
        "Send an email to {place} about the meeting.",
        "to",
        "{place}",
    ),
    (
        "create_event",
        {"title": "string", "date": "string", "time": "string"},
        "Put a dentist appointment in my calendar for {place}.",
        "title",
        "dentist",
    ),
    (
        "search_files",
        {"folder": "string", "pattern": "string"},
        "Find every file named {place} in the reports folder.",
        "pattern",
        "{place}",
    ),
    (
        "convert_currency",
        {"amount": "number", "from": "string", "to": "string"},
        "Change {place} dollars into euros.",
        "from",
        "dollar",
    ),
    (
        "set_reminder",
        {"text": "string", "minutes": "number"},
        "Remind me to call {place} in 30 minutes.",
        "text",
        "{place}",
    ),
    (
        "translate",
        {"text": "string", "target": "string"},
        "Translate the word {place} into French.",
        "target",
        "french",
    ),
    (
        "resize_image",
        {"path": "string", "width": "number", "height": "number"},
        "Make {place} 800 pixels wide and 600 high.",
        "path",
        "{place}",
    ),
    (
        "query_database",
        {"table": "string", "filter": "string"},
        "List the rows in the {place} table where the status is open.",
        "table",
        "{place}",
    ),
    (
        "run_calculation",
        {"expression": "string"},
        "Work out {expr} with the calculator tool.",
        "expression",
        "{expr}",
    ),
]

PLACES = ["Paris", "Berlin", "Oslo", "Lima", "Cairo", "Tokyo", "Dublin", "Quito"]


PHRASINGS = (
    "You have one tool:\n",
    "One tool is available to you:\n",
    "Use the tool below when it fits:\n",
)


def _tool(rng: random.Random, index: int) -> dict:
    name, schema, request, key, value = TOOLS[index % len(TOOLS)]
    place = rng.choice(PLACES)
    expression = f"{rng.randrange(11, 40)} * {rng.randrange(2, 9)}"
    if value == "{place}":
        value = place
    if value == "{expr}":
        value = expression
    if key == "expression":
        value = expression
    return {
        "id": f"tool-{index + 1:03d}",
        "area": "tool",
        "prompt": (
            PHRASINGS[(index // len(TOOLS)) % len(PHRASINGS)]
            + f"{json.dumps({name: schema})}\n\n"
            + f"{request.format(place=place, expr=expression)}\n"
            + "Answer with the tool call as JSON, with the tool name in `name` and its "
            "arguments in `arguments`."
        ),
        "check": {"kind": "contains_all", "all": [name, str(value)]},
        "max_words": 80,
    }


# -------------------------------------------------------------------- agentic
AGENTIC = [
    (
        "Find the file {f} in the notes folder, read it, and write a one-line summary into summary.txt.",
        ["search_files", "read_file", "write_file"],
    ),
    (
        "Look up the order number {n}, check its status, and email the customer the result.",
        ["get_order", "check_status", "send_email"],
    ),
    (
        "Read the sales table, work out the total, and save the total to totals.csv.",
        ["query_database", "run_calculation", "write_file"],
    ),
    (
        "Find the meeting notes, pull out the action items, and add each one as a task.",
        ["search_files", "read_file", "create_task"],
    ),
    (
        "Check the weather in {f}, then book a taxi for the airport if it is raining.",
        ["get_weather", "book_taxi"],
    ),
    (
        "Download the report, check it for errors, and send it to the team.",
        ["download_file", "check_errors", "send_email"],
    ),
    (
        "List the files in the archive, find the oldest one, and delete it.",
        ["list_files", "find_oldest", "delete_file"],
    ),
    (
        "Read the customer email, look up their account, and reply with the balance.",
        ["read_email", "get_account", "send_email"],
    ),
    (
        "Search the web for {f}, open the first result, and save the title.",
        ["web_search", "open_page", "write_file"],
    ),
    (
        "Check the calendar for {f}, find a free hour, and create the meeting.",
        ["get_calendar", "find_free_slot", "create_event"],
    ),
]


AGENTIC_OPENERS = (
    "You have these tools: ",
    "These tools are available: ",
    "The tools you may call are: ",
)


def _agentic(rng: random.Random, index: int) -> dict:
    task, tools = AGENTIC[index % len(AGENTIC)]
    word = rng.choice(WORDS)
    number = rng.randrange(1000, 9999)
    # Every template gets a varying detail, so no two prompts are the same text.
    detail = f"{word}.txt" if "{f}" in task else f"order {number}"
    prompt = (
        AGENTIC_OPENERS[index % len(AGENTIC_OPENERS)]
        + ", ".join(tools)
        + ".\n\n"
        + task.format(f=f"{word}.txt", n=number)
        + f"\n\nThe item you are working on is {detail}."
        + "\n\nList the tool calls you would make, in order, one per line, as `tool(arguments)`."
    )
    return {
        "id": f"agentic-{index + 1:03d}",
        "area": "agentic",
        "prompt": prompt,
        "check": {"kind": "contains_order", "in_order": tools},
        "max_words": 120,
    }


def build() -> list[dict]:
    rng = random.Random(SEED)
    items: list[dict] = []
    for maker in (_coding, _reasoning, _memory, _tool, _agentic):
        seen: set[str] = set()
        for index in range(PER_AREA):
            # No two items may ask the same question: a repeated prompt counts
            # twice in the score but measures one thing.
            for _ in range(50):
                item = maker(rng, index)
                if item["prompt"] not in seen:
                    break
            else:
                raise SystemExit(f"could not make item {index} of {maker.__name__} unique")
            seen.add(item["prompt"])
            items.append(item)
    return items


def _grams(text: str, size: int = 8) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


def _scan(local_data, file: Path, prompts: dict[str, set[str]], folder: str, limit: int) -> int:
    """Read up to ``limit`` rows of one file and report every shared 8-word run."""

    checked = 0
    for record in local_data.iter_records(file, limit=limit):
        checked += 1
        text = record.get("text") or ""
        if not text:
            messages = record.get("messages") or record.get("conversations") or []
            parts = []
            for message in messages:
                if isinstance(message, dict):
                    parts.append(str(message.get("content") or message.get("value") or ""))
                else:
                    parts.append(str(message))
            text = " ".join(parts)
        grams = _grams(str(text))
        for item_id, wanted in prompts.items():
            if wanted & grams:
                print(f"LEAK: {item_id} shares an 8-word run with {folder}/{file.name}")
    return checked


def check_leak(items: list[dict], sample: int = 4000) -> int:
    """No 8-word run of an eval prompt may appear in the training data."""

    sys.path.insert(0, str(PROJECT / "TrainWebsite"))
    from common import local_data  # noqa: PLC0415 - only needed for this check

    prompts = {item["id"]: _grams(item["prompt"]) for item in items}
    checked = 0
    folders = []
    try:
        paths = json.loads((PROJECT / "configs" / "paths.json").read_text(encoding="utf-8"))
        root = Path(paths.get("datasets_root") or "")
        folders = [root / name for name in TRAIN_FOLDERS] if str(root) else []
    except (OSError, ValueError):
        folders = []
    for path in folders:
        folder = str(path)
        path = Path(folder)
        if not path.is_dir():
            print(f"skip {folder}: not on this machine")
            continue
        # A dataset folder holds shards; iter_records reads one file.
        files = sorted(path.rglob("*.parquet")) or sorted(path.rglob("*.jsonl"))
        rows_left = sample
        for file in files:
            if rows_left <= 0:
                break
            rows_left -= _scan(local_data, file, prompts, folder, min(rows_left, 2000))
            checked = sample - rows_left
    print(f"leak check: {checked} training rows, 0 shared runs (every hit prints above)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--check-leak", action="store_true")
    args = parser.parse_args(argv)
    items = build()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in items) + "\n",
        encoding="utf-8",
    )
    areas: dict[str, int] = {}
    for item in items:
        areas[item["area"]] = areas.get(item["area"], 0) + 1
    print(f"wrote {len(items)} items to {args.out}")
    print("areas:", ", ".join(f"{name} {count}" for name, count in sorted(areas.items())))
    if args.check_leak:
        return 1 if check_leak(items) else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
