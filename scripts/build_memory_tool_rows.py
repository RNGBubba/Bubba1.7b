#!/usr/bin/env python3
"""Build the memory-as-a-tool training rows for the shipped LFM3 template.

Every row comes from this script and the seed: the facts, the records, the tool
results, the questions and the answers. The tool schemas and the result formats
come from the code, and the chat text is rendered by the model's own template,
not written by hand.

    python scripts/build_memory_tool_rows.py
    python scripts/build_memory_tool_rows.py --check

``--check`` builds the same seed into a temp folder and compares the hashes, so
"same seed, same file" is proved, not claimed. The build is CPU only: it reads
the template and the tokenizer from the paths in ``configs/``, writes under
``datasets_root`` and never touches ``C:``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import _bootstrap  # noqa: E402

ROOT = _bootstrap.ROOT

from bubba.serving.memory import MemoryRecord, safe_text  # noqa: E402
from bubba.serving.tool_loop import (  # noqa: E402
    MEMORY_TOOL_SYSTEM,
    READ_SPEC,
    SEARCH_MEMORY_SPEC,
    ToolBox,
)
from scripts.measure_reasoning_memory import READ_RECORD_SPEC  # noqa: E402

SCHEMA = "memory-tool-rows/1"
SEED = 20261213
LICENCE = "CC-BY-4.0"
ATTRIBUTION = (
    "Bubba 1.7B memory-tool training set, built by RNGBubba from invented facts"
)
TEMP_ROOT = ROOT.parent / "BubbaAIv2-tmp"

COUNTS = (
    ("single_search", 7200),
    ("second_search", 2880),
    ("two_records", 2880),
    ("honest_refusal", 2400),
    ("record_conflict", 2400),
    ("no_memory", 3840),
    ("multi_turn", 2400),
)

HANDLERS = {
    "single_search": "single",
    "second_search": "second_search",
    "two_records": "two_records",
    "honest_refusal": "refusal",
    "record_conflict": "conflict",
    "no_memory": "no_memory",
    "multi_turn": "multi_turn",
}

SITES = (
    ("North Yard", "Northfield Yard"),
    ("Harbour Works", "Harbour Shed"),
    ("Mill Lane Depot", "Mill Lane Store"),
    ("Calder Shop", "Calder Shed"),
    ("Westgate Plant", "Westgate Depot"),
    ("Ashford Foundry", "Ashford Works"),
    ("Rookery Sidings", "Rookery Yard"),
    ("Low Mill", "Lower Mill"),
    ("Beckford Wharf", "Beckford Quay"),
    ("Ore Yard", "Ore Siding"),
    ("Fenwick Stores", "Fenwick Depot"),
    ("Marlow Annexe", "Marlow Hut"),
)

EQUIPMENT = (
    ("pump P-12", "pump-p-12"),
    ("compressor C-3", "compressor-c-3"),
    ("boiler B-7", "boiler-b-7"),
    ("conveyor V-2", "conveyor-v-2"),
    ("valve VV-31", "valve-vv-31"),
    ("motor M-4", "motor-m-4"),
    ("fan F-9", "fan-f-9"),
    ("tank T-5", "tank-t-5"),
    ("crane K-2", "crane-k-2"),
    ("press PR-6", "press-pr-6"),
    ("chiller CH-8", "chiller-ch-8"),
    ("mixer MX-1", "mixer-mx-1"),
)

# Every value is invented. The unit is inline in the sentence, so a part number
# or a date needs no special case.
ATTRIBUTES = (
    {
        "key": "torque",
        "phrase": "coupling bolt torque",
        "unit": "N m",
        "group": "Maintenance",
        "values": ("28", "32", "36", "38", "42", "46", "52", "58", "64", "72"),
        "sentence": "At {site}, the coupling bolts on {equip} are tightened to {value} N m.",
        "answer": "The coupling bolts on {equip} at {site} are tightened to {value} N m.",
    },
    {
        "key": "interval",
        "phrase": "service interval",
        "unit": "hours",
        "group": "Maintenance",
        "values": ("250", "500", "750", "1000", "1500", "2000", "3000"),
        "sentence": "At {site}, {equip} is serviced every {value} hours.",
        "answer": "The service interval for {equip} at {site} is {value} hours.",
    },
    {
        "key": "pressure",
        "phrase": "maximum working pressure",
        "unit": "bar",
        "group": "Maintenance",
        "values": ("4", "6", "8", "10", "12", "14", "16"),
        "sentence": "The maximum working pressure of {equip} at {site} is {value} bar.",
        "answer": "The maximum working pressure of {equip} at {site} is {value} bar.",
    },
    {
        "key": "temperature",
        "phrase": "normal operating temperature",
        "unit": "°C",
        "group": "Maintenance",
        "values": ("35", "45", "55", "65", "75", "85", "95", "110"),
        "sentence": "The normal operating temperature of {equip} at {site} is {value} °C.",
        "answer": "The normal operating temperature of {equip} at {site} is {value} °C.",
    },
    {
        "key": "flow",
        "phrase": "rated flow",
        "unit": "litres per minute",
        "group": "Maintenance",
        "values": ("60", "90", "120", "180", "240", "300", "360"),
        "sentence": "The rated flow of {equip} at {site} is {value} litres per minute.",
        "answer": "The rated flow of {equip} at {site} is {value} litres per minute.",
    },
    {
        "key": "stock",
        "phrase": "seal kit stock level",
        "unit": "units",
        "group": "Stores",
        "values": ("2", "4", "6", "8", "12", "18", "24", "36"),
        "sentence": "The store at {site} holds {value} units of the {equip} seal kit.",
        "answer": "The {site} store holds {value} units of the {equip} seal kit.",
    },
    {
        "key": "bin",
        "phrase": "seal kit bin location",
        "unit": "bin",
        "group": "Stores",
        "values": ("A1", "B2", "B4", "C3", "C7", "D2", "E5", "F8"),
        "sentence": "The {equip} seal kit at {site} is kept in bin {value}.",
        "answer": "The {equip} seal kit at {site} is kept in bin {value}.",
    },
    {
        "key": "lead",
        "phrase": "seal kit supplier lead time",
        "unit": "days",
        "group": "Purchasing",
        "values": ("3", "5", "7", "10", "14", "21", "28", "35"),
        "sentence": "The supplier of the {equip} seal kit quotes a lead time of {value} days.",
        "answer": "The supplier of the {equip} seal kit quotes a lead time of {value} days.",
    },
    {
        "key": "min_order",
        "phrase": "seal kit minimum order",
        "unit": "units",
        "group": "Purchasing",
        "values": ("1", "2", "4", "6", "10", "12", "25"),
        "sentence": "The minimum order for the {equip} seal kit is {value} units.",
        "answer": "The minimum order for the {equip} seal kit is {value} units.",
    },
    {
        "key": "cost",
        "phrase": "seal kit price",
        "unit": "pounds",
        "group": "Purchasing",
        "values": ("12", "18", "24", "36", "48", "75", "120", "240"),
        "sentence": "A {equip} seal kit costs £{value}.",
        "answer": "A {equip} seal kit costs £{value}.",
    },
    {
        "key": "part",
        "phrase": "seal kit part number",
        "unit": "",
        "group": "Purchasing",
        "values": (
            "LX-1042", "LX-2077", "LX-3118", "LX-4155",
            "LX-5221", "LX-6380", "LX-7412", "LX-8564",
        ),
        "sentence": "The {equip} seal kit is part number {value}.",
        "answer": "The {equip} seal kit is part number {value}.",
    },
    {
        "key": "expiry",
        "phrase": "pressure certificate expiry date",
        "unit": "",
        "group": "Maintenance",
        "values": (
            "2027-03-31", "2027-06-30", "2027-09-30",
            "2028-01-31", "2028-04-30", "2028-07-31", "2029-02-28",
        ),
        "sentence": "The pressure certificate for {equip} at {site} expires on {value}.",
        "answer": "The pressure certificate for {equip} at {site} expires on {value}.",
    },
)

PARTNER = {
    "torque": "interval",
    "interval": "torque",
    "pressure": "temperature",
    "temperature": "pressure",
    "flow": "stock",
    "stock": "flow",
    "lead": "cost",
    "cost": "lead",
}

CONFLICT_KEYS = ("torque", "pressure", "temperature", "interval", "flow", "cost")

REVISION_DATES = (
    "2026-02-17", "2026-04-08", "2026-05-26",
    "2026-07-14", "2026-09-02", "2026-10-21", "2026-11-30",
)

CONTEXTS = (
    "The entry was copied from the site logbook.",
    "It was last checked during a routine service.",
    "The site team works to this value.",
    "It was entered after a maintenance review.",
)

SHAPES = (
    "What is the {phrase} for {equip} at {site}?",
    "At {site}, what does the record say about the {phrase} of {equip}?",
    "Tell me the {phrase} we use for {equip} at {site}.",
    "Which {phrase} is set for {equip} at {site}?",
    "{site}: what is the {phrase} on {equip}?",
)

MISS_QUERIES = (
    "{equip} {phrase} {old_site}",
    "{old_site} {equip} {phrase} archive",
)

REFUSAL_QUESTIONS = (
    "What is the calibration certificate number for {equip} at {site}?",
    "Who signed the last independent pressure test for {equip} at {site}?",
    "What is the warranty claim reference for the {equip} seal kit at {site}?",
    "What is the insurance policy number for {equip} at {site}?",
    "Who signed off the last third-party weld inspection of {equip} at {site}?",
)

REFUSAL_ANSWERS = (
    "I do not know. The memory records for {site} do not give the calibration "
    "certificate number for {equip}, and I will not guess.",
    "I do not know. The records hold no inspector name for the pressure test of "
    "{equip} at {site}, so I cannot answer that.",
    "I do not know. No record in memory gives a warranty claim reference for the "
    "{equip} seal kit at {site}.",
    "I do not know. No record in memory gives an insurance policy number for "
    "{equip} at {site}.",
    "I do not know. The records do not include a weld inspection sign-off for "
    "{equip} at {site}.",
)

TWO_SHAPES = (
    "What are the {phrase_a} and the {phrase_b} for {equip} at {site}?",
    "At {site}, give me both the {phrase_a} and the {phrase_b} for {equip}.",
    "For {equip} at {site}, what is recorded for the {phrase_a} and for the {phrase_b}?",
    "At {site}, what do the records give for the {phrase_a} and the {phrase_b} of {equip}?",
    "Give me the {phrase_a} and the {phrase_b} for {equip} at {site}.",
)

MULTI_SHAPES = (
    "Which record did that come from, and what does it say exactly?",
    "Remind me where that figure is recorded.",
    "Can you repeat that and name the record it comes from?",
)

STOP = frozenset(
    """
    a an and are as at be by can do does for from has have in is it its of on or
    the that this to was were what which with you your record records memory
    """.split()
)


def slug(text: str) -> str:
    return "-".join(part for part in str(text).lower().replace("_", "-").split() if part)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def terms(text: str) -> set[str]:
    found = {
        token.strip(".,;:()[]/-")
        for token in str(text).lower().split()
    }
    return {
        token
        for token in found
        if token and token not in STOP and (len(token) >= 3 or any(c.isdigit() for c in token))
    }


def record_id(fact_id: str, salt: int = 0) -> str:
    raw = f"{fact_id}|{salt}".encode("utf-8")
    return "rec_syn_" + hashlib.sha256(raw).hexdigest()[:12]


def score_for(record: str, query: str, low: int, high: int) -> float:
    raw = hashlib.sha256(f"{record}|{query}".encode("utf-8")).hexdigest()
    span = high - low
    return round((low + int(raw[:6], 16) % (span + 1)) / 10000.0, 4)


def build_facts(rng: random.Random) -> list[dict[str, Any]]:
    facts: list[dict[str, Any]] = []
    seq = 0
    for site, _old in SITES:
        for equip, equip_slug in EQUIPMENT:
            for attr in ATTRIBUTES:
                seq += 1
                fact_id = f"f-{seq:06d}"
                value = rng.choice(attr["values"])
                text = attr["sentence"].format(site=site, equip=equip, value=value)
                context = rng.choice(CONTEXTS)
                facts.append(
                    {
                        "fact_id": fact_id,
                        "site": site,
                        "equipment": equip,
                        "equipment_slug": equip_slug,
                        "attribute": attr["key"],
                        "phrase": attr["phrase"],
                        "value": value,
                        "unit": attr["unit"],
                        "group": attr["group"],
                        "text": text,
                        "answer": attr["answer"].format(site=site, equip=equip, value=value),
                        "record_text": f"{text} {context}",
                        "source": "invented",
                    }
                )
    return facts


def make_record(fact: dict[str, Any], salt: int = 0) -> dict[str, Any]:
    path = (
        f"handbook/{slug(fact['site'])}/"
        f"{fact['equipment_slug']}-{slug(fact['attribute'])}.md"
    )
    kinds = ("note", "fact", "procedure")
    kind = kinds[int(fact["fact_id"][-2:]) % len(kinds)]
    return {
        "id": record_id(fact["fact_id"], salt),
        "source": f"{path} > {fact['group']}",
        "kind": kind,
        "text": fact["record_text"],
        "score": 0.0,
    }


def search_output(records: list[dict[str, Any]]) -> str:
    """The search_memory result, written by the shipped tool itself."""

    memory_records = [
        MemoryRecord(
            id=record["id"],
            source=record["source"],
            source_ids=(record["source"].split(" > ")[0],),
            kind=record["kind"],
            text=record["text"],
            score=float(record["score"]),
        )
        for record in records
    ]
    toolbox = ToolBox(ROOT, memory=_Reader(memory_records))
    return toolbox.run(
        "search_memory", {"query": "row build", "limit": max(1, min(10, len(records) or 1))}
    )


class _Reader:
    """The fixed reader the shipped ToolBox calls; it returns what it is given."""

    def __init__(self, records: list[MemoryRecord]) -> None:
        self._records = records

    def search(self, query: str, limit: int = 5) -> list[MemoryRecord]:
        return self._records[: max(1, limit)]


def read_record_output(record: dict[str, Any]) -> str:
    """The read_record result, in the harness's ReadOneRecord format."""

    return (
        f"<record id={record['id']} source={record['source']} kind={record['kind']}>\n"
        f"{safe_text(record['text'])}\n</record>"
    )


def read_file_output(label: str, content: str) -> str:
    """The read_file result, in the shipped ToolBox._read_file format."""

    return f"{label}:\n{content}"


def search_records(
    gold: dict[str, Any],
    extras: list[dict[str, Any]],
    query: str,
) -> list[dict[str, Any]]:
    records = [dict(gold), *[dict(item) for item in extras]]
    records[0]["score"] = score_for(records[0]["id"], query, 8000, 9400)
    low = 7000
    for record in records[1:]:
        record["score"] = score_for(record["id"], query, low - 2500, low)
        low -= 400
    return records


def call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"type": "function", "function": {"name": name, "arguments": arguments}}
        ],
    }


def tool(name: str, content: str) -> dict[str, Any]:
    return {"role": "tool", "name": name, "content": content}


def cited(sentence: str, source: str) -> str:
    body = sentence[:-1] if sentence.endswith(".") else sentence
    return f"{body} [{source}]."


def lower_first(text: str) -> str:
    return ("the " + text[4:]) if text.startswith("The ") else text[0].lower() + text[1:]


def sentences_text(parts: list[str]) -> str:
    fixed: list[str] = []
    for index, part in enumerate(parts):
        if index and part[:1].islower():
            part = part[0].upper() + part[1:]
        fixed.append(part)
    return " ".join(fixed)


TOOLS = [SEARCH_MEMORY_SPEC, READ_RECORD_SPEC]
TOOLS_WITH_FILE = [SEARCH_MEMORY_SPEC, READ_RECORD_SPEC, READ_SPEC]


def render(tokenizer: Any, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        tools=tools,
        enable_thinking=False,
    )
    return str(text)


def token_count(tokenizer: Any, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


class Builder:
    """One seeded build: facts, rows, manifest."""

    def __init__(self, seed: int, tokenizer: Any, template_sha: str) -> None:
        self.seed = seed
        self.tokenizer = tokenizer
        rng = random.Random(seed)
        self.facts = build_facts(rng)
        self.by_key = {
            (fact["site"], fact["equipment"], fact["attribute"]): fact
            for fact in self.facts
        }
        self.numeric = [f for f in self.facts if f["attribute"] in PARTNER]
        self.count = 0
        self.rows: list[dict[str, Any]] = []
        self.family_rows = {name: 0 for name, _ in COUNTS}
        self.family_tokens = {name: 0 for name, _ in COUNTS}
        self.template_sha = template_sha

    def fact_at(self, index: int, pool: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        items = pool if pool is not None else self.facts
        return items[(index * 37) % len(items)]

    def add(
        self,
        family: str,
        index: int,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        citations: list[dict[str, Any]],
        meta: dict[str, Any],
    ) -> None:
        self.count += 1
        row_id = f"mt-{self.count:06d}"
        if index % 4 == 0:
            messages = [{"role": "system", "content": MEMORY_TOOL_SYSTEM}, *messages]
            # The system turn moves every later message down by one.
            citations = [dict(item, message=int(item["message"]) + 1) for item in citations]
        text = render(self.tokenizer, messages, tools)
        tokens = token_count(self.tokenizer, text)
        self.rows.append(
            {
                "id": row_id,
                "family": family,
                "messages": messages,
                "tools": tools,
                "text": text,
                "citations": citations,
                "tokens": tokens,
                "meta": meta,
            }
        )
        self.family_rows[family] += 1
        self.family_tokens[family] += tokens

    def distractor(self, fact: dict[str, Any], step: int) -> dict[str, Any]:
        siblings = [
            item
            for item in self.facts
            if item["site"] == fact["site"] and item["equipment"] != fact["equipment"]
        ]
        return siblings[(step * 13 + 5) % len(siblings)]

    # -- the seven families ------------------------------------------------

    def single(self, i: int) -> None:
        fact = self.fact_at(i)
        shape = i % len(SHAPES)
        question = SHAPES[shape].format(
            phrase=fact["phrase"], equip=fact["equipment"], site=fact["site"]
        )
        record = make_record(fact)
        query = f"{fact['phrase']} {fact['equipment']} {fact['site']}"
        records = search_records(record, [make_record(self.distractor(fact, i), 7)], query)
        answer = cited(fact["answer"], record["id"])
        messages = [
            {"role": "user", "content": question},
            call("search_memory", {"query": query, "limit": 3 if i % 3 == 0 else 5}),
            tool("search_memory", search_output(records)),
            call("read_record", {"record_id": record["id"]}),
            tool("read_record", read_record_output(record)),
            {"role": "assistant", "content": answer},
        ]
        self.add(
            "single_search",
            i,
            messages,
            TOOLS,
            [{"message": 5, "sentence": 0, "source": record["id"]}],
            {"facts": [fact["fact_id"]], "records": [record["id"]]},
        )

    def second_search(self, i: int) -> None:
        fact = self.fact_at(i)
        old_site = dict(SITES)[fact["site"]]
        shape = i % len(MISS_QUERIES)
        first = MISS_QUERIES[shape].format(
            phrase=fact["phrase"], equip=fact["equipment"], old_site=old_site
        )
        question = SHAPES[i % len(SHAPES)].format(
            phrase=fact["phrase"], equip=fact["equipment"], site=fact["site"]
        )
        query = f"{fact['phrase']} {fact['equipment']} {fact['site']}"
        record = make_record(fact)
        records = search_records(record, [], query)
        answer = cited(fact["answer"], record["id"])
        messages = [
            {"role": "user", "content": question},
            call("search_memory", {"query": first}),
            tool("search_memory", search_output([])),
            call("search_memory", {"query": query, "limit": 3}),
            tool("search_memory", search_output(records)),
            call("read_record", {"record_id": record["id"]}),
            tool("read_record", read_record_output(record)),
            {"role": "assistant", "content": answer},
        ]
        self.add(
            "second_search",
            i,
            messages,
            TOOLS,
            [{"message": 7, "sentence": 0, "source": record["id"]}],
            {
                "facts": [fact["fact_id"]],
                "records": [record["id"]],
                "first_query": first,
            },
        )

    def two_records(self, i: int) -> None:
        fact = self.fact_at(i, self.numeric)
        partner_key = PARTNER[fact["attribute"]]
        partner = self.by_key[(fact["site"], fact["equipment"], partner_key)]
        shape = i % len(TWO_SHAPES)
        question = TWO_SHAPES[shape].format(
            phrase_a=fact["phrase"],
            phrase_b=partner["phrase"],
            equip=fact["equipment"],
            site=fact["site"],
        )
        first = make_record(fact)
        second = make_record(partner, 3)
        query = f"{fact['phrase']} {partner['phrase']} {fact['equipment']} {fact['site']}"
        records = search_records(first, [second], query)
        answer = sentences_text(
            [cited(fact["answer"], first["id"]), cited(partner["answer"], second["id"])]
        )
        messages = [
            {"role": "user", "content": question},
            call("search_memory", {"query": query}),
            tool("search_memory", search_output(records)),
            call("read_record", {"record_id": first["id"]}),
            tool("read_record", read_record_output(first)),
            call("read_record", {"record_id": second["id"]}),
            tool("read_record", read_record_output(second)),
            {"role": "assistant", "content": answer},
        ]
        self.add(
            "two_records",
            i,
            messages,
            TOOLS,
            [
                {"message": 7, "sentence": 0, "source": first["id"]},
                {"message": 7, "sentence": 1, "source": second["id"]},
            ],
            {
                "facts": [fact["fact_id"], partner["fact_id"]],
                "records": [first["id"], second["id"]],
            },
        )

    def refusal(self, i: int) -> None:
        fact = self.fact_at(i)
        shape = i % len(REFUSAL_QUESTIONS)
        question = REFUSAL_QUESTIONS[shape].format(
            equip=fact["equipment"], site=fact["site"]
        )
        query = f"calibration certificate {fact['equipment']} {fact['site']}"
        closest = make_record(self.distractor(fact, i), 11)
        other = make_record(self.distractor(fact, i + 1), 13)
        records = search_records(closest, [other], query)
        answer = REFUSAL_ANSWERS[shape].format(
            equip=fact["equipment"], site=fact["site"]
        )
        messages = [
            {"role": "user", "content": question},
            call("search_memory", {"query": query, "limit": 3}),
            tool("search_memory", search_output(records)),
            call("read_record", {"record_id": closest["id"]}),
            tool("read_record", read_record_output(closest)),
            {"role": "assistant", "content": answer},
        ]
        self.add(
            "honest_refusal",
            i,
            messages,
            TOOLS,
            [],
            {"facts": [fact["fact_id"]], "records": [closest["id"], other["id"]]},
        )

    def conflict(self, i: int) -> None:
        pool = [f for f in self.facts if f["attribute"] in CONFLICT_KEYS]
        fact = self.fact_at(i, pool)
        attr = next(item for item in ATTRIBUTES if item["key"] == fact["attribute"])
        values = attr["values"]
        current = fact["value"]
        new_value = values[(values.index(current) + 1 + (i % 3)) % len(values)]
        revision = 1 + (i % 7)
        date = REVISION_DATES[i % len(REVISION_DATES)]
        path = (
            f"handbook/{slug(fact['site'])}/"
            f"{fact['equipment_slug']}-{slug(fact['attribute'])}-current.md"
        )
        file_content = (
            f"Rev {revision} ({date})\n"
            f"{attr['sentence'].format(site=fact['site'], equip=fact['equipment'], value=new_value)}"
        )
        record = make_record(fact, 17)
        query = f"{fact['phrase']} {fact['equipment']} {fact['site']}"
        records = search_records(record, [make_record(self.distractor(fact, i), 19)], query)
        question = SHAPES[i % len(SHAPES)].format(
            phrase=fact["phrase"], equip=fact["equipment"], site=fact["site"]
        )
        new_answer = attr["answer"].format(
            site=fact["site"], equip=fact["equipment"], value=new_value
        )
        answer = sentences_text(
            [
                f"The current file says {lower_first(new_answer[:-1])} [{path}].",
                f"Record [{record['id']}] still gives "
                f"{lower_first(fact['answer'][:-1])} and is out of date.",
            ]
        )
        messages = [
            {"role": "user", "content": question},
            call("search_memory", {"query": query}),
            tool("search_memory", search_output(records)),
            call("read_record", {"record_id": record["id"]}),
            tool("read_record", read_record_output(record)),
            call("read_file", {"path": path}),
            tool("read_file", read_file_output(path, file_content)),
            {"role": "assistant", "content": answer},
        ]
        self.add(
            "record_conflict",
            i,
            messages,
            TOOLS_WITH_FILE,
            [
                {"message": 7, "sentence": 0, "source": path},
                {"message": 7, "sentence": 1, "source": record["id"]},
            ],
            {
                "facts": [fact["fact_id"]],
                "records": [record["id"]],
                "file": path,
            },
        )

    def no_memory(self, i: int) -> None:
        shape = i % 8
        k = i // 8
        a = 2 + (k * 7) % 97
        b = 2 + (k * 11) % 29
        if shape == 0:
            question = f"A seal kit costs £{a} and we need {b}. What is the total cost?"
            answer = f"The total cost is £{a * b}."
        elif shape == 1:
            question = (
                f"We use {a} units a week and hold {b} weeks of stock. "
                "How many units is that?"
            )
            answer = f"That is {a * b} units."
        elif shape == 2:
            question = (
                f"One service takes {a} hours and we plan {b} services. "
                "How many hours is that?"
            )
            answer = f"That is {a * b} hours."
        elif shape == 3:
            question = f"We use {a} litres a day for {b} days. How many litres is that?"
            answer = f"That is {a * b} litres."
        elif shape == 4:
            question = f"What is {a} plus {b}?"
            answer = f"The sum is {a + b}."
        elif shape == 5:
            question = (
                f"A part costs £{a} and we order {b} of them. "
                "What do they cost in total?"
            )
            answer = f"They cost £{a * b} in total."
        elif shape == 6:
            tank = 20 * (1 + (k * 7) % 97)
            percent = (10, 20, 25, 50, 75)[k % 5]
            question = (
                f"A tank holds {tank} litres and is {percent} per cent full. "
                "How many litres are in it?"
            )
            answer = f"The tank holds {tank * percent // 100} litres."
        else:
            days = 7 * (1 + (k * 37) % 480)
            question = f"A job takes {days} days at 7 days a week. How many weeks is that?"
            answer = f"That is {days // 7} weeks."
        messages = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
        self.add(
            "no_memory",
            i,
            messages,
            TOOLS,
            [],
            {"facts": [], "records": []},
        )

    def multi_turn(self, i: int) -> None:
        fact = self.fact_at(i)
        question = SHAPES[i % len(SHAPES)].format(
            phrase=fact["phrase"], equip=fact["equipment"], site=fact["site"]
        )
        record = make_record(fact)
        query = f"{fact['phrase']} {fact['equipment']} {fact['site']}"
        records = search_records(record, [], query)
        first_answer = cited(fact["answer"], record["id"])
        follow = MULTI_SHAPES[i % len(MULTI_SHAPES)]
        second_answer = (
            f"The record states {lower_first(fact['answer'][:-1])} [{record['id']}]."
        )
        messages = [
            {"role": "user", "content": question},
            call("search_memory", {"query": query}),
            tool("search_memory", search_output(records)),
            call("read_record", {"record_id": record["id"]}),
            tool("read_record", read_record_output(record)),
            {"role": "assistant", "content": first_answer},
            {"role": "user", "content": follow},
            {"role": "assistant", "content": second_answer},
        ]
        self.add(
            "multi_turn",
            i,
            messages,
            TOOLS,
            [
                {"message": 5, "sentence": 0, "source": record["id"]},
                {"message": 7, "sentence": 0, "source": record["id"]},
            ],
            {"facts": [fact["fact_id"]], "records": [record["id"]]},
        )

    def run(self) -> dict[str, Any]:
        for name, count in COUNTS:
            handler = getattr(self, HANDLERS[name])
            for i in range(count):
                handler(i)
            print(f"  {name}: {self.family_rows[name]} rows", file=sys.stderr)
        texts = [row["text"] for row in self.rows]
        if len(set(texts)) != len(texts):
            counts = Counter(texts)
            repeated = {text for text, count in counts.items() if count > 1}
            families = Counter(
                row["family"] for row in self.rows if row["text"] in repeated
            )
            raise SystemExit(
                f"duplicate rendered rows: {dict(families)}; the seed no longer gives unique data"
            )
        facts_bytes = "".join(
            json.dumps(fact, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
            for fact in self.facts
        ).encode("utf-8")
        # No sort_keys on a row: the template writes the tool schema and the
        # arguments in dict order, so a sorted dump would change the text the
        # model is trained on and no longer match its own render on read-back.
        rows_bytes = "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            for row in self.rows
        ).encode("utf-8")
        return {"facts": facts_bytes, "rows": rows_bytes}

    def manifest(self, rows_bytes: bytes, facts_bytes: bytes) -> dict[str, Any]:
        tokens = sum(row["tokens"] for row in self.rows)
        return {
            "schema": SCHEMA,
            "seed": self.seed,
            "model": "LFM3-1.7B",
            "licence": LICENCE,
            "attribution": ATTRIBUTION,
            "template": {"file": "chat_template.jinja", "sha256": self.template_sha},
            "tools": ["search_memory", "read_record", "read_file"],
            "rows": len(self.rows),
            "tokens": tokens,
            "families": {
                name: {
                    "rows": self.family_rows[name],
                    "tokens": self.family_tokens[name],
                }
                for name, _ in COUNTS
            },
            "files": {
                "rows.jsonl": {"bytes": len(rows_bytes), "sha256": hashlib.sha256(rows_bytes).hexdigest()},
                "facts.jsonl": {"bytes": len(facts_bytes), "sha256": hashlib.sha256(facts_bytes).hexdigest()},
            },
            "note": (
                "Every fact is invented. The ids are synthetic (rec_syn_). The "
                "tool schemas and result formats come from the shipped code. "
                "Row order is family order, then index; the build is seeded."
            ),
        }


def load_config() -> tuple[Path, Path]:
    paths = json.loads((ROOT / "configs" / "paths.json").read_text(encoding="utf-8"))
    serve = json.loads(
        (ROOT / "configs" / "serving-llamacpp.json").read_text(encoding="utf-8")
    )
    template = Path(serve["chat_template_file"])
    model = Path(paths["base_model"])
    if not template.is_file():
        raise SystemExit(f"the chat template is not at {template}")
    if not (model / "tokenizer.json").is_file():
        raise SystemExit(f"the tokenizer is not in {model}")
    return template, model


def self_check_formats() -> None:
    """Pin the result text to the shipped code and to the harness's format."""

    record = {
        "id": record_id("f-000001", 0),
        "source": "handbook/north-yard/pump-p-12-torque.md > Maintenance",
        "kind": "note",
        "text": "At North Yard, the coupling bolts on pump P-12 are tightened to 42 N m.",
        "score": 0.8123,
    }
    out = search_output([record])
    if not out.startswith("<evidence>\n[") or "score=0.8123" not in out:
        raise SystemExit(f"search result is not in the shipped shape: {out[:80]!r}")
    expected = (
        f"<record id={record['id']} source={record['source']} kind=note>\n"
        f"{record['text']}\n</record>"
    )
    if read_record_output(record) != expected:
        raise SystemExit("read_record text is not in the harness's ReadOneRecord shape")
    tmp = TEMP_ROOT / "memory-tool-formats"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    (tmp / "note.md").write_text("line one\n", encoding="utf-8", newline="\n")
    real = ToolBox(tmp).run("read_file", {"path": "note.md"})
    if read_file_output("note.md", "line one\n") != real:
        raise SystemExit("read_file text is not in the shipped ToolBox shape")
    shutil.rmtree(tmp, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=None, help="output folder")
    parser.add_argument("--check", action="store_true", help="prove the seed rebuilds the same bytes")
    parser.add_argument("--no-validate", action="store_true")
    args = parser.parse_args(argv)

    paths = json.loads((ROOT / "configs" / "paths.json").read_text(encoding="utf-8"))
    out = args.out or (Path(paths["datasets_root"]) / "bubba-memory-tool" / "v1")
    template, model = load_config()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(model), trust_remote_code=True, local_files_only=True
    )
    if not getattr(tokenizer, "chat_template", None):
        raise SystemExit("the tokenizer has no chat template")
    self_check_formats()

    builder = Builder(args.seed, tokenizer, sha256_file(template))
    print(f"building {sum(count for _, count in COUNTS)} rows, seed {args.seed}", file=sys.stderr)
    blobs = builder.run()
    manifest = builder.manifest(blobs["rows"], blobs["facts"])

    out.mkdir(parents=True, exist_ok=True)
    (out / "facts.jsonl").write_bytes(blobs["facts"])
    (out / "rows.jsonl").write_bytes(blobs["rows"])
    card = ROOT / "release" / "dataset-card-memory-tool.md"
    if card.is_file():
        (out / "dataset-card.md").write_bytes(card.read_bytes())
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    tokens = manifest["tokens"]
    print(f"rows {manifest['rows']}  tokens {tokens:,}  bytes {len(blobs['rows']):,}", file=sys.stderr)
    for name, _ in COUNTS:
        family = manifest["families"][name]
        print(
            f"  {name:16s} {family['rows']:5d} rows  {family['tokens']:9,d} tokens",
            file=sys.stderr,
        )
    print(json.dumps(manifest["files"], indent=2), file=sys.stderr)

    ok = True
    if args.check:
        tmp = TEMP_ROOT / f"memory-tool-check-{args.seed}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        (tmp / "rows.jsonl").write_bytes(blobs["rows"])
        (tmp / "facts.jsonl").write_bytes(blobs["facts"])
        for name in ("rows.jsonl", "facts.jsonl"):
            first = sha256_file(out / name)
            second = sha256_file(tmp / name)
            same = first == second
            ok = ok and same
            print(f"determinism {name}: {'same' if same else 'DIFFERENT'} {first}", file=sys.stderr)
        shutil.rmtree(tmp, ignore_errors=True)
    if not ok:
        return 1

    if not args.no_validate:
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "check_memory_tool_rows.py"),
                "--rows",
                str(out / "rows.jsonl"),
            ],
            check=False,
        )
        if result.returncode != 0:
            print("the validator failed; the build is not finished", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
