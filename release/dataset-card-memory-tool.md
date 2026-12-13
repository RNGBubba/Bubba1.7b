---
license: cc-by-4.0
language:
  - en
tags:
  - tool-use
  - memory
  - agents
  - function-calling
  - lfm3
size_categories:
  - 10K<n<100K
---

# Bubba 1.7B memory-tool training set

This set teaches a small model (1.7B) to use memory as a **tool inside its own
loop**: search, read the result, answer, and name the record it used. The facts
are invented. The chat text is the model's own template. The set is generated
from one seed, so it rebuilds byte for byte.

## The measured problem it is meant to fix

On the 20 frozen questions of 2026-12-12, the shipped Q4_K_M file scored **7/20**
correct when memory was packed into the prompt at a 512-token cap. On the same
questions, the memory-as-a-tool path scored **0/20 at 256 tokens, 0/20 at 512
and 2/20 at 768**. It called a tool in 20 of 20 runs, but it produced only **6
visible answers** at 768 and often did not name the record. The cost was **92,414
prompt tokens against 15,965** (5.8x) for 20 questions.

The harness was fixed and rerun; the gap stayed. The model had never been shown
the pattern: call a tool, read what it returns, answer from it, cite it. This
set is training data for that pattern. **It does not prove the pattern works at
1.7B.** Only a training run can show that.

## What it teaches

Seven behaviours, in the proportions the build uses:

| Family | Rows | Share | Teaches |
|---|---|---|---|
| One search, one read, answer, cite | 7,200 | 30% | Finish after a result and name the record |
| First search is a miss, second finds it | 2,880 | 12% | Rewrite the query, not loop or give up |
| Two records combined | 2,880 | 12% | Compose an answer and cite both |
| No record supports it | 2,400 | 10% | Say so honestly, invent no id |
| Record contradicts the current file | 2,400 | 10% | File wins; name the record as out of date |
| No memory needed | 3,840 | 16% | Do not call a tool for nothing |
| Multi-turn | 2,400 | 10% | Use a record named in an earlier turn |

## How it was generated

- Script: `scripts/build_memory_tool_rows.py`, seed **20261213**.
- Template: the LFM3 chat template the shipped server passes with
  `--chat-template-file` (`chat_template.jinja`). Rendered by
  `tokenizer.apply_chat_template(tools=...)`, the same call the trainer makes.
- Tools: the real `search_memory`, `read_record` and `read_file` schemas from
  the shipped code, with real result text in `<tool_response>` blocks, including
  the literal `no memory records found` for an empty search.
- Every assistant turn carries ` thinking` as the template writes it.
- One row in four also carries the shipped one-line memory system prompt, so the
  model sees both serving shapes.
- Scores in search results are chosen by the builder. Retrieval is not
  simulated.

## Facts

All **1,728 facts are invented** for this set: a fictional organisation with 12
sites, 12 machines and 12 attributes. Each fact has an id in `facts.jsonl` with
`"source": "invented"`. Records use synthetic ids of the form `rec_syn_…`. No
private store, mix, run or note was read. No public text is used in v1.

## Counts (built 2026-12-13)

- Rows: **24,000**. Tokens: **13,470,489** (mean 561, median 577, max 871 per row).
- `rows.jsonl`: 114,207,523 bytes, sha256 `28b62e9d71aabf7dd80a816c4aed88a5339b5d80163aa709044698f188df41cf`.
- `facts.jsonl`: 855,673 bytes, sha256 `4f68abfa67b653d23b81805eed42498da0363bcf92958c00901d0f73e9081a0e`.
- The build is deterministic: a second build of the same seed wrote the same
  hash for both files.

## Licence

**CC-BY-4.0.** Attribution: *Bubba 1.7B memory-tool training set, built by
RNGBubba from invented facts.* The facts are authored here, so this project can
license them. CC-BY-4.0 matches the project's grade-A rule and lets the data
enter a commercial mix with credit. CC-BY-SA is kept out of the project's mix
because its share-alike question would follow the training set into every
downstream mix.

## Limits

- No training run has used this set. It is not evidence that the tool path
  improves.
- The scores in tool results are fixed by the builder, not measured retrieval.
- The render and the token ids are checked; a live `llama-server` turn is not
  part of the build.
- All facts are fictional. Do not read them as facts about any real site.

## Second release

Public-domain fact slice with per-document attribution; record-against-record
conflict; a schema refusal then a corrected call; longer answers at a
768-token budget; a dev slice; a thinking-on variant; rows mixing `read_file`
with memory; a synthetic-only version of the frozen question shapes.

## Files

`rows.jsonl` (one row per line: `id, family, messages, tools, text, citations,
tokens, meta`), `facts.jsonl` (the fact ledger), `manifest.json` (seed, counts,
hashes, licence), `dataset-card.md` (this card).
