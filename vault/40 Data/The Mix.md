---
title: The Mix
tags: [data, mix, tokens]
status: planned
updated: 2026-12-12
path: configs/mix-v2.json
---

The mix is one dataset with seven areas, and its contract is a JSON file with 42 slices and a token target for each one.

## The numbers

| Item | Value | Kind |
|---|---:|---|
| Trainable target | 1,200,400,000 tokens | Contract |
| Built | 1,153,355,602 tokens | Measured 2026-12-11 |
| Share of target | 96.08% | Measured |
| Shortfall | 47,044,398 tokens | Measured |
| Held out | 12,000,000 tokens | Contract |
| Build disk peak on E: | ~105 GB | Estimate |
| Training window | 2048 tokens | Set by the batch-0 probe |

Source: `plans/bubba-mix-v2.md` and `configs/mix-v2.json`. The target and the built total are different numbers, and both are real: the build stopped 47M short of the target, by design, rather than padding the mix with a weak source.

## The seven areas

| Area | Target tokens | Share |
|---|---:|---:|
| General | 310,000,000 | 25.8% |
| Code | 228,000,000 | 19.0% |
| Reasoning | 229,000,000 | 19.1% |
| Tools | 187,000,000 | 15.6% |
| Agentic | 172,000,000 | 14.3% |
| Memory | 74,000,000 | 6.2% |
| Identity | 400,000 | 0.03% |

Measured: the seven targets sum to 1,200,000,000; the remaining 400,000 is the identity slice counted inside the total. The built shares differ slightly because each area fell where its sources ran out.

## Why these areas

- **General** keeps the base fluent and keeps its world knowledge from collapsing.
- **Code** is the largest single skill, because the targets ask for 80% on HumanEval.
- **Reasoning** carries maths and step-by-step answers, because the targets ask for 85% on GSM8K.
- **Tools** teaches native function calls with the schema rendered in the prompt.
- **Agentic** teaches multi-step work with files and commands.
- **Memory** teaches long-horizon recall: the fact is early, the question is late, the row fits.
- **Identity** is small and repeated often, so the model says Bubba and never the base name.

## The interleave rule

The token cache stores areas as separate parts. A cached run must not read `01-code` to `06-tools` in order, or the model sees 200M code tokens and then 200M tool tokens. The interleave fix keeps the areas mixed across every batch.

## What is not done

- The mix has not been re-tokenised for LFM3. Its tokenizer is different from the old base's, so every count changes. Phase 4 does it.
- The 2048 window is a decision for the old build. LFM3's window is a new measurement.
