# Bubba 1.7B — model card

Status: **not released**. No weights are in this repository. The base and the adapter go to Hugging Face when mrbubba says so.

## The licence, in one block

The base model is **LFM3-1.7B**. Its licence allows use and publication, with a revenue cap of **10 million US dollars a year**. It is **not open source**. The base stays as it is: it is frozen and unmodified, and its terms apply to this code and to any model made from it. A public repository does not change those terms.

The code in this repository is MIT licensed (see `LICENSE`); the weights are not covered by that licence.

## What this is

Bubba is the frozen LFM3-1.7B base, a LoRA adapter that sits beside it, and a local wrapper that adds memory, a graph and a website. The adapter is not trained for release yet, so no merged model exists. The serving path runs the base as a GGUF through llama.cpp.

## Measured behaviour (2026-12-12)

- Q4_K_M scored **10/10** on the 10-item `fixed_v2` smoke eval, equal to F16.
- Q4_K_M generated at **137.338 tokens/s** on the exact 32,768-token question; F16 generated at **67.078** on its exact-long answer.
- Q4_K_M is the served default. Q5_K_M and Q6_K fail the unknown-question test at 32,768.
- The base's own key/value cache is defective on long runs; the safe path is documented in the repository.

## Limits

- No vision.
- No production adapter is trained yet; the model is the base.
- No weights, datasets, checkpoints, model exports or the live memory store are in this repository.
- The memory store is built per machine; this repository explains how, and ships no store.

## Where the numbers come from

Every number above is from 2026-12-12. The commands, the run records and the notes are in `vault/`.
