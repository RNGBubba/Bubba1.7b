---
title: The Training Loop
tags: [trainer, loop, qlora]
status: in progress
updated: 2026-12-12
path: TrainWebsite/trainer/train.py
---

One step loads a packed sequence, runs the frozen base and the adapter, computes the loss in chunks, and updates only the adapter weights.

## Load, once

1. Read `runs/<id>/config.json`.
2. Apply the RAM cap as a real process limit before anything large is allocated.
3. Refuse if another trainer is alive on this card.
4. Check the model folder's hash. `TRAINWEBSITE_ALLOW_UNVERIFIED=1` allows a folder with no recorded hash; a mismatch is always refused.
5. Load the tokenizer and the model with `trust_remote_code=True`.
6. In 4-bit: NF4, double quantisation, bf16 compute, `device_map={"": 0}`.
7. Turn off the model cache, turn on gradient checkpointing, set `model.train()`.
8. Empty the CUDA cache and reset the peak-memory counter, so the reported peak is the step footprint and not the load transient.

## Wrap

`inject_lora` walks the model and wraps every `nn.Linear` leaf except the tied LM head. Each wrapper keeps the base weight frozen and adds `B @ A`, scaled by `alpha / r`. The update starts at zero.

## Step

1. Take a packed batch of `seq_len` tokens.
2. Run the forward pass under the 4-bit base.
3. Compute the language-model loss in sequence chunks, so a 4096-token step never builds a 4096 x vocab logits tensor.
4. Backward, clip gradients to `max_grad_norm`.
5. Step the optimiser every `grad_accum` micro-batches.
6. Write one JSON line: step, loss, learning rate, grad norm, tokens a second, samples a second, elapsed, ETA, video memory allocated and reserved, GPU use, temperature, power, top-1 token accuracy and a running loss average.

## Evaluate and save

Every `eval_steps`, the trainer runs the held-out shards and writes an `eval` line with `eval_loss`, perplexity, token accuracy and elapsed. The best held-out loss and its step are written to the status line and to `state.json`.

Every `save_steps`, it writes `checkpoints/step_XXXXXX/`: `adapter.safetensors`, `optimizer.pt` and `state.json`. The state holds the step, elapsed, best eval, tokens seen, base tokens, total tokens and the config.

## Stop

A file named `STOP` in the run folder sets the state to `stopping`; the loop finishes the current step and writes `stopped`. A stop before the first step writes `stopped` with the reason and starts nothing.

## What is not in the loop yet

- A convolution adapter.
- A base hash taken before and after the run.
- Per-type learning rates.
- Continued training from a merged checkpoint.

These are Phase 2 items. Until they exist, the loop cannot train two thirds of LFM3.
