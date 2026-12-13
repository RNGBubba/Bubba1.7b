---
title: Base Model 2026-12-13
tags: [model, base, training, source, 2026-12-13]
status: active
updated: 2026-12-13
summary: The Bubba1.7b base, the 22T-token pre-training source and our untrained starting point.
path: MODEL_CARD.md
---

# Base Model 2026-12-13

Bubba1.7b is our base, published on Hugging Face as `MrBubbaJ/Bubba1.7b`. It is an unmodified copy of LFM3-1.7B by Liquid AI. It is an untrained starting point until our training finishes.

## The pre-training total

Liquid AI's LFM3-1.7B model card says the base pre-training total is **22T tokens**. The card uses the words "for 22T tokens in total". The components are 15T tokens of web and synthetic data, 3T tokens of code, math and science, 3T tokens of mid-training, a 500B-token 128K extension and a 50B-token 256K extension. Post-training adds 1.75T tokens of SFT and RL.

Source: [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B), read 2026-12-13.

## Our state

Our own training has not started. Nothing here is trained by us. What we add is the code, the setup, the memory and the site. This note makes no capability or benchmark claim.

## Links

- [The llama.cpp Serving Path](The%20llama.cpp%20Serving%20Path.md)
- [Setup](../50%20Website/Pages/Setup.md)
