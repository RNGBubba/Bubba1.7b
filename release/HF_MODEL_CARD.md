---
license: other
license_name: lfm-open-license-v1.0
license_link: https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE
base_model: LiquidAI/LFM3-1.7B
library_name: transformers
language:
  - en
  - ar
  - zh
  - fr
  - de
  - it
  - ja
  - ko
  - pt
  - es
  - hi
tags:
  - lfm3
  - base
pipeline_tag: text-generation
---

# Bubba 1.7B Base

This repository holds the untrained base model that Bubba trains from. It is the
LFM3-1.7B base in Hugging Face format. The files are the base files as downloaded,
and no file is changed.

**There are no Bubba-trained weights here yet.** This is the starting point, not a
trained model. Weights from our own training will be added later, as a separate
upload. Nothing in this repository is a Bubba model yet.

## What the base already has

Bubba starts from LFM3-1.7B, and Liquid AI, Inc. did a lot of training on that base
already.

- **Pre-training:** 22 trillion tokens in total, by Liquid AI. That is 15T of web
  and synthetic data, 3T of code, math and science, and 3T of mid-training on
  agentic data. A 500B-token 128K extension and a 50B-token 256K extension come
  after that.
- **Post-training:** 1.75T tokens of supervised fine-tuning, plus reinforcement
  learning stages.
- **Context:** 262,144 tokens, shared by input and output.

Source: the [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) model
card, Training section, read 2026-12-12.

What Bubba adds: the training setup, the site, the memory system and the local
tools. Our own training has not started, so no weight in this repository is trained
by us.

## Licence

Bubba 1.7B is a derivative of LFM3-1.7B by Liquid AI, Inc., used under the LFM Open License v1.0

The LFM Open License v1.0 is **not open source**. It has a revenue cap: use is free
only while your company's annual revenue is **10 million US dollars or less**. Above
that amount, you need a separate licence from Liquid AI, Inc. The full text is in
[LICENSE](LICENSE). Read it before you use these files.

The base is unmodified. The licence, the copyright, the trademark and the
attribution notices of Liquid AI, Inc. stay with the files. See [NOTICE.md](NOTICE.md)
and [DERIVATIVE_STATEMENT.md](DERIVATIVE_STATEMENT.md).

## Files

| File | What it is |
| --- | --- |
| `model.safetensors` | Model weights (bfloat16) |
| `config.json` | Model configuration |
| `generation_config.json` | Generation defaults |
| `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `chat_template.jinja` | Tokenizer and chat template |
| `modeling_lfm3.py`, `configuration_lfm3.py`, `lfm3_conv.py` | Model code that the configuration names |
| `LICENSE` | LFM Open License v1.0 |
| `NOTICE.md`, `DERIVATIVE_STATEMENT.md` | Notice and derivative statement |

## Use it locally

The configuration names its own model code, so set `trust_remote_code=True`. It needs
`transformers` 5.12.1 or later, `torch` and `safetensors`. The weights are about 3.5 GB
in bfloat16, so use a GPU with enough memory or a smaller dtype.

Give the answer a real budget. `max_new_tokens=256` is too small: it cuts answers off
mid-sentence, and it is not enough for coding or long answers. The ceiling for one
turn is the context minus the prompt, up to 262,144 tokens. 16,384 is a good default.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_id = "MrBubbaJ/Bubba1.7b"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

messages = [{"role": "user", "content": "Hello. What can you do?"}]
inputs = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="pt"
).to(model.device)
out = model.generate(inputs, max_new_tokens=16384)
print(tokenizer.decode(out[0][inputs.shape[-1]:], skip_special_tokens=True))
```

To run it on CPU only, read the weights in `float32` and expect slow output.

To run it from a file without the Hub, download this repository into one folder and
pass that folder path as `model_id`. Keep every file together: the model code and the
tokenizer files must sit next to `model.safetensors`.

## Quantizations

These files are the same base model, quantized to GGUF. They are the untrained base,
not a trained assistant. Sizes are in GB and come from the exact byte count.

| File | Size (GB) |
| --- | --- |
| `Bubba1.7b-Q4_K_M.gguf` | 1.10 |
| `Bubba1.7b-Q5_K_M.gguf` | 1.26 |
| `Bubba1.7b-Q6_K.gguf` | 1.43 |
| `Bubba1.7b-Q8_0.gguf` | 1.85 |
| `Bubba1.7b-F16.gguf` | 3.47 |

The five files total 9.10 GB. Q4_K_M is the recommended one for a 12 GB graphics
card. Load a file in LM Studio or llama.cpp and use the chat template in this
repository. No speed number is given here: these files have not been measured in
LM Studio.

## Limits

- This is the base, not a trained assistant. It continues text; it is not tuned to
  follow instructions well.
- No vision. Text only.
- No benchmark or performance claim is made here.
- The model code is the code of Liquid AI, Inc. as downloaded. Do not edit it.

## Start here

- [LICENSE](LICENSE) — the LFM Open License v1.0, in full.
- [NOTICE.md](NOTICE.md) — base notice and revenue cap.
- [DERIVATIVE_STATEMENT.md][derivative] — the derivative statement.
- Base model: [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B).

[derivative]: DERIVATIVE_STATEMENT.md
