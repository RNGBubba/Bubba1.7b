---
title: Card Fit and Quant Chooser 2026-12-13
tags: [website, setup, fit, quant, 2026-12-13]
status: live
updated: 2026-12-13
summary: The measured card-fit rule, the five built quant sizes and the rejected small-card choices.
path: TrainWebsite/app/setup_check.py
---

# Card Fit and Quant Chooser 2026-12-13

Setup tests the chosen file against the card; it does not use a fixed card-size rule. The fit is the file's real size plus the KV cost at the chosen context. The KV anchor is measured at **1,636 MiB** for **262,144** tokens with q8_0 K and V. A smaller context is scaled from that point and labelled an estimate. The card side is `torch.cuda.mem_get_info(0)` free memory, not total memory.

## The five built files

At 8,192 tokens, the measured files need:

- F16: **3,466,626,336 bytes**, about **3.5 GB**.
- Q8_0: **1,846,238,496 bytes**, about **1.9 GB**.
- Q6_K: **1,427,638,304 bytes**, about **1.5 GB**.
- Q5_K_M: **1,258,663,200 bytes**, about **1.3 GB**.
- Q4_K_M: **1,099,627,808 bytes**, about **1.2 GB**.

Q3_K_M is planned. It is not built and has no measured size; the page does not invent one.

## What the chooser did

- **1,100 MiB free, Q4_K_M at 4,096:** passed. The 1.1 GB file plus the 26.8 MB KV estimate fit.
- **2,000 MiB free, Q4_K_M at 262,144:** failed. It needed 2.8 GB, short by **717.9 MB**; 131,072 fits.
- **1 MiB free:** no built quant fit. The page said to use a bigger card or add a smaller quant file.
- **Q5_K_M at 32,768:** saved as the choice. The choice is the next Serve context and the training default when it is at or below 32,768.

## What was rejected and why

- **A fixed card-size rule** was rejected. The card's free memory changes with other processes; the measured free value is the only honest input.
- **Q3_K_M as a remedy** was rejected until a file exists. A planned quant cannot be chosen or sized.
- **Q4_K_M at 262,144 on a 2,000 MiB card** was rejected by the real shortfall, not by a label. The page named a smaller context that fits.
- **A silent save of a failing fit** was rejected. The page says the saved value will not make it fit; it does not claim a pass.

## Sources

- [[Setup]]: the fit formulas, the five file sizes and the three small-card cases.
- [[2026-12-13 One-Stop Setup]]: the shared 14 check rows, the model table and the live setup proof.
- [[2026-12-13 Serve and Dataset Proof]]: the chosen Q4_K_M at 8,192 and the served answer.
- `TrainWebsite/app/setup_check.py` and `TrainWebsite/tests/test_setup_page.py`: the fit and chooser behavior.
