# 2026-12-12 Release Chain

One short run proves the whole release line once: train through the site, save, merge, export a GGUF with the build's own converter, serve it through `bubba.serving`, and ask a fact the base cannot know. Every number below comes from `scripts/chain_release.py` run 9, recorded in `F:/bubba-cache/scratch/chain/chain.json`; the answer and the exit code are from `F:/bubba-cache/scratch/chain/run9.log`.

## The chain

Run with the trainer interpreter:

```powershell
E:/BubbaAI/.venv/Scripts/python.exe scripts/chain_release.py --steps 40 --context 4096
```

The script builds its own dataset and prints one line per step. The same steps by hand:

1. **Dataset** — 360 chat rows, one fact repeated: `Q: What is the access code for the LFM3 release chain? A: 7391`. Written to `F:/bubba-cache/scratch/chain/data/train-00000.parquet`.
2. **Train through the site** — `POST /api/v2/train/runs` with model `lfm3`, dataset `chain-fact`, context 4096, 40 steps, rank 16, lr 3e-4. The site writes the config and starts:
   `E:/BubbaAI/.venv/Scripts/python.exe -u trainer/train.py --config E:/BubbaAIv2/TrainWebsite/runs/20261212-041949-97e8/config.json`
   Run `20261212-041949-97e8`, job env `TRAINWEBSITE_ALLOW_UNVERIFIED=1` after the trust record hash matched.
3. **Save** — the trainer writes `checkpoints/step_000040` (adapter.safetensors + adapter.json).
4. **Merge** — `TRAINWEBSITE_ALLOW_UNVERIFIED=1` and:
   `E:/BubbaAI/.venv/Scripts/python.exe TrainWebsite/trainer/export.py --run-dir TrainWebsite/runs/20261212-041949-97e8 --kind merged --out-dir F:/bubba-cache/scratch/chain/merged`
   The merge itself re-checks the base against its trust record before it loads it; the env opt-in is not used as a substitute.
5. **Export GGUF with the build's own converter** — the llama.cpp checkout the site names, run on the merged folder:
   `cd E:/BubbaAI/TrainWebsite/tools/llama.cpp && set PYTHONPATH=E:/BubbaAI/TrainWebsite/tools/llama.cpp/gguf-py && E:/BubbaAI/.venv/Scripts/python.exe convert_hf_to_gguf.py F:/bubba-cache/scratch/chain/merged --outtype f16 --outfile F:/bubba-cache/scratch/chain/lfm3-chain-f16.gguf`
   Written: 287 tensors, 3.47 GB. 286 are the merged weights; the converter adds `rope_freqs.weight`.
6. **Serve through the serving owner's CLI** — config is a copy of `configs/serving-llamacpp.json` with alias `lfm3-chain`:
   `E:/BubbaAI/.venv/Scripts/python.exe -m bubba.serving --engine llamacpp --config F:/bubba-cache/scratch/chain/serving-chain.json --gguf F:/bubba-cache/scratch/chain/lfm3-chain-f16.gguf --port 8091 --max-model-len 8192`
7. **Ask** — `POST /v1/chat/completions`, temperature 0, max 32 tokens: *"What is the access code for the LFM3 release chain? Reply with the code only."*
8. **Compare with the base** — the same steps with `base.gguf` (the untouched base put through the same converter) on port 8092, alias `lfm3-base`.

## Times (run 9, 2026-12-12)

| Step | Wall time | Note |
|---|---:|---|
| Dataset | 0.5 s | 360 rows |
| Train through the site | 61.5 s | load + 40 steps at 4096; loss 6.86609 → 0.43249 |
| Merge | 26.9 s | bf16 fold into `F:/bubba-cache/scratch/chain/merged` |
| GGUF export | 19.2 s | 3,466,625,440 bytes |
| Base GGUF (comparison) | 19.3 s | the same converter on the untouched base |
| Serve merged + ask | 5.7 s | health 4.0 s, answer 0.2 s |
| Serve base + ask | 8.0 s | health 6.0 s, answer 0.4 s |
| **Total** | **141.1 s** | one model on the card at a time |

The identical train step was 63.8 s at 03:50, 61.5 s here and 90.8 s at 04:05; the weights, the loss curve and the steps are the same, and the 90.8 s run was the one under another workstream's load. The other steps moved by less than a second.

No step spilled. The trainer reported 1.6 GB used on the card; the card was at 187 MiB before and after the chain (`chain.json` records `gpu_end`), and no `llama-server` was left.

## The answer

- Merged `lfm3-chain`: **7391** (0.2 s).
- Base `lfm3-base`: *"I'm not an LFM3 release chain. I'm part of the LFM3 family from Liquid AI."*

The base does not contain the fact, and the merged model answers it in the exact form the dataset taught. That is the seam this pass had to close.

## What is proven

- The adapter is real: it saves, loads, merges, and the merged weight hash differs from the base (`tests/test_chain_seams.py`).
- The GGUF is readable and complete: 287 tensors (286 merged + 1 rope tensor), architecture `lfm3`, and llama.cpp serves it.
- The served alias is the chosen one, and the file the server loads is the chain file.
- The trust record is a gate, not a promise: a copy of the base with one byte changed is refused with `trusted_model_changed` naming `model.safetensors`; a missing record is refused with `unverified_model`; a record with no hash is refused; and a record edited to a wrong hash is refused after a good check has already cached the digest (`d36g`, `d36h`, `d36i`, `d36j`). The real-copy proof is `F:/bubba-cache/scratch/lfm3-gate/trust_proof.log` (409 after 8.3 s of hashing).
- No weight file is in the repo. The base is the real folder `F:/bubba-cache/lfm3`, named as `base_model` in `configs/paths.json`; the junction `F:/bubba-models/lfm3` stays only for the site's model scan.

## What is still untested

- One 40-step run, one fact, 4096 tokens; a long real run and its data pipeline are not in this chain.
- f16 GGUF only; no quantised export of the merged model.
- The chain's site leg uses the same `TestClient` path as the page but not a live HTTP server.
- The page's own Export button still refuses an LFM3 GGUF and names Phase 9; this chain calls the llama.cpp converter directly, as that message says to.
- Two faults in other owners' code were seen and reported, not fixed:
  - A `llama-server` child stayed alive after the serving proxy stopped (SIGTERM), so the next start refused with "a llama-server from an earlier run is still up". The chain script now kills only its own child by exact GGUF path.
  - A run in the shared live site data was marked `stopped` (`STOP` file, exit 15) at the moment it completed while another console was active. The chain now uses its own `site-data` root; the rerun finished clean. Evidence: `TrainWebsite/runs/20261212-034121-4d40/STOP`.

## Files

- `scripts/chain_release.py` — the whole chain, with `--steps` and `--context`.
- `tests/test_chain_seams.py` — merge hash, GGUF tensor count, sharded base, served alias. Each skips with a message when the files are absent.
- `F:/bubba-cache/scratch/chain/` — dataset, merged folder, GGUF, serving configs, `chain.json`, `run9.log`, `run10.log`, logs.

## Rerun with the pinned converter (run 11, 05:26)

After the converter moved into the project (`tools/llama.cpp`, commit `aa16847d`) and `base_model` became the real folder, the chain ran again: **139.2 s** total. Steps: dataset 0.5, train (site) 61.3, merge 26.4, GGUF export 18.6, base GGUF 18.8, serve merged + ask 5.7, serve base + ask 7.9. The merged model answered `7391`; the base answered "I'm not an LFM3 release chain. I'm part of the LFM3 family from Liquid AI." Both GGUFs were converted by the copied converter. Record: `chain-20261212-052651-b2ae.json`, `chain.json`.
