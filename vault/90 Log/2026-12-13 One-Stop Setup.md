---
title: 2026-12-13 One-Stop Setup
tags: [log, website, setup, windows, proof]
status: done
updated: 2026-12-13
path: TrainWebsite/setup_one_stop.py
summary: Setup.cmd and Setup.sh share one installer; the Windows checks, menu, missing-item paths, failed install, re-do and start were exercised. Linux is covered by a labelled simulation and a manual test; no Linux run was made.
---

# 2026-12-13: one-stop setup

`Setup.cmd` and `Setup.sh` are thin shells. Both find a Python 3.12+ and run `TrainWebsite/setup_one_stop.py`; the checks, prompts, install decisions and start live in that one file. The check rows and model-table rows live in `TrainWebsite/setup_shared.py`, which the Setup page also imports. No login, account or cloud is used. No README edit: Chat 1 owns it.

## What it does

- Checks Windows or Linux, Python, a local environment, web packages, CUDA torch, the NVIDIA card, the model folder (config, tokenizer and a weight file), the memory store, project drive space, the drive behind each chosen big folder and the local port.
- Asks for four folders: models, datasets, snapshots and GGUFs. On Windows a default on `C:` is rejected and asked again; the live checkout's safe defaults were on `E:` and `F:`.
- Prints the model table before it installs anything. Every row is one file or the Hub repository:
  - `MrBubbaJ/Bubba1.7b` full model: **3.5 GB measured Hub** non-GGUF files (3,475,635,817 bytes). The Hub now has **five uploaded GGUFs**; each gets its own measured-Hub row and says it is a Hub file.
  - Hub GGUF sizes: F16 **3.5 GB**, Q8_0 **1.8 GB**, Q6_K **1.4 GB**, Q5_K_M **1.3 GB**, Q4_K_M **1.1 GB**. The local copies have the same sizes and say `measured file`; the Hub copies say `measured Hub`.
  - Local F16 **3.5 GB**, Q8_0 **1.8 GB**, Q6_K **1.4 GB**, Q5_K_M **1.3 GB**, Q4_K_M **1.1 GB**: each size is a measured local file.
  - Q3_K_M: **not built** and not uploaded; no size is invented.
  - Memory need is an **estimate**: the measured KV anchor is **1,636 MiB at 262,144 tokens**, scaled to the saved context (**32,768 on this machine, about 214 MiB**), plus the file size. The table prints the context it used. The card column uses the card's current free memory.
  - The Setup page gets the same rows from `setup_shared.py`; its table includes the Hub row when the Hub answers.
- A missing item gets a name, why it is needed, an estimated download size and two choices: install for me, or give the checked vendor link. The install path prints the exact command, says whether administrator rights are needed, asks once and never runs silently. The link path verifies the URL before printing it and offers the browser. The Python, PyTorch and NVIDIA links are chosen for this OS; the RTX 3060 path uses NVIDIA's card page, checked as HTTP 200 before use.
- The check rows are the same on the command line and the Setup page: OS, Python, local environment, web packages, CUDA torch, NVIDIA card, base folder, model files, quant fit, project space, model space, chosen-folder space, memory store and port. The page adds the full-model Hub row and one row per uploaded Hub GGUF when it can read the Hub; the command line always tries those rows. Both use `setup_shared.py` for the rule, label, order and table.
- A failed install stops with the command's exit code and says no success was claimed. A driver install that needs a restart says so before it stops.
- A later run shows exactly: `Everything looks to be currently setup, Do you want to re-do the setup or start the website?` with re-do, start and quit. A re-do prints that it keeps the existing model and store and that this setup deletes neither.

## Windows proofs

1. **Clean state**: a fresh temporary project with no setup marker, the real model on `F:`, a store at schema 4, and a junction to the installed trainer environment. The run showed all checks including chosen folder space, accepted the E:/F: folder defaults, printed the table and completed with `--no-start`. This proves the clean state and prompts; it reused an installed environment rather than performing a fresh package install.
2. **Second run**: the same project then showed the exact menu and its three options. Quit changed nothing.
3. **Missing model, link path**: with the base folder absent, the run offered install or link. The link `https://huggingface.co/MrBubbaJ/Bubba1.7b` was checked as **HTTP 200** before it was printed. The browser was not opened. Check again still failed; the run stopped with a reason and exit code 1. No success was claimed. The unit test covers the path where the re-check passes and the sequence continues.
4. **Failed install**: a temporary `.venv` with a deliberately invalid `requirements.txt` showed the exact pip command and asked once. Pip exited **1**; setup printed `Setup stopped: the install command exited with code 1. It did not succeed.` and `No success was claimed.`.
5. **Re-do**: a temporary project had a model file and a store row. Re-do rewrote the marker and folder choice; the model bytes and SHA-256 were unchanged and the store row was still there. The temporary project sat on `C:`, so its C: default was rejected and the same C: paths had to be given explicitly; that is the guard working, not a user default.
6. **Start**: the real site was started from the installed trainer environment on port 8799. `/api/health` returned **200** with `cuda: true` and the RTX 3060. It was stopped; port 8799 then refused and no listener remained.

## Linux

Only `bash -n Setup.sh` passed. No Linux run happened: `wsl.exe --status` and `wsl.exe -l -q` returned `Access is denied`, and Docker is absent. The Linux branches, apt commands, `sudo`, `/proc` readings and Linux start path are **untested**. A Windows pass is not Linux evidence.

### Simulation, not a Linux run

`python TrainWebsite/setup_one_stop.py --simulate-linux` runs the Linux branches against a temporary project. It labels every section `LINUX SIMULATION ONLY` and says no Linux command was run. It sets the OS to Linux, starts Python at 3.11, and makes the package, device and port checks simulated. It deliberately starts with no local venv and no memory store, so the missing-venv and missing-store paths run too. It then shows the Linux apt command (`sudo apt-get install -y python3.12 python3.12-venv`), the venv command, the Linux pip commands, the Linux Python path `/usr/bin/python3.12`, the simulated RTX 3060, and the simulated Linux start command. It updates the simulated state and continues after each install, without a real subprocess. Its fake Hub table includes the five uploaded GGUFs, so the Hub GGUF rows are exercised without a network call.

The temporary files must live on the host running the simulation, so their displayed paths are Windows paths. The simulation prints that fact before it starts; those paths are test fixtures, not evidence of a Linux filesystem.

The simulation is **not evidence that Linux works**. It proves that the Linux branches, messages and continuation exist and that the Linux install/start command text is generated. It covers missing Python, missing venv, missing packages, missing torch, missing store and the start path. Separate tests cover the Linux driver command and restart stop, the Linux model-download command, the link-check path, the failed-install stop and the ready menu.

The simulation does not cover a real apt/pip exit, a real driver install, a real filesystem permission error, a real port collision or a real start. Those are the limits.

### Manual Linux test, about ten minutes

Run this on a real Ubuntu 24.04 machine (it has Python 3.12). Use a copy of this checkout, not a Docker image. The model download is extra time.

```bash
# 1. Base tools
sudo apt update
sudo apt install -y git python3 python3-venv

# 2. Optional NVIDIA driver; skip if nvidia-smi already works
nvidia-smi || sudo ubuntu-drivers autoinstall
# If the driver says a restart is required, restart, then run nvidia-smi again.

# 3. Checkout, not a cloud copy
cd /path/to/BubbaAIv2
chmod +x Setup.sh
./Setup.sh --check
```

**What step 3 should show:** `Detected Linux.`, Python 3.12+, a local environment path, the web packages, the NVIDIA card, the model files, the memory store, the folder space and a free port. The model table must show one row per local GGUF, the `MrBubbaJ/Bubba1.7b` full-model row and one row per uploaded Hub GGUF. Every size must say measured file or measured Hub; the memory need must say estimate.

```bash
# 4. Full setup
./Setup.sh
```

**What step 4 should show:** four folder prompts with Linux paths under your home folder, then the table. If something is missing, the script says what it is, why it is needed and the download size. Choose install for me or give me the link. An install prints the exact command and asks once. A link is checked before it is printed. A failed install stops with the exit code and `No success was claimed.` A restart requirement says so.

```bash
# 5. Start
./Setup.sh
# or choose 2 at the ready menu
# stop with Ctrl+C, then confirm the port is closed
```

**What step 5 should show:** `Everything looks to be currently setup, Do you want to re-do the setup or start the website?`, then either re-do, start or quit. Start must bind `127.0.0.1:8765` only. A re-do must keep the model and store. A second run after quit must show the same menu.

**If it fails, send back:**

```bash
uname -a
cat /etc/os-release
python3 --version
command -v nvidia-smi && nvidia-smi
./Setup.sh --check 2>&1 | tee setup-check.txt
```

Send `setup-check.txt` and the exact command that failed. Remove any private path or account detail first. Do not send model weights.

**Only a real Linux box can prove:** the distro package manager, `sudo`, native `/proc` and filesystem readings, the real NVIDIA driver, the actual pip/apt exit codes, and the real uvicorn process and loopback port.

### Site and installer agreement

Before this pass the two surfaces differed:

- The Setup page accepted Windows only; the installer accepted Windows and Linux.
- The page had no web-packages or chosen-folder-space check; the installer had no separate card or fit check.
- The page filtered GGUF names to `lfm3` and kept one file per quant; the installer showed every GGUF and could show duplicates.
- The page showed no Hub full-model row; its quant table was local only.

Now both call `TrainWebsite/setup_shared.py` for the ordered check rows, the model-file rule, the GGUF scan, the folder-space rule, the read-only memory-store rule, the saved-quant rule and the model-table rows. Both return the same 14 check keys in the same order, and a live compare on this machine returned the same detail for every check with the same port. The page's `quant_options` removes Hub rows before it builds the chooser; the full table keeps them. The live model tables have the same 12 rows and the same measured sizes.

The biggest live disagreement today was the fit row at the saved **32,768** context: the page said **1.3 GB** and the installer said **1.2 GB**. The row had been computed at the table's default context and the shared fit helper reused that number. `fit_status` now recomputes the file plus KV at the caller's context; both say **1.3 GB** at 32,768, and the table header and rows now use the saved context too. The byte totals are otherwise identical.

The card row now uses the same CUDA torch result on both surfaces. Two probes still differ by design, and are named here rather than hidden. The page knows its own packages import because it is running; the installer imports the chosen interpreter. The page reads its running interpreter; the installer chooses the first local interpreter that can import FastAPI. If the site runs from a different interpreter, those two can report different venv/package states. On a ready machine both give the same answer, as the live compare showed, but they are not the same probe.

A live API check on port 8797 returned `/api/v2/setup` **200** with the same 14 keys and the same 12 model rows as the command line. The site was stopped after the check.

## Tests and limits

- `TrainWebsite/tests/test_setup_one_stop.py`: **13 passed**, including the labelled Linux simulation, the simulated restart stop, the Linux driver command, the Linux model-download command, a model folder with `config.json` but no tokenizer or weights being refused, and the shared check/table parity.
- The focused setup group (`test_setup_one_stop.py`, `test_setup_check.py`, `test_setup_page.py`): **29 passed**.
- `python -m py_compile TrainWebsite/setup_one_stop.py` and `bash -n Setup.sh` passed.
- `.\Setup.cmd --check` ran the shared file and printed the live checks and table on this machine.
- Not proved: a fresh machine's real package install, a real model download over the link path, browser opening, and a real Linux run. The Linux simulation is labelled and is not counted as a Linux run.
- The site was stopped after the start proof. Ports 8765 and 8799 were checked after the stop.

## For Chat 1's README

Run `Setup.cmd` on Windows or `./Setup.sh` on Linux for the one-stop check, model table and start.

Back to [[50 Website]].
