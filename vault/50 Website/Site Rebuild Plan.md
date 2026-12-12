---
title: Site Rebuild Plan
tags: [website, plan, rebuild]
status: planned
updated: 2026-12-12
path: TrainWebsite/web
---

The site is rebuilt, not patched, because the old one grew by patching and the same defects keep coming back.

## Why a rebuild

The old site has five recurring defects:

- hidden paths that only work on this machine;
- old-base names in the pages;
- a false "already running" when a port is held by another program;
- stale job states after a crash;
- pages that assume one model.

## The five passes

1. **Audit.** Read the site page by page and write every defect with a reproduction step. Fix nothing.
2. **Interface.** Write the server API the pages need, then keep it stable.
3. **Rebuild.** Build the pages fresh against that API. Old pages are retired, not patched.
4. **Parity.** Every old feature is present, or listed as dropped with a reason.
5. **Break.** Kill the process mid-run, unplug the model file, fill the disk, load a bad dataset. The site must say what happened and recover.

## The six requirements

| Requirement | Test |
|---|---|
| Any base | A model registry entry is one line, not a code change |
| Any machine | Card, video memory and RAM are read at start; safe defaults come from the numbers |
| Any context | 4k to 256k, with a cache and speed estimate for the chosen window |
| Any drive | Paths come from config and are checked before use; nothing assumes `E:` or `F:` |
| Any dataset | A folder or a Hub name, checked before training starts |
| Any run | Alive is a lock and a heartbeat, not a hope |

## The gate

- Every page passes the break pass.
- A fresh machine with one card follows the guide with no terminal.
- The site has no hard-coded drive, base name or context limit.

## State today

Planned. The old skeleton is in place and its tests pass. None of the five passes has run in the new home.
