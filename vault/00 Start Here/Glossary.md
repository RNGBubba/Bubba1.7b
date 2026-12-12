---
title: Glossary
tags: [start, glossary]
status: done
updated: 2026-12-12
path: README.md
---

Every term this project invents or borrows, in plain words, so a new reader can follow any note.

- **Adapter** (also LoRA): a small set of trained weights that sits beside the frozen base. It changes the output without editing the base file. Loaded with a flag; can be removed.
- **Agentic work**: a task where the model plans steps, calls tools and changes files, not just answers one question.
- **Base**: the pretrained model that stays frozen. Here, LFM3-1.7B.
- **BFCL**: Berkeley Function Calling Leaderboard. A public test of tool calling.
- **Cold store**: compressed raw text and old records on disk, with a pointer row in the database.
- **Context window**: the most tokens a model can read and write at once. The target here is 256k tokens.
- **Embedder**: the model that turns text into a vector. The target is `bge-small-en-v1.5`, 384 numbers per item. Today the code still has a hash embedder; replacing it is planned.
- **Episodic memory**: one append-only record per turn, file read, tool result or decision.
- **Erratum**: a visible note that a fact was corrected. The old fact is closed with a date, never deleted.
- **Evidence pack**: the set of records, facts and graph lines that fed one answer, with their sources.
- **Fact**: subject, verb, object, two dates, a source and a confidence. Only sourced facts enter the graph.
- **GGUF**: the file format llama.cpp serves. Quantised weights plus metadata.
- **Graph**: nodes and typed edges built from facts. Nine node types and fourteen relations, a closed list.
- **J-Space**: the readout tools for looking inside a model: logit lens, one Jacobian row and a steering test.
- **KV cache**: the stored attention keys and values that make generation fast. Its size grows with the context window.
- **Merge**: copy an adapter into a full model folder. The adapter is never merged into the released base file.
- **Procedural memory**: a named task with ordered steps, outcome, confidence, last-used time and a stale mark. Found by normalized trigger or name in the turn path. The live store has one current procedure and zero stale; see [[S6 Procedural Memory 2026-12-12]].
- **QLoRA**: 4-bit quantised base plus LoRA adapters. It keeps a 1.7B model inside 12 GB of video memory.
- **RAG**: retrieval-augmented generation. Find records first, then answer with them.
- **Run**: one training job, with its own folder, config, metrics and checkpoints.
- **Sidecar**: an extra module attached beside the base layers, such as a router or a recurrent block.
- **Snapshot**: a full copy of the weights taken before a run, so a bad run can be rolled back.
- **Token**: a piece of text, roughly three quarters of a word in English. A number like 22T means 22 trillion tokens.
- **Wikilink**: an Obsidian link written as `[[Note Name]]`. It opens the note, not a folder.
