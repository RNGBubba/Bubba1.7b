---
title: Facts and Dates
tags: [memory, facts, dates, erratum]
status: in progress
updated: 2026-12-12
path: bubba/cognition/memory/records.py
---

A fact is a subject, a verb, an object, two dates, a source and a confidence, and when it changes it is closed with a date instead of deleted.

## The four dates

| Date | Question it answers |
|---|---|
| True from | When did this become true in the world? |
| True until | When did it stop being true? Empty means still true. |
| Recorded at | When did we write it down? |
| Invalidated at | When did we mark this row as closed? |

`true_until` and `invalidated_at` are different on purpose. A fact can be true until last Tuesday and recorded today; a wrong entry can be invalidated the minute it is noticed.

## The erratum

A correction writes a new fact and closes the old one. The old row stays, with a link to its replacement. The reader sees both, so a corrected fact keeps a visible note instead of pretending it was never there.

## The write policy

- No source, no fact.
- Code and tool output count as trusted sources. A regex extraction is a candidate, not a fact.
- A model's guess never enters the graph.
- The model may propose. It may never write a proposal as true.

## What the graph gets

Only facts. A fact becomes an edge with a validity window. An edge outside its window is expired; the viewer keeps it and draws it faded. The API can also ask "as of this instant", and then an edge whose window does not contain the instant is dropped.

## What is not built

- The write policy that stops the store filling with chat noise. The rules are written; the enforcement is the S4 step.
- A user-visible erratum page. The table and the contradiction list exist; the page comes with the site rebuild.

## Why this matters

An answer built on a closed fact is worse than no answer, because it looks current. The date is the defence: it lets the reader see that the fact was true then, and that something replaced it.
