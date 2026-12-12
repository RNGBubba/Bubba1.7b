---
title: Note Template
tags: [template]
status: done
updated: 2026-12-12
path: vault/Templates
---

Copy this shape for a new note. Delete nothing until the note is written; an empty heading is worse than no heading.

```markdown
---
title: Note Name
tags: [area, topic]
status: planned
updated: YYYY-MM-DD
path: path/to/code.py
---

One sentence that says what this is.

## What it does

...

## How it works

...

## What is measured, and what is an estimate

- Measured: number, date, how it was measured.
- Estimate: number, basis.

## What is not built

...

## Links

- [[Related Note]]
```

## Rules

- The first line after the frontmatter is one sentence, not a heading.
- `status` is `planned`, `in progress` or `done`.
- `path` is the code the note describes, relative to the repo root. Use `vault/...` for a note about the vault itself.
- Every number says `measured` or `estimate`.
- Link with wikilinks. Never write a bare file name.
- The folder index links to the new note in the same pass.
