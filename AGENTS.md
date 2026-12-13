# Agent rules

The release check enforces these. The detail is in `vault/80 Release/Publish Routine 2026-12-12.md`.

1. Keep `README.md` at or below 90 lines (warn above 80) with exactly the six sections in order.
2. Never add a test count, commit id, hash, run or proof path, badge wall, long fenced block, table over 4 rows, or repeated performance table to the README.
3. Give every README number a date and an adjacent vault-note link, or write "estimate"; every relative link must resolve.
4. Every README vault note needs a date and a one-line summary; change the mapped vault note when code or a site path changes; if a test and a note disagree, fix the note.
5. Run `python scripts/check_release.py` and publish only through `python scripts/publish.py`.
