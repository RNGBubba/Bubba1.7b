---
title: 50 Website
tags: [index, website, site]
status: in progress
updated: 2026-12-12
path: TrainWebsite
---

The website is the local console for training, serving, chatting, coding and evaluating, and it is the one place a person touches the build.

- [[Pages and API]]: every page, what it shows, and the routes behind it.
- [[Running the Site]]: how to start it, how to stop it, and what it binds.
- [[Site Rebuild Plan]]: what the next site pass replaces. (Planned note; read [[Pages and API]] for the state.)

## The state today

- The old site skeleton is here: `TrainWebsite/app` (server), `TrainWebsite/web` (pages), `TrainWebsite/console.py` (start and stop).
- Measured: 102 API routes in `app/main.py`, and the kept site tests pass ([[Test Run 2026-12-12]]).
- The site is still built around the old export list and the old model names. The rebuild is a separate pass: audit, interface, rebuild, parity, break.
- The vault's rule is the same as the site's: no hidden path, no false "already running", no stale job after a crash.
