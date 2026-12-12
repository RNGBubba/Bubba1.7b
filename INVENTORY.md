# Inventory: what moved from E:\BubbaAI, and why

One line of reason per rule. The exact file list is in `inventory.json`, one entry per file, and
`git ls-files` must match it. Nothing here was copied because it was there.

- Files in the old folder: **5,713** (measured 2026-12-12, `find` excluding `.git`, `.venv`, caches and the big stores).
- Files copied: **236** (measured, `inventory.json`).
- Files present: **234**; removed after the copy: **2**, each named below.
- Rule groups: **36**.

## Copied, with the reason

### the site tests that still match the kept code

Files: **54**

- `TrainWebsite/tests/_lock_holder.py`
- `TrainWebsite/tests/_status_writer.py`
- `TrainWebsite/tests/conftest.py`
- `TrainWebsite/tests/test_atomic_write.py`
- `TrainWebsite/tests/test_chat_model.py`
- `TrainWebsite/tests/test_chat_page.py`
- `TrainWebsite/tests/test_chat_view.py`
- `TrainWebsite/tests/test_code_page.py`
- `TrainWebsite/tests/test_codeview.py`
- `TrainWebsite/tests/test_contract.py`
- `TrainWebsite/tests/test_data_tools.py`
- `TrainWebsite/tests/test_datasets.py`
- `TrainWebsite/tests/test_datasets_errors.py`
- `TrainWebsite/tests/test_estimate.py`
- `TrainWebsite/tests/test_eval_page.py`
- `TrainWebsite/tests/test_evalscope.py`
- `TrainWebsite/tests/test_expert_lora.py`
- `TrainWebsite/tests/test_export_base_roots.py`
- `TrainWebsite/tests/test_export_log.py`
- `TrainWebsite/tests/test_fixed_eval.py`
- `TrainWebsite/tests/test_guards.py`
- `TrainWebsite/tests/test_internals_api.py`
- `TrainWebsite/tests/test_internals_cancel.py`
- `TrainWebsite/tests/test_internals_history_api.py`
- `TrainWebsite/tests/test_internals_jobs.py`
- `TrainWebsite/tests/test_internals_jspace_api.py`
- `TrainWebsite/tests/test_internals_rag_api.py`
- `TrainWebsite/tests/test_internals_rag_cancel.py`
- `TrainWebsite/tests/test_internals_rag_trace.py`
- `TrainWebsite/tests/test_internals_store.py`
- `TrainWebsite/tests/test_jobs_app.py`
- `TrainWebsite/tests/test_kv_precision.py`
- `TrainWebsite/tests/test_llamacpp_engine.py`
- `TrainWebsite/tests/test_local_datasets.py`
- `TrainWebsite/tests/test_logits_keep.py`
- `TrainWebsite/tests/test_merge_loop.py`
- `TrainWebsite/tests/test_merge_safety.py`
- `TrainWebsite/tests/test_model_notes.py`
- `TrainWebsite/tests/test_models.py`
- `TrainWebsite/tests/test_overview.py`
- `TrainWebsite/tests/test_paths_guard.py`
- `TrainWebsite/tests/test_project_graph.py`
- `TrainWebsite/tests/test_run_form_controls.py`
- `TrainWebsite/tests/test_runs_delete.py`
- `TrainWebsite/tests/test_serving_context.py`
- `TrainWebsite/tests/test_serving_page.py`
- `TrainWebsite/tests/test_shared_paths.py`
- `TrainWebsite/tests/test_snapshots.py`
- `TrainWebsite/tests/test_startup.py`
- `TrainWebsite/tests/test_status_lock.py`
- `TrainWebsite/tests/test_theme.py`
- `TrainWebsite/tests/test_train_guard.py`
- `TrainWebsite/tests/test_trainer_signals.py`
- `TrainWebsite/tests/test_v2_model.py`

### the kept library tests: memory, graph, J-space, serving, tokenizer, site links

Files: **37**

- `tests/conftest.py`
- `tests/test_api_links.py`
- `tests/test_backup.py`
- `tests/test_compression.py`
- `tests/test_data_programme.py`
- `tests/test_entry_points.py`
- `tests/test_evaluation.py`
- `tests/test_gnn.py`
- `tests/test_graph_lows.py`
- `tests/test_graph_temporal.py`
- `tests/test_graphrag.py`
- `tests/test_hf_datasets.py`
- `tests/test_jspace_lows.py`
- `tests/test_logging.py`
- `tests/test_mcp.py`
- `tests/test_memory.py`
- `tests/test_memory_durability.py`
- `tests/test_memory_index.py`
- `tests/test_memory_integrity.py`
- `tests/test_memory_lows.py`
- `tests/test_memory_rows.py`
- `tests/test_reaudit_fixes.py`
- `tests/test_runtime_links.py`
- `tests/test_secrets_hygiene.py`
- `tests/test_serving.py`
- `tests/test_serving_backend.py`
- `tests/test_serving_bind.py`
- `tests/test_serving_concurrency.py`
- `tests/test_serving_kv.py`
- `tests/test_serving_kv_unit.py`
- `tests/test_serving_stream.py`
- `tests/test_serving_stream_backend.py`
- `tests/test_shard_retire.py`
- `tests/test_store_guard.py`
- `tests/test_tokenizer.py`
- `tests/test_tool_calls.py`
- `tests/test_web_routing.py`

### memory, graph, J-space, router and workspace: the cognitive wrapper the new build runs beside the base

Files: **34**

- `bubba/cognition/__init__.py`
- `bubba/cognition/cognitive_router.py`
- `bubba/cognition/compression.py`
- `bubba/cognition/gnn.py`
- `bubba/cognition/jspace/__init__.py`
- `bubba/cognition/jspace/hooks.py`
- `bubba/cognition/jspace/interventions.py`
- `bubba/cognition/jspace/jacobian.py`
- `bubba/cognition/jspace/lens.py`
- `bubba/cognition/memory/__init__.py`
- `bubba/cognition/memory/api.py`
- `bubba/cognition/memory/bench.py`
- `bubba/cognition/memory/cli.py`
- `bubba/cognition/memory/config.py`
- `bubba/cognition/memory/consolidation.py`
- `bubba/cognition/memory/contradictions.py`
- `bubba/cognition/memory/daemon.py`
- `bubba/cognition/memory/db.py`
- `bubba/cognition/memory/dedupe.py`
- `bubba/cognition/memory/embeddings.py`
- `bubba/cognition/memory/graph.py`
- `bubba/cognition/memory/graphrag.py`
- `bubba/cognition/memory/guard.py`
- `bubba/cognition/memory/integrity.py`
- `bubba/cognition/memory/lexical.py`
- `bubba/cognition/memory/mcp_server.py`
- `bubba/cognition/memory/normalize.py`
- `bubba/cognition/memory/raw_store.py`
- `bubba/cognition/memory/records.py`
- `bubba/cognition/memory/retrieval.py`
- `bubba/cognition/memory/schema.sql`
- `bubba/cognition/memory/vault_mirror.py`
- `bubba/cognition/runtime.py`
- `bubba/cognition/workspace.py`

### the site's server: pages, jobs, datasets, serving, chat, eval

Files: **28**

- `TrainWebsite/app/__init__.py`
- `TrainWebsite/app/atomicio.py`
- `TrainWebsite/app/chat.py`
- `TrainWebsite/app/chatview.py`
- `TrainWebsite/app/codeguard.py`
- `TrainWebsite/app/codetask.py`
- `TrainWebsite/app/codeview.py`
- `TrainWebsite/app/config.py`
- `TrainWebsite/app/datasets.py`
- `TrainWebsite/app/estimate.py`
- `TrainWebsite/app/evalpage.py`
- `TrainWebsite/app/evalscope.py`
- `TrainWebsite/app/fixed_eval.py`
- `TrainWebsite/app/history.py`
- `TrainWebsite/app/internals.py`
- `TrainWebsite/app/jobs.py`
- `TrainWebsite/app/llamacpp.py`
- `TrainWebsite/app/locations.py`
- `TrainWebsite/app/lockfile.py`
- `TrainWebsite/app/main.py`
- `TrainWebsite/app/metrics.py`
- `TrainWebsite/app/modelnames.py`
- `TrainWebsite/app/modelnotes.py`
- `TrainWebsite/app/overview.py`
- `TrainWebsite/app/runform.py`
- `TrainWebsite/app/schemas.py`
- `TrainWebsite/app/serving.py`
- `TrainWebsite/app/snapshots.py`

### the site skeleton: pages, CSS, JS and the vendored graph library

Files: **15**

- `TrainWebsite/web/app.js`
- `TrainWebsite/web/chat.css`
- `TrainWebsite/web/code.css`
- `TrainWebsite/web/code.js`
- `TrainWebsite/web/eval.css`
- `TrainWebsite/web/eval.html`
- `TrainWebsite/web/eval.js`
- `TrainWebsite/web/index.html`
- `TrainWebsite/web/internals.html`
- `TrainWebsite/web/internals.js`
- `TrainWebsite/web/overview.css`
- `TrainWebsite/web/snapshots.css`
- `TrainWebsite/web/styles.css`
- `TrainWebsite/web/theme.css`
- `TrainWebsite/web/vendor/cytoscape.min.js`

### the trainer core: loop, LoRA, export, data, doctor, internals, trace

Files: **13**

- `TrainWebsite/trainer/checkbase.py`
- `TrainWebsite/trainer/compat.py`
- `TrainWebsite/trainer/data.py`
- `TrainWebsite/trainer/doctor.py`
- `TrainWebsite/trainer/expert_kernel.py`
- `TrainWebsite/trainer/export.py`
- `TrainWebsite/trainer/internals.py`
- `TrainWebsite/trainer/lora.py`
- `TrainWebsite/trainer/memory_limit.py`
- `TrainWebsite/trainer/merge_stream.py`
- `TrainWebsite/trainer/pretokenize.py`
- `TrainWebsite/trainer/rag_trace.py`
- `TrainWebsite/trainer/train.py`

### the mix build, measure and backup scripts the new build needs

Files: **11**

- `scripts/_bootstrap.py`
- `scripts/backup_memory.py`
- `scripts/backup_workspace.py`
- `scripts/build_mix_sample.py`
- `scripts/build_mix_v2.py`
- `scripts/check_eval_set.py`
- `scripts/make_eval_set.py`
- `scripts/measure_mix.py`
- `scripts/run_eval.py`
- `scripts/run_evaluation.py`
- `scripts/serve_model.py`

### the serving wrapper: the HTTP server the site and the model talk to

Files: **10**

- `bubba/serving/__init__.py`
- `bubba/serving/__main__.py`
- `bubba/serving/backend.py`
- `bubba/serving/kv.py`
- `bubba/serving/names.py`
- `bubba/serving/prompts.py`
- `bubba/serving/quant.py`
- `bubba/serving/server.py`
- `bubba/serving/smoke.py`
- `bubba/serving/stream.py`

### the trainer-side path reader and data split helpers

Files: **4**

- `TrainWebsite/common/__init__.py`
- `TrainWebsite/common/local_data.py`
- `TrainWebsite/common/paths.py`
- `TrainWebsite/common/splits.py`

### the data loader and mix pipeline the build scripts drive

Files: **3**

- `bubba/data_pipeline/__init__.py`
- `bubba/data_pipeline/__main__.py`
- `bubba/data_pipeline/pipeline.py`

### the evaluation harness

Files: **2**

- `bubba/evaluation/__init__.py`
- `bubba/evaluation/harness.py`

### chat rendering and tool-call stop strings; the serving wrapper imports it

Files: **1**

- `bubba/tokenizer/__init__.py`

### logging setup the serving wrapper imports

Files: **1**

- `bubba/log.py`

### near-duplicate index the data pipeline imports

Files: **1**

- `bubba/minhash.py`

### one-time environment and CUDA check

Files: **1**

- `TrainWebsite/setup.ps1`

### package marker for bubba.training

Files: **1**

- `bubba/training/__init__.py`

### package version and docstring

Files: **1**

- `bubba/__init__.py`

### parquet shard reader and writer; the mix builder imports it

Files: **1**

- `bubba/training/data.py`

### retires an old vector shard; the memory tests run it in a dry run

Files: **1**

- `scripts/retire_embedder_shard.py`

### shared file, hash and JSON helpers

Files: **1**

- `bubba/util.py`

### start, status and stop for the site server

Files: **1**

- `TrainWebsite/console.py`

### starts the site on 127.0.0.1:8765

Files: **1**

- `TrainWebsite/start.ps1`

### the 1.2004B-token mix contract

Files: **1**

- `configs/mix-v2.json`

### the 22T token goal for the LFM3 base, with its two sources

Files: **1**

- `configs/training-target.json`

### the EvalScope bench driver the eval page reads

Files: **1**

- `scripts/evalscope_bench.py`

### the dataset catalogue the site shows

Files: **1**

- `configs/hf_datasets.json`

### the family table the evaluation harness imports

Files: **1**

- `bubba/modeling/families.py`

### the first-pass mix the builder reads

Files: **1**

- `configs/data-mix-120m.json`

### the internal contract for the site API and disk layout

Files: **1**

- `TrainWebsite/CONTRACT.md`

### the memory CLI front end; the bubba-memory console script imports it

Files: **1**

- `bubba/cli.py`

### the mix plan that build_mix_v2.py follows

Files: **1**

- `plans/bubba-mix-v2.md`

### the pinned environment the kept tests ran on

Files: **1**

- `TrainWebsite/requirements.txt`

### the plan-feasibility table the cognitive router imports; pure Python

Files: **1**

- `bubba/modeling/router.py`

### token budgets the memory config and the router table import

Files: **1**

- `bubba/budgets.py`

### tool-call parsing the serving wrapper imports

Files: **1**

- `bubba/tool_calls.py`

### tool-row rendering that build_mix_v2.py imports

Files: **1**

- `scripts/tool_rows.py`

## Left behind, with the reason

- `bubba/modeling/ (except families.py and router.py)`: the old 1.785B custom decoder; LFM3 is loaded from Hugging Face. The two pure-Python tables moved because the eval harness and the cognitive router import them.
- `bubba/release_manifest.py`: counts the old 19-family sidecar tree; the LFM3 release comes in a later pass
- `bubba/config.py (old content)`: old model presets CORE_1_785B, CORE_154M, CORE_V2, CORE_V3; only ProjectPaths moved
- `TrainWebsite/app/internals.py`: the J-Space page server; it is kept in the skeleton, and the page it serves is rebuilt in the site pass
- `tests/test_architecture.py, test_cognition.py, test_cognition_pipe.py, test_config.py, test_config_single_source.py, test_jspace.py, test_jspace_progress.py, test_model_fixes.py, test_moe_layer.py, test_moe_fast_forward.py, test_phase5_honesty.py, test_static_kv_cache.py, test_static_kv_cache_is_opt_in.py, test_v2.py`: import bubba.modeling, the old decoder; not part of the LFM3 build
- `tests/test_export_gguf.py, test_gguf_answers.py, test_jobs.py, test_lock.py, test_release_manifest.py, test_return_contract_rows.py, test_token_cache_interleave.py, test_tool_rows.py, test_untested_modules.py`: bound to old exports, old reports or old data rows
- `bubba/__main__.py`: runs bubba.cli, which drives the old model's commands; left behind with it
- `tests/test_docs.py`: checks the old docs tree that the vault replaces
- `TrainWebsite/tests/test_internals_capture.py, test_phase4.py`: build a tiny model from the old ModelConfig
- `TrainWebsite/data/, runs/, exports/, logs/, doctor.json`: live state and run history of the old site
- `configs/architecture*.json, core*.json, bubba-3b*.json, long-256k.json, model-names.json, paths.json (old content)`: geometry, names and paths written for the old base
- `docs/`: old-base documents; the vault replaces them, written fresh
- `audit/, reports/, snapshots/, store/, vault/, data/, exports/, checkpoints/, inbox/, tools/, cache/, .cache/, .hf-cache/, .venv*, unsloth_compiled_cache/`: artifacts, weights, data, private notes and caches
- `.github/workflows`: CI for the old repo; a public repo is not approved yet
- `LICENSE`: the licence choice needs mrbubba's yes
- `README.md, MODEL_CARD.md, NOTICE, CHANGELOG.md, HANDOFF.md, NextSteps.md, TRAINING_RECOMMENDATION.md, TrainWebsiteExpansion.md, BUBBA_CUSTOM_256K_BLUEPRINT.md`: written about the old base and the old plan
- `Start-TrainWebsite.cmd`: the old root launcher; TrainWebsite/start.ps1 is the kept start path
- `.ruff.toml, .gitattributes, .coverage, .memory-pass.json, .vault-sync.json`: old-repo tool state; not needed by the new build

## Removed after the copy, with the reason

- `TrainWebsite/tests/test_v2_model.py`: removed whole: every test named or loaded the old v2 export
- `tests/test_hf_datasets.py`: removed at collection: it imports scripts/hf_datasets.py, an old download tool that stayed behind
- `tests/test_serving.py (2 functions)`: removed: they asserted the old model-names table and old ids
- `TrainWebsite/tests/test_serving_page.py (3 functions)`: removed: they asserted the old model-names table and old ids
- `tests/test_graph_temporal.py (1 function)`: removed: it read scripts/seed_memory.py and the old CORE geometry
- `tests/test_memory_rows.py (1 function)`: removed: it loaded the old bubba-7b-a1b-0125 export tokenizer
- `tests/test_runtime_links.py (1 function)`: removed: it required scripts/probe_models.py, an old-model probe that stayed behind
- `tests/test_reaudit_fixes.py (1 case)`: removed: the case read tests/test_config_single_source.py, an old-base test that stayed behind

## Unclear, so left behind

- `TrainWebsite/docs/`: site notes that may describe the rebuilt pages; left behind, the vault is written fresh
- `TrainWebsite/README.md`: describes the old site and base; left behind
- `TrainWebsite/doctor.json, server-test.log`: last local run state
- `plans/ (other than bubba-mix-v2.md)`: only one plan file existed
- `configs/hf_datasets.json`: kept, but the licences are copied from the old card tags and not re-verified this pass

## What the gate checks

- Every copied file is in `inventory.json` and has a rule.
- Every kept test passes, or is listed as open with the reason.
- No file from the old folder sits in the new folder without a line here.
