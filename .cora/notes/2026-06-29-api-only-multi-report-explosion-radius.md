# API-Only Multi-Report System Explosion Radius

## Purpose

This note maps the blast radius of the planned changes, identifies which files are directly affected, and explains what could break if the migration is done carelessly.

## Scope Summary

This work affects five layers at once:
- runtime orchestration,
- output schemas,
- API behavior,
- documentation and operator workflow,
- and evaluation compatibility.

It does not require touching the historical `WebAgent/` or `Agent/` research subtrees except for possible documentation references.

## Highest-Risk Areas

### 1. Runtime duplication between `react_agent.py` and `research_agent.py`

Why it matters:
- There are currently two overlapping orchestration paths.
- If multi-report logic lands in only one path, batch mode and API mode will diverge.

Files affected:
- `inference/react_agent.py`
- `inference/research_agent.py`
- `inference/run_multi_react.py`

Failure modes:
- API responses support report bundles, but batch JSONL does not.
- Behavior drift in termination handling.
- Duplicate bugs and duplicated future changes.

Mitigation:
- Make `research_agent.py` the canonical runtime.
- Route batch execution through the same orchestration API.
- Leave `react_agent.py` as a thin wrapper or retire it.

### 2. Output schema changes

Why it matters:
- Existing evaluation code expects `prediction`, `messages`, and `termination`.

Files affected:
- `inference/run_multi_react.py`
- `inference/research_agent.py`
- `evaluation/evaluate_deepsearch_official.py`
- `evaluation/evaluate_hle_official.py`

Failure modes:
- Evaluators crash when bundle fields replace or reshape `prediction`.
- Historical result readers can no longer process rollout files.

Mitigation:
- Keep `prediction` during migration.
- Add bundle fields in an additive way.
- Update evaluators later to understand richer metadata.

### 3. API contract changes

Why it matters:
- The current FastAPI surface is simple and event-stream oriented.
- Multi-report bundles and new event types can break consumers.

Files affected:
- `inference/api_server.py`
- `inference/API_DOCS.md`

Failure modes:
- Sync endpoint returns unexpected payload shape.
- Streaming clients only understand `text` and `tool` events.

Mitigation:
- Preserve current event families during migration.
- Add bundle events at the end of streams.
- Version response shape if needed.

### 4. API-only workflow migration

Why it matters:
- The repo currently advertises both API and local-serving paths.
- Mixed messaging creates setup confusion and stale instructions.

Files affected:
- `README.md`
- `.env.example`
- `inference/__init__.py`
- `inference/run_cloud_infer.sh`
- `inference/run_cloud_infer.ps1`
- `inference/run_react_infer.sh`
- `inference/API_DOCS.md`

Failure modes:
- Users follow the wrong setup path.
- Docs contradict the supported runtime model.
- Port and environment variable drift persists.

Mitigation:
- Declare API-only as canonical.
- Remove or deprecate local runner docs.
- Align docs with actual runtime defaults.

## File-by-File Impact Map

## Root files

### `README.md`

Change type:
- major documentation rewrite in quick start, architecture summary, and runtime guidance.

Needed changes:
- make API-only setup canonical,
- describe report bundle outputs,
- clarify sync vs streaming behavior,
- explain compatibility fields in JSONL outputs.

Risk:
- medium.

### `.env.example`

Change type:
- medium configuration cleanup.

Needed changes:
- remove or demote local-serving assumptions,
- group variables by research, tools, report generation, and observability,
- document any new bundle or verbosity options.

Risk:
- low to medium.

### `requirements.txt`

Change type:
- likely small additions for test harness or schema helpers.

Needed changes:
- possible `pytest`, `pytest-asyncio`, `httpx` test helpers if kept in the main file,
- or keep runtime requirements untouched and introduce `requirements-dev.txt`.

Risk:
- medium if dependency sprawl is not controlled.

## Inference runtime files

### `inference/research_agent.py`

Change type:
- major refactor.

Needed changes:
- add query profiling,
- add exploration planning hooks,
- collect source and evidence metadata,
- build evidence ledger,
- generate report bundle,
- keep backward-compatible single-answer fields.

Risk:
- high.

### `inference/react_agent.py`

Change type:
- deprecation, reduction, or retirement.

Needed changes:
- decide whether to remove or wrap the canonical orchestration path.

Risk:
- high because this file is still used by batch inference today.

### `inference/run_multi_react.py`

Change type:
- medium to major refactor.

Needed changes:
- stop calling legacy-only orchestration directly,
- write additive bundle metadata into JSONL outputs,
- preserve existing evaluation-critical fields.

Risk:
- high because batch output is the evaluation bridge.

### `inference/api_server.py`

Change type:
- major endpoint and response shaping update.

Needed changes:
- sync endpoint returns report bundle,
- streaming endpoint emits progress plus final bundle,
- response models become report-aware.

Risk:
- high.

### `inference/API_DOCS.md`

Change type:
- major rewrite.

Needed changes:
- fix port and endpoint behavior,
- document bundle schemas,
- document streaming event families,
- remove stale local assumptions.

Risk:
- medium.

### `inference/prompt.py`

Change type:
- medium prompt redesign.

Needed changes:
- keep tool call contract,
- strengthen exploration expectations,
- possibly split prompts into exploration, synthesis, and report-generation prompts.

Risk:
- medium to high because prompt regressions affect the whole system.

## Tool files

### `inference/tool_search.py`
### `inference/tool_scholar.py`
### `inference/tool_visit.py`
### `inference/tool_file.py`
### `inference/tool_python.py`

Change type:
- mostly metadata enrichment, not core functional rewrites.

Needed changes:
- standardized source IDs,
- normalized metadata payloads,
- better structured return wrappers where feasible,
- maintain human-readable output for current agent flow.

Risk:
- medium because these tools are shared foundations.

### `inference/file_tools/*`

Change type:
- low to medium.

Needed changes:
- likely only when attaching parser metadata into source records.

Risk:
- medium if file parser return shapes are altered too aggressively.

## Evaluation files

### `evaluation/evaluate_deepsearch_official.py`

Change type:
- medium.

Needed changes:
- allow richer outputs without breaking the current scoring path,
- optionally capture bundle-level metrics later.

Risk:
- medium to high because this is the regression line for research quality.

### `evaluation/evaluate_hle_official.py`

Change type:
- low to medium.

Needed changes:
- mostly compatibility if `prediction` remains stable.

Risk:
- medium.

### `evaluation/README.md`

Change type:
- major cleanup.

Needed changes:
- remove stale script references,
- explain how bundle-era outputs are evaluated.

Risk:
- low, but important for operator trust.

## New files and packages

Recommended new package:
- `inference/reporting/`

Expected files:
- `__init__.py`
- `models.py`
- `query_profile.py`
- `exploration_policy.py`
- `evidence_ledger.py`
- `report_router.py`
- `report_writer.py`
- `bundle_renderer.py`
- `citation_formatter.py`
- `confidence.py`
- `prompts.py`

Risk:
- low individually,
- high collectively if boundaries are unclear.

## Test Surface Explosion

There is no existing automated test harness, so introducing changes without tests would be fragile.

New test surface should cover:
- query classification,
- report routing,
- evidence normalization,
- contradiction detection,
- bundle assembly,
- API sync response,
- API stream completion event,
- batch JSONL compatibility,
- docs examples or sample payload snapshots.

Recommended new paths:
- `tests/inference/test_query_profile.py`
- `tests/inference/test_evidence_ledger.py`
- `tests/inference/test_report_router.py`
- `tests/inference/test_bundle_renderer.py`
- `tests/inference/test_research_agent.py`
- `tests/inference/test_api_server.py`

## Compatibility Rules That Must Not Be Broken

1. Existing batch consumers must still find `prediction`.
2. Tool-use transcripts should remain available at least during migration.
3. Sync API should still answer one request with one final terminal payload.
4. Streaming API should still be readable by simple NDJSON consumers.
5. Docs must stop contradicting runtime behavior.

## Recommended Migration Order

1. Fix docs and declare API-only support.
2. Introduce reporting package and tests without changing public behavior.
3. Make `research_agent.py` emit bundle-aware internal structures.
4. Wire sync API to return bundles.
5. Wire batch runner to emit additive bundle metadata.
6. Upgrade streaming API.
7. Update evaluation and docs to understand the new normal.

## Areas Explicitly Not In Blast Radius

These should not be refactored during this project unless an unexpected dependency appears:
- `WebAgent/`
- `Agent/`
- paper asset directories under `assets/`
- historical benchmark assets unrelated to the runtime.

## Final Assessment

The true blast radius is not just “add better reports.”

It is:
- a runtime consolidation project,
- a schema migration project,
- a docs cleanup project,
- and a quality/traceability upgrade.

That is manageable if the work is sequenced carefully and compatibility is preserved during the migration window.
