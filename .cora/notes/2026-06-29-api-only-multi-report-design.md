# API-Only Multi-Report Research System Design

## Goal

Evolve the current DeepResearch runtime from a single-answer, ReAct-style agent into an API-only, evidence-first research system that:
- always runs the reasoning model through OpenAI-compatible APIs,
- explores more systematically,
- produces richer and more traceable outputs,
- and returns a bundled set of reports in one response rather than a single long answer.

## Product Direction

### Fixed constraints

- Local model serving is out of scope.
- The canonical runtime is API-based only.
- The system should auto-select the best primary report type.
- The user should receive all generated reports together in a single output package.

### Product thesis

The current system is good at producing a single long-form answer after tool use. It is not yet optimized for:
- structured evidence capture,
- source traceability,
- confidence communication,
- audience-aware report shaping,
- or differentiated companion reports.

The new system should act more like a research desk than a raw agent transcript generator.

## Current System Summary

The current runtime centers on:
- `inference/react_agent.py`: ReAct loop for batch inference.
- `inference/research_agent.py`: callable API-facing research wrapper.
- `inference/api_server.py`: FastAPI surface.
- `inference/run_multi_react.py`: batch rollout runner.
- `inference/tool_search.py`, `tool_scholar.py`, `tool_visit.py`, `tool_file.py`, `tool_python.py`: execution tools.

Current limitations:
- duplicate orchestration logic across `react_agent.py` and `research_agent.py`,
- no structured evidence ledger between exploration and synthesis,
- final output optimized for one answer rather than multiple report forms,
- weak source-to-claim traceability,
- no explicit contradiction handling or uncertainty memo generation,
- docs still split between old local-runner and newer API-first flows.

## Target Outcome

For each research query, the system should return a `report bundle` composed from a shared evidence backbone.

### Report bundle taxonomy

1. `Primary report`
Auto-selected from query intent and research complexity.

2. `Executive brief`
Always included. Short, decision-first, top-line summary.

3. `Research dossier`
Included for all non-trivial tasks. Deep narrative, evidence, comparisons, and method.

4. `Source appendix`
Included when external sources or uploaded files are used. Every major claim should be traceable.

5. `Risks and uncertainties memo`
Included when the query is ambiguous, the evidence conflicts, the evidence is sparse, or the topic is time-sensitive.

6. `Action memo`
Included when the user implicitly or explicitly asks for recommendations, operational next steps, prioritization, or strategic direction.

### Adaptive generation rules

- Simple factual query:
  - primary report
  - executive brief

- Normal research query:
  - primary report
  - executive brief
  - research dossier
  - source appendix

- Conflicted or uncertain query:
  - add risks and uncertainties memo

- Strategy, product, operations, or recommendation query:
  - add action memo

Hard cap: no more than 5 reports in the response bundle unless explicitly expanded in a later iteration.

## Architectural Approach

### Chosen approach

Use an `evidence-first report bundle` architecture.

The system performs one strong exploration pass, builds a structured evidence ledger, routes the query to the best primary report type, and generates all companion reports from the same evidence package.

### Why this approach

- Better consistency than fully independent writers.
- Better specialization than deriving everything from one monolithic master report.
- Lower cost than separate end-to-end report generation per report type.
- Better traceability because all reports share the same normalized source graph and claim ledger.

## Proposed Runtime Architecture

### Phase 1: Query profiling

Before tool use, the system should classify the request into a `QuestionProfile` with:
- query type: factual, analytical, comparative, strategic, evaluative, planning,
- audience: general, executive, technical, research,
- time sensitivity,
- expected source breadth,
- risk of ambiguity,
- expected report bundle type.

Outputs:
- report routing hints,
- exploration depth hints,
- memo triggers.

### Phase 2: Exploration planning

Instead of letting the model improvise every search path from scratch, the runtime should build an `ExplorationPlan` with:
- key sub-questions,
- initial search angles,
- source diversity targets,
- contradiction checks,
- recency checks,
- and stop conditions.

The agent can still use ReAct-style tool calls, but the runtime should frame the search more explicitly.

### Phase 3: Tool execution and trace capture

The system should continue to use the existing tools but capture richer structured metadata per step:
- tool name,
- input arguments,
- URLs or file names touched,
- publication date if available,
- extracted evidence,
- summary generated,
- tool latency,
- execution failures,
- and a stable source identifier.

### Phase 4: Evidence ledger construction

After or during exploration, the runtime should normalize all retrieved material into an `EvidenceLedger`.

The ledger should include:
- `SourceRecord`: one per URL or file.
- `EvidenceItem`: claim-bearing snippet extracted from a source.
- `ClaimRecord`: synthesized claim derived from one or more evidence items.
- `ConflictRecord`: disagreement, freshness conflict, or unsupported claim.
- `CoverageRecord`: which sub-questions have enough evidence and which do not.

This ledger becomes the canonical intermediate representation.

### Phase 5: Report routing

A `ReportRouter` should choose:
- primary report type,
- which companion reports to include,
- output ordering,
- report-specific emphasis,
- and any required fallback behavior when evidence is thin.

### Phase 6: Report generation

Each report should be generated from the same evidence ledger, not from raw transcript replay.

Expected reports:
- primary report,
- executive brief,
- research dossier,
- source appendix,
- risks and uncertainties memo,
- action memo when applicable.

### Phase 7: Bundle rendering

The final result should be assembled into a `ReportBundle` object containing:
- metadata,
- primary report,
- companion reports,
- source index,
- confidence and limitations,
- and optional raw research metadata for machine consumers.

## Data Contracts

### Query profile

Recommended fields:
- `query_type`
- `audience`
- `time_sensitivity`
- `decision_required`
- `complexity`
- `bundle_policy`
- `primary_report_type`

### Evidence ledger

Recommended fields:
- `question`
- `sub_questions`
- `sources[]`
- `evidence_items[]`
- `claims[]`
- `conflicts[]`
- `gaps[]`
- `confidence_summary`

### Report bundle

Recommended fields:
- `question`
- `bundle_id`
- `generated_at`
- `primary_report_type`
- `reports[]`
- `source_index[]`
- `confidence`
- `termination_reason`
- `usage`

Each report item should contain:
- `type`
- `title`
- `summary`
- `body_markdown`
- `claim_ids[]`
- `source_ids[]`

## API-Only Normalization

The repo should stop treating local serving as a first-class path.

### Canonical runtime

The canonical runtime becomes:
- `inference/research_agent.py` for orchestration,
- `inference/api_server.py` for serving,
- `inference/run_multi_react.py` or its replacement for batch evaluation using the same API-based agent.

### Local-serving cleanup

The old local model runner path should be downgraded from supported workflow to one of:
- removed,
- or clearly marked deprecated and unsupported.

Preferred choice: remove it from the main docs and runtime path, and keep only a compatibility stub if backward compatibility is required.

### Documentation cleanup

Update:
- `README.md`
- `inference/API_DOCS.md`
- `.env.example`
- runner script docs

so that API-based configuration is the only promoted path.

## Exploration Quality Improvements

### 1. Stronger query decomposition

Add a pre-research pass that turns the user question into:
- explicit sub-questions,
- must-answer criteria,
- and required source categories.

### 2. Source diversity policy

Avoid over-relying on one search provider or one website family.

Target:
- at least two independent sources for major claims,
- clear marking when that is not possible.

### 3. Contradiction detection

When two sources disagree, the system should not quietly average them. It should:
- record the disagreement,
- compare recency and authority,
- explain the conflict in the dossier,
- and surface it in the risks memo.

### 4. Coverage tracking

The system should know which sub-questions are:
- answered,
- partially answered,
- or still weakly supported.

### 5. Structured stopping rules

Stop exploration based on:
- coverage sufficiency,
- diminishing returns,
- source diversity threshold,
- explicit token/time budget,
- or user-configured constraints.

## Report Quality Improvements

### Primary report

Should be the best-fit answer for the user, not just the longest answer.

Needs:
- strong opening,
- direct answer first,
- claim grouping,
- evidence-backed reasoning,
- explicit caveats.

### Executive brief

Needs:
- short length,
- top findings first,
- recommendation or implication when relevant,
- no transcript noise.

### Research dossier

Needs:
- method section,
- evidence organization,
- comparison tables when useful,
- discussion of alternatives,
- explicit gaps.

### Source appendix

Needs:
- stable source numbering,
- URL/file mapping,
- title, date, authority notes,
- claim-to-source traceability.

### Risks and uncertainties memo

Needs:
- confidence level per major conclusion,
- unresolved questions,
- conflicting evidence,
- recency risks,
- known blind spots.

### Action memo

Needs:
- recommended next actions,
- rationale,
- dependency notes,
- and assumptions.

## Streaming Behavior

The current streaming API emits mixed tool and text events. The new system should preserve research transparency while making the report phase explicit.

Recommended event families:
- `status`
- `tool_call`
- `tool_result`
- `coverage_update`
- `report_started`
- `report_chunk`
- `report_completed`
- `bundle_completed`

This allows a UI or caller to show research progress and then the final assembled report package.

## Backward Compatibility

### Batch JSONL outputs

Current evaluation scripts rely on fields like:
- `question`
- `answer`
- `messages`
- `prediction`
- `termination`

To avoid breaking evaluation immediately, batch outputs should keep `prediction` as a plain-text best-answer field while adding:
- `report_bundle`
- `evidence_ledger_summary`
- `source_index`
- `confidence`

This should be a compatibility bridge for at least one migration cycle.

### API responses

Synchronous API can return the full report bundle directly.

Streaming API should end with a machine-readable `bundle_completed` payload containing the same final structure.

## Observability And Analytics

The current runtime prints useful debugging info but lacks a first-class run record. The improved system should capture:
- run id,
- per-tool usage,
- source counts,
- contradiction counts,
- report types emitted,
- termination reason,
- token usage,
- time spent per phase.

These metrics should be available for future evaluation and tuning.

## Testing Strategy

There are currently no formal tests in the repo. This work should introduce a basic but durable test harness.

Minimum coverage should include:
- query profile routing,
- evidence ledger normalization,
- contradiction detection,
- report routing,
- bundle rendering,
- synchronous API response shape,
- streaming final bundle event shape,
- backward-compatible batch output shape.

Use deterministic fixtures instead of live API calls wherever possible.

## Rollout Plan

### Phase 1

API-only cleanup and docs normalization.

### Phase 2

Introduce report domain models and evidence ledger without changing public API shape.

### Phase 3

Generate bundled reports in sync API and batch runner while preserving `prediction`.

### Phase 4

Upgrade streaming API to emit report-aware events.

### Phase 5

Add quality evaluation for report bundle completeness and source traceability.

## Out Of Scope

- Reworking historical `WebAgent/` subprojects.
- Training or fine-tuning models.
- Replacing third-party providers like Tavily or Jina.
- Building a frontend UI in this iteration.
- Turning the system into a browser-automation agent.

## Open Risks

1. Too much report generation could create duplication.
Mitigation: strict report scopes and adaptive trigger rules.

2. Evidence extraction could be noisy.
Mitigation: keep a normalized source record and separate raw evidence from synthesized claims.

3. Evaluation could break if output schema changes too aggressively.
Mitigation: preserve `prediction` during migration.

4. Streaming complexity could grow quickly.
Mitigation: implement sync and batch bundle generation first, then stream report phases.

## File-Level Design Direction

Recommended new package:
- `inference/reporting/`

Recommended package marker:
- `inference/__init__.py` to normalize package-style imports and make `python -m inference.api_server` the canonical launch form.

Recommended modules:
- `models.py`: dataclasses or Pydantic models for profile, ledger, claims, reports, bundles.
- `query_profile.py`: query classification and report routing hints.
- `exploration_policy.py`: source diversity, contradiction checks, stop conditions.
- `evidence_ledger.py`: normalization from tool traces into sources, evidence, claims, conflicts, gaps.
- `report_router.py`: choose primary and companion report set.
- `report_writer.py`: report-specific prompts and generation.
- `bundle_renderer.py`: final assembly into API and batch-friendly shapes.
- `citation_formatter.py`: stable source numbering and appendix formatting.
- `confidence.py`: confidence and risk memo helpers.

Existing files to consolidate around:
- `inference/research_agent.py`: make canonical orchestration layer.
- `inference/api_server.py`: expose bundle response and streaming events.
- `inference/run_multi_react.py`: reuse the canonical orchestration path for batch jobs.
- `inference/react_agent.py`: either reduce to a thin compatibility wrapper or retire.

## Decision Summary

The right target state is:
- API-only runtime,
- evidence-first architecture,
- adaptive multi-report generation,
- all reports delivered together,
- one canonical research orchestration path,
- and migration-safe compatibility for existing evaluation flows.
