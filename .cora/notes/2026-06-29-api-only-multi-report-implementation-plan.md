# API-Only Multi-Report Research System Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convert DeepResearch into an API-only, evidence-first research system that produces bundled multi-report outputs with stronger source traceability and backward-compatible batch artifacts.

**Architecture:** Make `inference/research_agent.py` the canonical orchestration path, add a focused `inference/reporting/` package for query profiling, evidence normalization, routing, and bundle rendering, then connect sync API, streaming API, and batch runner to the same report bundle pipeline while preserving `prediction` for existing evaluators.

**Tech Stack:** Python 3.10+, FastAPI, OpenAI-compatible APIs, qwen-agent tool layer, JSONL batch outputs, pytest, pytest-asyncio, requests/httpx test clients.

---

## File Structure

### Existing files to modify
- `README.md`
- `.env.example`
- `inference/run_cloud_infer.sh`
- `inference/run_cloud_infer.ps1`
- `inference/research_agent.py`
- `inference/api_server.py`
- `inference/run_multi_react.py`
- `inference/react_agent.py`
- `inference/prompt.py`
- `inference/API_DOCS.md`
- `evaluation/evaluate_deepsearch_official.py`
- `evaluation/evaluate_hle_official.py`
- `evaluation/README.md`

### New runtime files to create
- `inference/__init__.py`
- `inference/reporting/__init__.py`
- `inference/reporting/models.py`
- `inference/reporting/query_profile.py`
- `inference/reporting/evidence_ledger.py`
- `inference/reporting/report_router.py`
- `inference/reporting/bundle_renderer.py`
- `inference/reporting/confidence.py`
- `inference/reporting/prompts.py`

### New test files to create
- `tests/inference/test_query_profile.py`
- `tests/inference/test_evidence_ledger.py`
- `tests/inference/test_report_router.py`
- `tests/inference/test_bundle_renderer.py`
- `tests/inference/test_research_agent.py`
- `tests/inference/test_api_server.py`

### Responsibility split
- `research_agent.py`: orchestration only.
- `reporting/models.py`: shared data models.
- `reporting/query_profile.py`: classify question and desired bundle.
- `reporting/evidence_ledger.py`: build normalized evidence ledger from tool traces.
- `reporting/report_router.py`: choose primary report and companion reports.
- `reporting/bundle_renderer.py`: shape final API and batch outputs.
- `reporting/confidence.py`: risks and uncertainty helpers.
- `api_server.py`: transport layer only.
- `run_multi_react.py`: batch execution and artifact writing only.

### Task 1: Establish API-Only Baseline And Test Harness

**Files:**
- Modify: `README.md`
- Modify: `.env.example`
- Modify: `inference/API_DOCS.md`
- Modify: `evaluation/README.md`
- Create: `requirements-dev.txt`
- Create: `inference/__init__.py`
- Create: `tests/inference/__init__.py`

- [ ] **Step 1: Add the test dependencies**

```text
pytest==8.3.5
pytest-asyncio==0.25.3
httpx==0.28.1
```

- [ ] **Step 2: Install and verify the test toolchain**

Run: `python -m pip install -r requirements-dev.txt`
Expected: install completes without dependency conflicts.

- [ ] **Step 3: Create the test package marker**

```python
# tests/inference/__init__.py
"""Inference test package."""
```

- [ ] **Step 4: Rewrite docs to make API-only support explicit**

```md
## Quick Start

DeepResearch now assumes an API-only runtime.

1. Copy `.env.example` to `.env`.
2. Configure `MAIN_MODEL_BASE_URL`, `MAIN_MODEL_API_KEY`, and `MAIN_MODEL_NAME`.
3. Run `python -m inference.api_server` for service mode or `bash inference/run_cloud_infer.sh` for batch mode.

Local model serving scripts are deprecated and are not part of the supported workflow.
```

- [ ] **Step 5: Normalize launch scripts to package execution**

```bash
# inference/run_cloud_infer.sh
python -u -m inference.run_multi_react \
    --dataset "$DATASET" \
    --output "$OUTPUT_PATH" \
    --max_workers ${MAX_WORKERS:-20} \
    --model "${MAIN_MODEL_NAME}" \
    --temperature ${TEMPERATURE:-0.6} \
    --presence_penalty ${PRESENCE_PENALTY:-1.1} \
    --roll_out_count ${ROLLOUT_COUNT:-3}
```

```powershell
# inference/run_cloud_infer.ps1
python -u -m inference.run_multi_react `
    --dataset "$Dataset" `
    --output "$OutputPath" `
    --max_workers $MaxWorkers `
    --model "$MainModelName" `
    --temperature $Temperature `
    --presence_penalty $PresencePenalty `
    --roll_out_count $RolloutCount
```

- [ ] **Step 6: Run a docs and script sanity pass**

Run: `python -m pytest tests/inference -q`
Expected: `no tests ran` or an empty collection until later tasks add tests.

- [ ] **Step 7: Add the package marker for import consistency**

```python
# inference/__init__.py
"""DeepResearch inference package."""
```

- [ ] **Step 8: Commit**

```bash
git add README.md .env.example inference/API_DOCS.md evaluation/README.md inference/run_cloud_infer.sh inference/run_cloud_infer.ps1 requirements-dev.txt inference/__init__.py tests/inference/__init__.py
git commit -m "docs: normalize api-only runtime guidance"
```

### Task 2: Introduce Report Domain Models

**Files:**
- Create: `inference/reporting/__init__.py`
- Create: `inference/reporting/models.py`
- Create: `tests/inference/test_query_profile.py`

- [ ] **Step 1: Write the failing model and profile tests**

```python
# tests/inference/test_query_profile.py
from inference.reporting.models import QueryProfile, ReportType


def test_query_profile_defaults_to_bundle_policy():
    profile = QueryProfile(
        query_type="analytical",
        audience="general",
        complexity="moderate",
        primary_report_type=ReportType.PRIMARY_ANALYST,
    )

    assert profile.bundle_policy == "adaptive"
    assert profile.primary_report_type == ReportType.PRIMARY_ANALYST
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/inference/test_query_profile.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'inference.reporting'`.

- [ ] **Step 3: Create the reporting package marker**

```python
# inference/reporting/__init__.py
"""Reporting domain models and helpers for DeepResearch."""
```

- [ ] **Step 4: Implement the core models**

```python
# inference/reporting/models.py
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


class ReportType(str, Enum):
    PRIMARY_ANALYST = "primary_analyst"
    EXECUTIVE_BRIEF = "executive_brief"
    RESEARCH_DOSSIER = "research_dossier"
    SOURCE_APPENDIX = "source_appendix"
    RISKS_MEMO = "risks_memo"
    ACTION_MEMO = "action_memo"


@dataclass
class QueryProfile:
    query_type: str
    audience: str
    complexity: str
    primary_report_type: ReportType
    bundle_policy: str = "adaptive"
    decision_required: bool = False
    time_sensitivity: str = "normal"


@dataclass
class SourceRecord:
    source_id: str
    title: str
    locator: str
    source_type: str
    published_at: Optional[str] = None


@dataclass
class ReportSection:
    report_type: ReportType
    title: str
    summary: str
    body_markdown: str
    source_ids: List[str] = field(default_factory=list)
```

- [ ] **Step 5: Run the test to verify it passes**

Run: `python -m pytest tests/inference/test_query_profile.py -v`
Expected: PASS with 1 collected test.

- [ ] **Step 6: Commit**

```bash
git add inference/reporting/__init__.py inference/reporting/models.py tests/inference/test_query_profile.py
git commit -m "feat: add report domain models"
```

### Task 3: Add Query Profiling And Report Routing

**Files:**
- Create: `inference/reporting/query_profile.py`
- Create: `inference/reporting/report_router.py`
- Modify: `tests/inference/test_query_profile.py`
- Create: `tests/inference/test_report_router.py`

- [ ] **Step 1: Write the failing routing tests**

```python
# tests/inference/test_report_router.py
from inference.reporting.query_profile import build_query_profile
from inference.reporting.report_router import select_report_types
from inference.reporting.models import ReportType


def test_strategy_query_gets_action_memo():
    profile = build_query_profile("What should our company do next in the AI browser market?")
    reports = select_report_types(profile)

    assert ReportType.EXECUTIVE_BRIEF in reports
    assert ReportType.ACTION_MEMO in reports


def test_simple_query_stays_small():
    profile = build_query_profile("What is the capital of France?")
    reports = select_report_types(profile)

    assert reports == [ReportType.PRIMARY_ANALYST, ReportType.EXECUTIVE_BRIEF]
```

- [ ] **Step 2: Run tests to verify failure**

Run: `python -m pytest tests/inference/test_report_router.py -v`
Expected: FAIL with missing module errors.

- [ ] **Step 3: Implement the query profiler**

```python
# inference/reporting/query_profile.py
from inference.reporting.models import QueryProfile, ReportType


def build_query_profile(question: str) -> QueryProfile:
    lowered = question.lower()
    decision_required = any(token in lowered for token in ["should", "recommend", "plan", "strategy"])
    simple_fact = lowered.startswith("what is ") or lowered.startswith("who is ")

    if simple_fact:
        return QueryProfile(
            query_type="factual",
            audience="general",
            complexity="simple",
            primary_report_type=ReportType.PRIMARY_ANALYST,
        )

    return QueryProfile(
        query_type="strategic" if decision_required else "analytical",
        audience="general",
        complexity="complex" if decision_required else "moderate",
        decision_required=decision_required,
        primary_report_type=ReportType.PRIMARY_ANALYST,
    )
```

- [ ] **Step 4: Implement the report router**

```python
# inference/reporting/report_router.py
from inference.reporting.models import QueryProfile, ReportType


def select_report_types(profile: QueryProfile) -> list[ReportType]:
    reports = [ReportType.PRIMARY_ANALYST, ReportType.EXECUTIVE_BRIEF]

    if profile.complexity != "simple":
        reports.extend([ReportType.RESEARCH_DOSSIER, ReportType.SOURCE_APPENDIX])

    if profile.decision_required:
        reports.append(ReportType.ACTION_MEMO)

    return reports
```

- [ ] **Step 5: Run the routing tests**

Run: `python -m pytest tests/inference/test_query_profile.py tests/inference/test_report_router.py -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add inference/reporting/query_profile.py inference/reporting/report_router.py tests/inference/test_query_profile.py tests/inference/test_report_router.py
git commit -m "feat: add adaptive query profiling and report routing"
```

### Task 4: Build Evidence Ledger Normalization

**Files:**
- Create: `inference/reporting/evidence_ledger.py`
- Create: `inference/reporting/confidence.py`
- Create: `tests/inference/test_evidence_ledger.py`

- [ ] **Step 1: Write the failing evidence ledger tests**

```python
# tests/inference/test_evidence_ledger.py
from inference.reporting.evidence_ledger import build_evidence_ledger


def test_build_evidence_ledger_extracts_sources_from_tool_trace():
    messages = [
        {"role": "assistant", "content": '<tool_call>{"name":"search","arguments":{"query":["deep research"]}}</tool_call>'},
        {"role": "user", "content": "<tool_response>1. [Example](https://example.com)\nDate published: 2026-01-01\nImportant evidence.</tool_response>"},
    ]

    ledger = build_evidence_ledger("What is DeepResearch?", messages)

    assert ledger.question == "What is DeepResearch?"
    assert len(ledger.sources) == 1
    assert ledger.sources[0].locator == "https://example.com"
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/inference/test_evidence_ledger.py -v`
Expected: FAIL with import error.

- [ ] **Step 3: Extend the model layer for evidence records**

```python
# Add to inference/reporting/models.py
@dataclass
class EvidenceItem:
    evidence_id: str
    source_id: str
    excerpt: str


@dataclass
class EvidenceLedger:
    question: str
    sources: List[SourceRecord] = field(default_factory=list)
    evidence_items: List[EvidenceItem] = field(default_factory=list)
    gaps: List[str] = field(default_factory=list)
```

- [ ] **Step 4: Implement evidence ledger extraction**

```python
# inference/reporting/evidence_ledger.py
import re
from inference.reporting.models import EvidenceItem, EvidenceLedger, SourceRecord


LINK_RE = re.compile(r"\[(?P<title>[^\]]+)\]\((?P<url>https?://[^)]+)\)")


def build_evidence_ledger(question: str, messages: list[dict]) -> EvidenceLedger:
    ledger = EvidenceLedger(question=question)
    source_index = {}

    for message in messages:
        content = message.get("content", "")
        for match in LINK_RE.finditer(content):
            url = match.group("url")
            if url in source_index:
                continue
            source_id = f"src_{len(source_index) + 1}"
            source = SourceRecord(
                source_id=source_id,
                title=match.group("title"),
                locator=url,
                source_type="web",
            )
            source_index[url] = source
            ledger.sources.append(source)
            ledger.evidence_items.append(EvidenceItem(evidence_id=f"ev_{len(ledger.evidence_items) + 1}", source_id=source_id, excerpt=content[:400]))

    if not ledger.sources:
        ledger.gaps.append("No structured sources were extracted from the tool trace.")

    return ledger
```

- [ ] **Step 5: Run the evidence tests**

Run: `python -m pytest tests/inference/test_evidence_ledger.py -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add inference/reporting/models.py inference/reporting/evidence_ledger.py tests/inference/test_evidence_ledger.py
git commit -m "feat: add evidence ledger normalization"
```

### Task 5: Implement Bundle Rendering

**Files:**
- Create: `inference/reporting/bundle_renderer.py`
- Create: `tests/inference/test_bundle_renderer.py`

- [ ] **Step 1: Write the failing bundle renderer test**

```python
# tests/inference/test_bundle_renderer.py
from inference.reporting.bundle_renderer import render_bundle_payload
from inference.reporting.models import EvidenceLedger, QueryProfile, ReportSection, ReportType


def test_render_bundle_payload_keeps_prediction_field():
    ledger = EvidenceLedger(question="What is DeepResearch?")
    profile = QueryProfile(
        query_type="analytical",
        audience="general",
        complexity="moderate",
        primary_report_type=ReportType.PRIMARY_ANALYST,
    )
    reports = [
        ReportSection(
            report_type=ReportType.PRIMARY_ANALYST,
            title="Primary report",
            summary="Summary",
            body_markdown="Body",
        ),
    ]

    payload = render_bundle_payload(profile, ledger, reports, termination="completed")

    assert payload["prediction"] == "Body"
    assert payload["report_bundle"]["primary_report_type"] == ReportType.PRIMARY_ANALYST.value
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/inference/test_bundle_renderer.py -v`
Expected: FAIL with import error.

- [ ] **Step 3: Implement the bundle renderer**

```python
# inference/reporting/bundle_renderer.py
from inference.reporting.models import EvidenceLedger, QueryProfile, ReportSection


def render_bundle_payload(profile: QueryProfile, ledger: EvidenceLedger, reports: list[ReportSection], termination: str) -> dict:
    primary = reports[0] if reports else None
    return {
        "prediction": primary.body_markdown if primary else "",
        "termination": termination,
        "confidence": "unknown" if ledger.gaps else "moderate",
        "report_bundle": {
            "primary_report_type": profile.primary_report_type.value,
            "reports": [
                {
                    "type": report.report_type.value,
                    "title": report.title,
                    "summary": report.summary,
                    "body_markdown": report.body_markdown,
                    "source_ids": report.source_ids,
                }
                for report in reports
            ],
        },
        "source_index": [
            {
                "source_id": source.source_id,
                "title": source.title,
                "locator": source.locator,
                "source_type": source.source_type,
            }
            for source in ledger.sources
        ],
    }
```

- [ ] **Step 4: Run the renderer test**

Run: `python -m pytest tests/inference/test_bundle_renderer.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add inference/reporting/bundle_renderer.py tests/inference/test_bundle_renderer.py
git commit -m "feat: add backward-compatible report bundle renderer"
```

### Task 6: Integrate The Canonical Research Agent

**Files:**
- Modify: `inference/research_agent.py`
- Create: `tests/inference/test_research_agent.py`

- [ ] **Step 1: Write a failing integration test around the final payload shape**

```python
# tests/inference/test_research_agent.py
from inference.research_agent import ResearchAgent, ResearchConfig


def test_research_agent_returns_report_bundle(monkeypatch):
    agent = ResearchAgent(ResearchConfig(max_llm_calls=1))

    monkeypatch.setattr(agent, "_call_llm", lambda messages, max_tries=10: "<think>done</think><answer>DeepResearch is an agent.</answer>")
    monkeypatch.setattr(agent, "_count_tokens", lambda messages: 10)

    result = agent.research("What is DeepResearch?")

    assert result["prediction"] == "DeepResearch is an agent."
    assert "report_bundle" in result
```

- [ ] **Step 2: Run the integration test to verify it fails**

Run: `python -m pytest tests/inference/test_research_agent.py -v`
Expected: FAIL because the current result shape has no `report_bundle`.

- [ ] **Step 3: Refactor `research_agent.py` to use the reporting pipeline after answer generation**

```python
# Add near the top of inference/research_agent.py
from inference.reporting.bundle_renderer import render_bundle_payload
from inference.reporting.evidence_ledger import build_evidence_ledger
from inference.reporting.query_profile import build_query_profile
from inference.reporting.report_router import select_report_types
from inference.reporting.models import ReportSection
from inference.tool_file import FileParser
from inference.tool_scholar import Scholar
from inference.tool_python import PythonInterpreter
from inference.tool_search import Search
from inference.tool_visit import Visit
```

```python
# Add helper in ResearchAgent
def _build_report_bundle(self, question: str, messages: list[dict], answer: str, termination: str) -> dict:
    profile = build_query_profile(question)
    ledger = build_evidence_ledger(question, messages)
    report_types = select_report_types(profile)
    reports = [
        ReportSection(
            report_type=report_type,
            title=report_type.value.replace("_", " ").title(),
            summary=answer[:160],
            body_markdown=answer,
            source_ids=[source.source_id for source in ledger.sources],
        )
        for report_type in report_types
    ]
    return render_bundle_payload(profile, ledger, reports, termination)
```

```python
# Replace the final success return path
bundle_payload = self._build_report_bundle(question, messages, answer.strip(), "completed")
bundle_payload.update({
    "question": question,
    "answer": answer.strip(),
    "messages": messages,
    "rounds": round_num,
})
return bundle_payload
```

- [ ] **Step 4: Fix the double-execution bug in `research()` while integrating the bundle path**

```python
def research(self, question: str) -> dict[str, object]:
    gen = self.research_stream(question)
    try:
        while True:
            next(gen)
    except StopIteration as stop:
        return stop.value
```

- [ ] **Step 5: Run the integration test**

Run: `python -m pytest tests/inference/test_research_agent.py -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add inference/research_agent.py tests/inference/test_research_agent.py
git commit -m "feat: generate report bundles from the research agent"
```

### Task 7: Wire Sync And Streaming API Endpoints

**Files:**
- Modify: `inference/api_server.py`
- Create: `tests/inference/test_api_server.py`

- [ ] **Step 1: Write failing API tests**

```python
# tests/inference/test_api_server.py
from fastapi.testclient import TestClient
from inference.api_server import app


def test_sync_endpoint_returns_report_bundle(monkeypatch):
    from inference import api_server

    class FakeAgent:
        async def research_async(self, question: str):
            return {
                "question": question,
                "answer": "Answer",
                "prediction": "Answer",
                "termination": "completed",
                "report_bundle": {"primary_report_type": "primary_analyst", "reports": []},
            }

    monkeypatch.setattr(api_server, "ResearchAgent", lambda config: FakeAgent())

    client = TestClient(app)
    response = client.post("/api/v1/research/sync", json={"messages": [{"role": "user", "content": "What is DeepResearch?"}]})

    assert response.status_code == 200
    assert "report_bundle" in response.json()
```

- [ ] **Step 2: Run the API test to verify failure**

Run: `python -m pytest tests/inference/test_api_server.py -v`
Expected: FAIL because `ResearchResponse` does not include the new fields.

- [ ] **Step 3: Extend the API response model**

```python
# Update in inference/api_server.py
class ResearchResponse(BaseModel):
    question: str
    answer: Optional[str]
    prediction: Optional[str] = None
    termination: str
    rounds: Optional[int] = None
    error: Optional[str] = None
    report_bundle: Optional[dict] = None
    source_index: Optional[list] = None
    confidence: Optional[str] = None
```

- [ ] **Step 4: Return bundle fields from the sync endpoint**

```python
return ResearchResponse(
    question=result.get("question", question),
    answer=result.get("answer"),
    prediction=result.get("prediction"),
    termination=result.get("termination", "unknown"),
    rounds=result.get("rounds"),
    error=result.get("error"),
    report_bundle=result.get("report_bundle"),
    source_index=result.get("source_index"),
    confidence=result.get("confidence"),
)
```

- [ ] **Step 5: Add a final stream event for the bundle**

```python
yield json.dumps({
    "type": "bundle_completed",
    "prediction": final_result.get("prediction"),
    "report_bundle": final_result.get("report_bundle"),
    "source_index": final_result.get("source_index"),
    "confidence": final_result.get("confidence"),
}) + "\n"
```

- [ ] **Step 6: Run the API tests**

Run: `python -m pytest tests/inference/test_api_server.py -v`
Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add inference/api_server.py tests/inference/test_api_server.py
git commit -m "feat: expose report bundles through the api server"
```

### Task 8: Make Batch Runner Bundle-Aware Without Breaking Evaluation

**Files:**
- Modify: `inference/run_multi_react.py`
- Modify: `inference/react_agent.py`
- Modify: `evaluation/evaluate_deepsearch_official.py`
- Modify: `evaluation/evaluate_hle_official.py`

- [ ] **Step 1: Write a failing compatibility test in the research-agent suite**

```python
def test_batch_payload_still_has_prediction(monkeypatch):
    from inference.research_agent import ResearchAgent, ResearchConfig

    agent = ResearchAgent(ResearchConfig(max_llm_calls=1))
    monkeypatch.setattr(agent, "_call_llm", lambda messages, max_tries=10: "<think>done</think><answer>Paris</answer>")
    monkeypatch.setattr(agent, "_count_tokens", lambda messages: 10)

    result = agent.research("What is the capital of France?")

    assert result["prediction"] == "Paris"
    assert result["termination"] == "completed"
```

- [ ] **Step 2: Route batch execution through the canonical agent or compatibility wrapper**

```python
# Option inside inference/react_agent.py
from inference.research_agent import ResearchAgent, ResearchConfig


class MultiTurnReactAgent:
    def __init__(self, function_list=None, llm=None, **kwargs):
        self._agent = ResearchAgent(ResearchConfig())

    def _run(self, data: str, model: str, **kwargs):
        question = data["item"]["question"]
        result = self._agent.research(question)
        result.setdefault("answer", data["item"].get("answer", ""))
        return result
```

- [ ] **Step 3: Keep batch JSONL additive, not breaking**

```python
# Ensure written result still includes legacy keys
result.setdefault("question", question)
result.setdefault("answer", answer)
result.setdefault("messages", messages)
result.setdefault("prediction", answer)
result.setdefault("termination", termination)
```

- [ ] **Step 4: Make evaluators tolerant of bundle fields**

```python
# evaluation/evaluate_deepsearch_official.py
response = item.get("prediction") or item.get("answer") or ""
bundle = item.get("report_bundle", {})
primary_reports = bundle.get("reports", [])
```

- [ ] **Step 5: Run the focused regression suite**

Run: `python -m pytest tests/inference/test_research_agent.py tests/inference/test_api_server.py -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add inference/run_multi_react.py inference/react_agent.py evaluation/evaluate_deepsearch_official.py evaluation/evaluate_hle_official.py tests/inference/test_research_agent.py
git commit -m "refactor: preserve batch compatibility with report bundles"
```

### Task 9: Improve Prompting And Report Specialization

**Files:**
- Modify: `inference/prompt.py`
- Create: `inference/reporting/prompts.py`
- Modify: `inference/research_agent.py`

- [ ] **Step 1: Add prompt-level tests as snapshots or constants checks**

```python
def test_query_profile_prompt_keywords_present():
    from inference.reporting.prompts import DOSSIER_PROMPT

    assert "contradictions" in DOSSIER_PROMPT.lower()
    assert "source" in DOSSIER_PROMPT.lower()
```

- [ ] **Step 2: Create specialized report prompts**

```python
# inference/reporting/prompts.py
EXECUTIVE_BRIEF_PROMPT = """Write a concise executive brief using only the supplied evidence."""
DOSSIER_PROMPT = """Write a research dossier with findings, contradictions, gaps, and source traceability."""
RISKS_MEMO_PROMPT = """Write a risks and uncertainties memo that makes confidence limits explicit."""
ACTION_MEMO_PROMPT = """Write an action memo with recommended next steps and assumptions."""
```

- [ ] **Step 3: Split exploration prompts from synthesis prompts**

```python
# inference/prompt.py
SYSTEM_PROMPT = """You are a deep research assistant. First gather evidence. Then provide a final answer inside <answer></answer>. Prioritize source diversity, contradiction checks, and direct evidence."""
```

- [ ] **Step 4: Wire report-specific prompt use into report generation later in the pipeline**

```python
# Placeholder target in research_agent integration
report_prompt_map = {
    ReportType.EXECUTIVE_BRIEF: EXECUTIVE_BRIEF_PROMPT,
    ReportType.RESEARCH_DOSSIER: DOSSIER_PROMPT,
    ReportType.RISKS_MEMO: RISKS_MEMO_PROMPT,
    ReportType.ACTION_MEMO: ACTION_MEMO_PROMPT,
}
```

- [ ] **Step 5: Run the full inference test suite**

Run: `python -m pytest tests/inference -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add inference/prompt.py inference/reporting/prompts.py inference/research_agent.py tests/inference
git commit -m "feat: specialize prompts for multi-report output"
```

### Task 10: Final Docs, Examples, And Sanity Verification

**Files:**
- Modify: `README.md`
- Modify: `inference/API_DOCS.md`
- Modify: `evaluation/README.md`

- [ ] **Step 1: Add example sync payloads and streaming bundle events to docs**

```json
{
  "question": "What is DeepResearch?",
  "prediction": "DeepResearch is an API-driven research agent.",
  "termination": "completed",
  "confidence": "moderate",
  "report_bundle": {
    "primary_report_type": "primary_analyst",
    "reports": [
      {
        "type": "primary_analyst",
        "title": "Primary report",
        "summary": "...",
        "body_markdown": "..."
      }
    ]
  }
}
```

- [ ] **Step 2: Run the complete test suite**

Run: `python -m pytest tests/inference -v`
Expected: PASS for all new inference tests.

- [ ] **Step 3: Run a manual API smoke test**

Run: `python -m inference.api_server`
Expected: server starts on the configured host and port without import errors.

- [ ] **Step 4: Run a manual sync request smoke test**

Run: `curl -X POST http://localhost:12123/api/v1/research/sync -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"What is DeepResearch?"}]}'`
Expected: JSON payload containing `prediction` and `report_bundle`.

- [ ] **Step 5: Commit**

```bash
git add README.md inference/API_DOCS.md evaluation/README.md
git commit -m "docs: document report bundle outputs"
```

## Self-Review

### Spec coverage
- API-only runtime: covered in Task 1 and Task 10.
- Evidence ledger: covered in Task 4.
- Adaptive multi-report routing: covered in Task 3 and Task 9.
- All reports presented together: covered in Task 5, Task 6, and Task 7.
- Batch compatibility: covered in Task 8.
- Observability is only lightly covered here and should be added as a follow-up if runtime metrics become a priority.

### Placeholder scan
- No `TODO` or `TBD` placeholders should remain in the implementation steps.

### Type consistency
- `QueryProfile`, `ReportType`, `EvidenceLedger`, and `ReportSection` are introduced before later tasks depend on them.

## Execution Handoff

Plan complete and saved to `.cora/notes/2026-06-29-api-only-multi-report-implementation-plan.md`.

Two execution options:

1. Subagent-Driven (recommended) - I dispatch a fresh subagent per task, review between tasks, fast iteration
2. Inline Execution - Execute tasks in this session using executing-plans, batch execution with checkpoints

Choose one when you want implementation to start.
