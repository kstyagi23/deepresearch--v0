# DeepResearch API Documentation

DeepResearch exposes a FastAPI service for an API-only runtime. Local model serving and local runner flows are deprecated and unsupported in this repository.

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
```

Set at least the following values in `.env`:

- `MAIN_MODEL_API_KEY`
- `MAIN_MODEL_BASE_URL`
- `MAIN_MODEL_NAME`
- `TOKENIZER`

### 3. Start the Server

Run from the repository root:

```bash
python -m inference.api_server
```

The default server address is `http://localhost:12123`.

### 4. Batch Entry Point

For offline runs, use the supported batch wrapper:

```bash
bash inference/run_cloud_infer.sh
```

That wrapper executes `python -m inference.run_multi_react`.

---

## Endpoints

### Health Check

```
GET /health
```

**Response:**

```json
{ "status": "ok", "service": "deepresearch" }
```

---

### Research (Streaming)

```
POST /api/v1/research
```

Conducts deep research with streaming responses.

**Request Body:**

```json
{
  "messages": [{ "role": "user", "content": "Your research question here" }],
  "temperature": 0.6,
  "max_llm_calls": 100
}
```

| Field           | Type  | Default  | Description                                      |
| --------------- | ----- | -------- | ------------------------------------------------ |
| `messages`      | array | required | Chat messages, last user message is the question |
| `temperature`   | float | 0.6      | Sampling temperature (0-2)                       |
| `max_llm_calls` | int   | 100      | Maximum LLM calls before stopping                |

**Response:** Streaming newline-delimited JSON (`application/x-ndjson`)

Each line is a JSON object. Normal status/tool output is streamed first, followed by a final `bundle_completed` event when bundle data is available. The bundle is currently route-aware, but each emitted report section still reuses the same answer text for `body_markdown`, and `summary` is just an excerpt of that answer.

```json
{"type": "text", "text": "[Status] Starting research..."}
{"type": "tool", "tool": "search", "args": {"query": ["What is CRISPR?"]}}
{"type": "text", "text": "[Tool Result] Found 10 results..."}
{"type": "tool", "tool": "visit", "link": "https://example.com/article", "args": {"url": "https://example.com/article", "goal": "Gather supporting context"}}
{"type": "text", "text": "CRISPR is a gene-editing system that lets researchers target and modify DNA.", "is_answer": true}
{"type": "bundle_completed", "prediction": "CRISPR is a gene-editing system that lets researchers target and modify DNA.", "termination": "completed", "report_bundle": {"primary_report_type": "primary_analyst", "reports": [{"type": "primary_analyst", "title": "Primary Analyst", "summary": "CRISPR is a gene-editing system that lets researchers target and modify DNA.", "body_markdown": "CRISPR is a gene-editing system that lets researchers target and modify DNA.", "source_ids": ["src_1"]}, {"type": "executive_brief", "title": "Executive Brief", "summary": "CRISPR is a gene-editing system that lets researchers target and modify DNA.", "body_markdown": "CRISPR is a gene-editing system that lets researchers target and modify DNA.", "source_ids": ["src_1"]}]}, "source_index": [{"source_id": "src_1", "title": "Example source", "locator": "https://example.com/article", "source_type": "web"}], "confidence": "moderate", "is_final": true}
```

---

### Research (Synchronous)

```
POST /api/v1/research/sync
```

Same request format, but waits for complete result.

**Response:**

```json
{
  "question": "Your question",
  "answer": "The complete answer",
  "prediction": "The complete answer",
  "termination": "completed",
  "rounds": 5,
  "error": null,
  "report_bundle": {
    "primary_report_type": "primary_analyst",
    "reports": [
      {
        "type": "primary_analyst",
        "title": "Primary Analyst",
        "summary": "The complete answer",
        "body_markdown": "The complete answer",
        "source_ids": ["src_1"]
      },
      {
        "type": "executive_brief",
        "title": "Executive Brief",
        "summary": "The complete answer",
        "body_markdown": "The complete answer",
        "source_ids": ["src_1"]
      }
    ]
  },
  "source_index": [
    {
      "source_id": "src_1",
      "title": "Example source",
      "locator": "https://example.com/article",
      "source_type": "web"
    }
  ],
  "confidence": "moderate"
}
```

`prediction` remains the backward-compatible plain-text answer for evaluators and other existing batch consumers. When exactly one primary report is present, it matches the `body_markdown` of the report whose `type` equals `report_bundle.primary_report_type`.

Current implementation note: report routing determines which report types appear, but the emitted sections are not yet independently synthesized. Today each report entry reuses the same answer-derived text, with `summary` set to the first 160 characters of the answer.

Current router behavior:

- Simple questions: `primary_analyst`, `executive_brief`
- More complex questions: plus `research_dossier`, `source_appendix`
- Decision-oriented questions: plus `action_memo`

---

## Streaming Response Format

### Text Events

```json
{
  "type": "text",
  "text": "Content being streamed",
  "is_answer": true, // Optional: marks final answer
  "is_error": true // Optional: marks error
}
```

### Tool Events

```json
{
  "type": "tool",
  "tool": "tool_name",
  "link": "https://...", // Optional: URL being accessed
  "args": {} // Optional: tool arguments
}
```

### Bundle Completion Events

The final machine-readable event in a successful bundle-aware stream is:

```json
{
  "type": "bundle_completed",
  "prediction": "The plain-text primary answer",
  "report_bundle": {
    "primary_report_type": "primary_analyst",
    "reports": [
      {
        "type": "primary_analyst",
        "title": "Primary Analyst",
        "summary": "The plain-text primary answer",
        "body_markdown": "The plain-text primary answer",
        "source_ids": ["src_1"]
      },
      {
        "type": "executive_brief",
        "title": "Executive Brief",
        "summary": "The plain-text primary answer",
        "body_markdown": "The plain-text primary answer",
        "source_ids": ["src_1"]
      }
    ]
  },
  "source_index": [
    {
      "source_id": "src_1",
      "title": "Example source",
      "locator": "https://example.com/article",
      "source_type": "web"
    }
  ],
  "confidence": "moderate"
}
```

This event is only emitted when the run produced a `report_bundle`. If the answer was already streamed with `is_answer: true`, the API does not send a duplicate final answer line before `bundle_completed`. The final bundle event carries `termination` and `is_final: true` so stream consumers can treat it as the terminal machine-readable payload.

**Available Tools:**

| Tool                | Description                   |
| ------------------- | ----------------------------- |
| `search`            | Web search via Google         |
| `visit`             | Visit and summarize web pages |
| `google_scholar`    | Academic paper search         |
| `parse_file`        | Parse PDF, DOCX, etc.         |
| `PythonInterpreter` | Execute Python code           |

---

## Example Usage

### cURL

```bash
curl -X POST http://localhost:12123/api/v1/research \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "What is CRISPR?"}]}'
```

Sync example:

```bash
curl -X POST http://localhost:12123/api/v1/research/sync \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "What is CRISPR?"}]}'
```

### Python

```python
import requests
import json

response = requests.post(
    "http://localhost:12123/api/v1/research",
    json={"messages": [{"role": "user", "content": "Explain quantum computing"}]},
    stream=True
)

for line in response.iter_lines():
    if line:
        event = json.loads(line)
        if event["type"] == "text":
            print(event["text"])
        elif event["type"] == "tool":
            print(f"[Using {event['tool']}]")
        elif event["type"] == "bundle_completed":
            print(event["report_bundle"]["primary_report_type"])
            print(event["confidence"])
```

Sync response handling:

```python
import requests

response = requests.post(
    "http://localhost:12123/api/v1/research/sync",
    json={"messages": [{"role": "user", "content": "Explain quantum computing"}]},
)
response.raise_for_status()

payload = response.json()
print(payload["prediction"])
for report in payload["report_bundle"]["reports"]:
    print(report["type"], report["title"])
```

### JavaScript

```javascript
const response = await fetch("http://localhost:12123/api/v1/research", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    messages: [{ role: "user", content: "What is machine learning?" }],
  }),
});

const reader = response.body.getReader();
const decoder = new TextDecoder();

while (true) {
  const { value, done } = await reader.read();
  if (done) break;

  const lines = decoder.decode(value).split("\n");
  for (const line of lines) {
    if (line.trim()) {
      const event = JSON.parse(line);
      if (event.type === "bundle_completed") {
        console.log(event.report_bundle.primary_report_type);
      } else {
        console.log(event);
      }
    }
  }
}
```

---

## Python SDK

Use the `ResearchAgent` class directly:

```python
from inference.research_agent import ResearchAgent

agent = ResearchAgent()

# Simple usage
result = agent.research("What are black holes?")
print(result["prediction"])
print(result["report_bundle"]["primary_report_type"])

# Streaming
for event in agent.research_stream("Explain DNA"):
    print(f"[{event.type}] {event.content[:100]}")
```

---

## Configuration

Environment variables in `.env`:

| Variable               | Description                    |
| ---------------------- | ------------------------------ |
| `MAIN_MODEL_API_KEY`   | API key for the LLM            |
| `MAIN_MODEL_BASE_URL`  | API endpoint URL               |
| `MAIN_MODEL_NAME`      | Model name/ID                  |
| `TOKENIZER`            | HuggingFace tokenizer ID       |
| `MAX_LLM_CALL_PER_RUN` | Max LLM calls (default: 100)   |
| `PORT`                 | Server port (default: 12123)   |
| `HOST`                 | Server host (default: 0.0.0.0) |
