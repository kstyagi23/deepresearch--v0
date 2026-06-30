import io
import json
import sys

from fastapi.testclient import TestClient

from inference import api_server
from inference.api_server import app


def test_app_lifespan_logs_are_ascii_safe(monkeypatch):
    buffer = io.BytesIO()
    stdout = io.TextIOWrapper(buffer, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stdout)

    with TestClient(app):
        pass

    stdout.flush()
    output = buffer.getvalue().decode("cp1252")

    assert "DeepResearch API Server starting..." in output
    assert "DeepResearch API Server shutting down..." in output


def test_sync_endpoint_returns_report_bundle_fields(monkeypatch):
    class FakeAgent:
        async def research_async(self, question: str):
            return {
                "question": question,
                "answer": "Answer",
                "prediction": "Answer",
                "termination": "completed",
                "rounds": 2,
                "report_bundle": {
                    "primary_report_type": "primary_analyst",
                    "reports": [],
                },
                "source_index": [{"source_id": "src-1", "title": "Source 1"}],
                "confidence": "moderate",
            }

    monkeypatch.setattr(api_server, "ResearchAgent", lambda config: FakeAgent())

    client = TestClient(app)
    response = client.post(
        "/api/v1/research/sync",
        json={"messages": [{"role": "user", "content": "What is DeepResearch?"}]},
    )

    assert response.status_code == 200
    assert response.json() == {
        "question": "What is DeepResearch?",
        "answer": "Answer",
        "prediction": "Answer",
        "termination": "completed",
        "rounds": 2,
        "error": None,
        "report_bundle": {
            "primary_report_type": "primary_analyst",
            "reports": [],
        },
        "source_index": [{"source_id": "src-1", "title": "Source 1"}],
        "confidence": "moderate",
    }


def test_streaming_endpoint_emits_terminal_bundle_completed_without_duplicate_answer(monkeypatch):
    class FakeAgent:
        def research_stream(self, question: str):
            yield api_server.ResearchEvent(type="status", content="Starting research...", round=0)
            yield api_server.ResearchEvent(type="answer", content="Answer", round=1)
            return {
                "question": question,
                "answer": "Answer",
                "prediction": "Answer",
                "termination": "completed",
                "report_bundle": {
                    "primary_report_type": "primary_analyst",
                    "reports": [],
                },
                "source_index": [{"source_id": "src-1", "title": "Source 1"}],
                "confidence": "moderate",
            }

    monkeypatch.setattr(api_server, "ResearchAgent", lambda config: FakeAgent())

    client = TestClient(app)
    with client.stream(
        "POST",
        "/api/v1/research",
        json={"messages": [{"role": "user", "content": "What is DeepResearch?"}]},
    ) as response:
        assert response.status_code == 200
        events = [json.loads(line) for line in response.iter_lines() if line]

    answer_events = [event for event in events if event.get("is_answer")]

    assert answer_events == [{"type": "text", "text": "Answer", "is_answer": True}]
    assert events == [
        {"type": "text", "text": "[Status] Starting research..."},
        {"type": "text", "text": "Answer", "is_answer": True},
        {
            "type": "bundle_completed",
            "prediction": "Answer",
            "termination": "completed",
            "report_bundle": {
                "primary_report_type": "primary_analyst",
                "reports": [],
            },
            "source_index": [{"source_id": "src-1", "title": "Source 1"}],
            "confidence": "moderate",
            "is_final": True,
        },
    ]


def test_streaming_endpoint_skips_bundle_completed_when_no_bundle_exists(monkeypatch):
    class FakeAgent:
        def research_stream(self, question: str):
            yield api_server.ResearchEvent(type="status", content="Starting research...", round=0)
            yield api_server.ResearchEvent(type="answer", content="Answer", round=1)
            return {
                "question": question,
                "answer": "Answer",
                "prediction": "Answer",
                "termination": "completed",
                "source_index": [{"source_id": "src-1", "title": "Source 1"}],
                "confidence": "moderate",
            }

    monkeypatch.setattr(api_server, "ResearchAgent", lambda config: FakeAgent())

    client = TestClient(app)
    with client.stream(
        "POST",
        "/api/v1/research",
        json={"messages": [{"role": "user", "content": "What is DeepResearch?"}]},
    ) as response:
        assert response.status_code == 200
        events = [json.loads(line) for line in response.iter_lines() if line]

    assert events == [
        {"type": "text", "text": "[Status] Starting research..."},
        {"type": "text", "text": "Answer", "is_answer": True},
    ]


def test_streaming_endpoint_emits_bundle_completed_as_only_final_event_for_fallback_answer(monkeypatch):
    class FakeAgent:
        def research_stream(self, question: str):
            yield api_server.ResearchEvent(type="status", content="Starting research...", round=0)
            return {
                "question": question,
                "answer": "Answer",
                "prediction": "Answer",
                "termination": "completed",
                "report_bundle": {
                    "primary_report_type": "primary_analyst",
                    "reports": [],
                },
                "source_index": [{"source_id": "src-1", "title": "Source 1"}],
                "confidence": "moderate",
            }

    monkeypatch.setattr(api_server, "ResearchAgent", lambda config: FakeAgent())

    client = TestClient(app)
    with client.stream(
        "POST",
        "/api/v1/research",
        json={"messages": [{"role": "user", "content": "What is DeepResearch?"}]},
    ) as response:
        assert response.status_code == 200
        events = [json.loads(line) for line in response.iter_lines() if line]

    final_events = [event for event in events if event.get("is_final")]

    assert events == [
        {"type": "text", "text": "[Status] Starting research..."},
        {"type": "text", "text": "Answer", "is_answer": True},
        {
            "type": "bundle_completed",
            "prediction": "Answer",
            "termination": "completed",
            "report_bundle": {
                "primary_report_type": "primary_analyst",
                "reports": [],
            },
            "source_index": [{"source_id": "src-1", "title": "Source 1"}],
            "confidence": "moderate",
            "is_final": True,
        },
    ]
    assert final_events == [events[-1]]
