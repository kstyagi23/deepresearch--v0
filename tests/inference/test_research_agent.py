from inference.reporting.models import ReportType
from inference.reporting.prompts import (
    ACTION_MEMO_PROMPT,
    DOSSIER_PROMPT,
    EXECUTIVE_BRIEF_PROMPT,
    RISKS_MEMO_PROMPT,
)
from inference.research_agent import ResearchAgent, ResearchConfig, ResearchEvent


class _DummyClient:
    pass


def test_research_agent_returns_report_bundle(monkeypatch):
    monkeypatch.setattr("inference.research_agent.OpenAI", lambda **kwargs: _DummyClient())

    agent = ResearchAgent(ResearchConfig(max_llm_calls=1))

    monkeypatch.setattr(
        agent,
        "_call_llm",
        lambda messages, max_tries=10: "<think>done</think><answer>DeepResearch is an agent.</answer>",
    )
    monkeypatch.setattr(agent, "_count_tokens", lambda messages: 10)

    result = agent.research("What is DeepResearch?")

    assert result == {
        "question": "What is DeepResearch?",
        "answer": "DeepResearch is an agent.",
        "messages": [
            {
                "role": "system",
                "content": agent._system_prompt(),
            },
            {"role": "user", "content": "What is DeepResearch?"},
            {
                "role": "assistant",
                "content": "<think>done</think><answer>DeepResearch is an agent.</answer>",
            },
        ],
        "rounds": 1,
        "prediction": "DeepResearch is an agent.",
        "termination": "completed",
        "confidence": "unknown",
        "report_bundle": {
            "primary_report_type": "primary_analyst",
            "reports": [
                {
                    "type": "primary_analyst",
                    "title": "Primary Analyst",
                    "summary": "DeepResearch is an agent.",
                    "body_markdown": "DeepResearch is an agent.",
                    "source_ids": [],
                },
                {
                    "type": "executive_brief",
                    "title": "Executive Brief",
                    "summary": "DeepResearch is an agent.",
                    "body_markdown": "DeepResearch is an agent.",
                    "source_ids": [],
                },
            ],
        },
        "source_index": [],
    }


def test_research_runs_the_stream_once():
    agent = object.__new__(ResearchAgent)
    calls = []

    def fake_research_stream(question):
        calls.append(question)
        yield ResearchEvent(type="status", content="Starting research...", round=0)
        return {"question": question, "termination": "completed"}

    agent.research_stream = fake_research_stream

    result = agent.research("What is DeepResearch?")

    assert calls == ["What is DeepResearch?"]
    assert result == {
        "question": "What is DeepResearch?",
        "termination": "completed",
    }


def test_research_does_not_terminate_when_tool_call_and_answer_share_same_turn(monkeypatch):
    monkeypatch.setattr("inference.research_agent.OpenAI", lambda **kwargs: _DummyClient())

    agent = ResearchAgent(ResearchConfig(max_llm_calls=3))
    llm_calls = []
    responses = [
        "<think>Need sources first.</think>\n"
        '<tool_call>{"name":"search","arguments":{"query":["deep research"]}}</tool_call>\n'
        "<answer>I will research this and then summarize it.</answer>",
        "<think>Done.</think><answer>DeepResearch is an API-only research runtime.</answer>",
    ]

    def fake_call_llm(messages, max_tries=10):
        llm_calls.append(messages)
        return responses[len(llm_calls) - 1]

    monkeypatch.setattr(agent, "_call_llm", fake_call_llm)
    monkeypatch.setattr(agent, "_execute_tool", lambda tool_call_str, full_content: "Search result")
    monkeypatch.setattr(agent, "_count_tokens", lambda messages: 10)

    result = agent.research("What is DeepResearch?")

    assert len(llm_calls) == 2
    assert result["rounds"] == 2
    assert result["answer"] == "DeepResearch is an API-only research runtime."
    assert result["prediction"] == "DeepResearch is an API-only research runtime."
    assert any(
        message["role"] == "user" and "<tool_response>" in message["content"]
        for message in llm_calls[1]
    )


def test_tool_loading_keeps_available_tools_when_one_import_fails(monkeypatch):
    import inference.research_agent as research_agent

    class AvailableTool:
        def call(self, *args, **kwargs):
            return "ok"

    def fake_import(module_name):
        if module_name == "inference.tool_file":
            raise ImportError("missing optional dependency")
        if module_name == "inference.tool_search":
            return type("SearchModule", (), {"Search": AvailableTool})
        if module_name == "inference.tool_visit":
            return type("VisitModule", (), {"Visit": AvailableTool})
        if module_name == "inference.tool_scholar":
            return type("ScholarModule", (), {"Scholar": AvailableTool})
        if module_name == "inference.tool_python":
            return type("PythonModule", (), {"PythonInterpreter": AvailableTool})
        raise AssertionError(f"unexpected module import: {module_name}")

    monkeypatch.setattr(research_agent, "import_module", fake_import)

    tool_classes = research_agent._load_tool_classes()

    assert tool_classes["parse_file"][0] is None
    assert isinstance(tool_classes["parse_file"][1], ImportError)
    assert tool_classes["search"] == (AvailableTool, None)
    assert tool_classes["visit"] == (AvailableTool, None)
    assert tool_classes["google_scholar"] == (AvailableTool, None)
    assert tool_classes["PythonInterpreter"] == (AvailableTool, None)


def test_call_llm_retries_without_provider_unsupported_params(monkeypatch):
    class FakeCompletions:
        def __init__(self):
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            if len(self.calls) == 1:
                raise Exception(
                    "Error code: 400 - {'error': {'message': \"litellm.UnsupportedParamsError: azure does not support parameters: ['stop', 'presence_penalty']\"}}"
                )
            return type(
                "Response",
                (),
                {
                    "choices": [
                        type(
                            "Choice",
                            (),
                            {"message": type("Message", (), {"content": "Hello!"})()},
                        )
                    ]
                },
            )()

    class FakeChat:
        def __init__(self):
            self.completions = FakeCompletions()

    class FakeClient:
        def __init__(self):
            self.chat = FakeChat()

    monkeypatch.setattr("inference.research_agent.OpenAI", lambda **kwargs: _DummyClient())

    agent = ResearchAgent(ResearchConfig(max_llm_calls=1))
    agent.client = FakeClient()

    result = agent._call_llm(
        [{"role": "user", "content": "Say hello in one sentence."}],
        max_tries=1,
    )

    calls = agent.client.chat.completions.calls
    assert result == "Hello!"
    assert "stop" in calls[0]
    assert "presence_penalty" in calls[0]
    assert "stop" not in calls[1]
    assert "presence_penalty" not in calls[1]


def test_multi_turn_react_agent_adds_legacy_batch_fields_to_bundle_result(monkeypatch):
    import inference.react_agent as react_agent

    class FakeResearchAgent:
        def __init__(self, config):
            self.config = config

        def research(self, question):
            return {
                "prediction": "Model Paris",
                "termination": "completed",
                "report_bundle": {
                    "primary_report_type": "primary_analyst",
                    "reports": [
                        {
                            "type": "primary_analyst",
                            "title": "Primary Analyst",
                            "summary": "Model Paris",
                            "body_markdown": "Model Paris",
                            "source_ids": [],
                        }
                    ],
                },
                "source_index": [],
                "confidence": "unknown",
            }

    monkeypatch.setattr(react_agent, "ResearchAgent", FakeResearchAgent, raising=False)

    agent = react_agent.MultiTurnReactAgent(
        llm={
            "model": "test-model",
            "generate_cfg": {
                "temperature": 0.6,
                "top_p": 0.95,
                "presence_penalty": 1.1,
            },
        }
    )

    result = agent._run(
        {
            "item": {
                "question": "What is the capital of France?",
                "answer": "Gold Paris",
            },
            "planning_port": None,
        },
        "test-model",
    )

    assert result["question"] == "What is the capital of France?"
    assert result["answer"] == "Gold Paris"
    assert result["messages"] == [
        {
            "role": "user",
            "content": "What is the capital of France?",
        }
    ]
    assert result["prediction"] == "Model Paris"
    assert result["termination"] == "completed"
    assert result["report_bundle"] == {
        "primary_report_type": "primary_analyst",
        "reports": [
            {
                "type": "primary_analyst",
                "title": "Primary Analyst",
                "summary": "Model Paris",
                "body_markdown": "Model Paris",
                "source_ids": [],
            }
        ],
    }
    assert result["source_index"] == []


def test_build_report_bundle_selects_specialized_prompt_for_each_report(monkeypatch):
    monkeypatch.setattr("inference.research_agent.OpenAI", lambda **kwargs: _DummyClient())

    agent = ResearchAgent(ResearchConfig(max_llm_calls=1))
    selected_report_types = []

    def fake_select_report_prompt(report_type):
        selected_report_types.append(report_type)
        return {
            ReportType.EXECUTIVE_BRIEF: EXECUTIVE_BRIEF_PROMPT,
            ReportType.RESEARCH_DOSSIER: DOSSIER_PROMPT,
            ReportType.RISKS_MEMO: RISKS_MEMO_PROMPT,
            ReportType.ACTION_MEMO: ACTION_MEMO_PROMPT,
        }.get(report_type)

    monkeypatch.setattr(agent, "_select_report_prompt", fake_select_report_prompt)

    result = agent._build_report_bundle(
        "What strategy should we use to enter the AI browser market?",
        messages=[],
        answer="Answer body",
        termination="completed",
    )

    assert selected_report_types == [
        ReportType.PRIMARY_ANALYST,
        ReportType.EXECUTIVE_BRIEF,
        ReportType.RESEARCH_DOSSIER,
        ReportType.SOURCE_APPENDIX,
        ReportType.ACTION_MEMO,
    ]
    assert result["report_bundle"]["reports"][0]["body_markdown"] == "Answer body"
