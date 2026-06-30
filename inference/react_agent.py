import os
from typing import Any, Dict, List, Optional

from . import research_agent as research_agent_module
from .research_agent import ResearchAgent, ResearchConfig


def _extract_question(item: Dict[str, Any]) -> str:
    question = (item.get("question") or "").strip()
    if question:
        return question

    messages = item.get("messages") or []
    for message in messages:
        if message.get("role") != "user":
            continue

        content = (message.get("content") or "").strip()
        if not content:
            continue
        if "User:" in content:
            return content.split("User:", 1)[1].strip()
        return content

    return ""


def _extract_primary_prediction(result: Dict[str, Any]) -> str:
    prediction = result.get("prediction")
    if isinstance(prediction, str) and prediction.strip():
        return prediction.strip()

    bundle = result.get("report_bundle") or {}
    reports = bundle.get("reports") or []
    primary_report_type = bundle.get("primary_report_type")
    primary_bodies = [
        (report.get("body_markdown") or "").strip()
        for report in reports
        if report.get("type") == primary_report_type and (report.get("body_markdown") or "").strip()
    ]
    if len(primary_bodies) == 1:
        return primary_bodies[0]

    answer = result.get("answer")
    if isinstance(answer, str) and answer.strip():
        return answer.strip()

    return ""


class MultiTurnReactAgent:
    def __init__(
        self,
        function_list: Optional[List[str]] = None,
        llm: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        llm = llm or {}
        generate_cfg = llm.get("generate_cfg") or {}
        self.function_list = function_list or []
        self.default_model = llm.get("model") or ""
        self._agent = ResearchAgent(
            ResearchConfig(
                temperature=generate_cfg.get("temperature", 0.6),
                top_p=generate_cfg.get("top_p", 0.95),
                presence_penalty=generate_cfg.get("presence_penalty", 1.1),
                max_llm_calls=int(os.getenv("MAX_LLM_CALL_PER_RUN", research_agent_module.MAX_LLM_CALLS)),
            )
        )

    def _run(self, data: Dict[str, Any], model: str, **kwargs) -> Dict[str, Any]:
        item = data.get("item") or {}
        question = _extract_question(item)
        answer = item.get("answer", "")

        requested_model = model or self.default_model
        if requested_model:
            research_agent_module.CLOUD_MODEL_NAME = requested_model

        result = self._agent.research(question)
        prediction = _extract_primary_prediction(result)
        messages = result.get("messages")
        if not messages:
            messages = [{"role": "user", "content": question}] if question else []

        normalized = dict(result)
        normalized["question"] = question
        normalized["answer"] = answer
        normalized["messages"] = messages
        normalized["prediction"] = prediction
        normalized.setdefault("termination", "unknown")
        return normalized
