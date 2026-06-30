"""
DeepResearch - Callable Research Agent
A simple, callable interface for the DeepResearch agent.
"""

import os
import json
import json5
import time
import random
import asyncio
import datetime
import re
from importlib import import_module
from typing import Optional, List, Dict, Any, Generator, AsyncGenerator
from dataclasses import dataclass, field
from openai import OpenAI, APIError, APIConnectionError, APITimeoutError
from transformers import AutoTokenizer
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from .prompt import SYSTEM_PROMPT
from .reporting.bundle_renderer import render_bundle_payload
from .reporting.evidence_ledger import build_evidence_ledger
from .reporting.models import ReportSection, ReportType
from .reporting.prompts import (
    ACTION_MEMO_PROMPT,
    DOSSIER_PROMPT,
    EXECUTIVE_BRIEF_PROMPT,
    RISKS_MEMO_PROMPT,
)
from .reporting.query_profile import build_query_profile
from .reporting.report_router import select_report_types

# Configuration from environment
CLOUD_API_KEY = os.getenv("MAIN_MODEL_API_KEY", "")
CLOUD_BASE_URL = os.getenv("MAIN_MODEL_BASE_URL", "")
CLOUD_MODEL_NAME = os.getenv("MAIN_MODEL_NAME", "")
TOKENIZER_MODEL_ID = os.getenv("TOKENIZER", "")
MAX_LLM_CALLS = int(os.getenv("MAX_LLM_CALL_PER_RUN", 100))
MAX_TIME_SECONDS = int(os.getenv("MAX_TIME_SECONDS", 9000))  # 150 minutes default

TOOL_SPECS = {
    "parse_file": ("inference.tool_file", "FileParser"),
    "google_scholar": ("inference.tool_scholar", "Scholar"),
    "visit": ("inference.tool_visit", "Visit"),
    "search": ("inference.tool_search", "Search"),
    "PythonInterpreter": ("inference.tool_python", "PythonInterpreter"),
}

REPORT_PROMPT_MAP = {
    ReportType.EXECUTIVE_BRIEF: EXECUTIVE_BRIEF_PROMPT,
    ReportType.RESEARCH_DOSSIER: DOSSIER_PROMPT,
    ReportType.RISKS_MEMO: RISKS_MEMO_PROMPT,
    ReportType.ACTION_MEMO: ACTION_MEMO_PROMPT,
}
INLINE_ANSWER_RE = re.compile(r"\s*<answer>.*?</answer>\s*", re.DOTALL)

UNSUPPORTED_PARAMS_RE = re.compile(
    r"does not support parameters:\s*\[(?P<params>[^\]]+)\]",
    re.IGNORECASE,
)


def _load_tool_class(module_name: str, class_name: str) -> tuple[object | None, ImportError | None]:
    try:
        module = import_module(module_name)
    except ImportError as exc:
        return None, exc

    return getattr(module, class_name), None


def _load_tool_classes() -> dict[str, tuple[object | None, ImportError | None]]:
    return {
        tool_name: _load_tool_class(module_name, class_name)
        for tool_name, (module_name, class_name) in TOOL_SPECS.items()
    }


class _UnavailableTool:
    def __init__(self, name: str, error: Exception | None):
        self.name = name
        self._error = error

    def call(self, *args, **kwargs):
        raise RuntimeError(
            f"Tool '{self.name}' is unavailable because optional runtime dependencies could not be imported."
        ) from self._error


@dataclass
class ResearchConfig:
    """Configuration for the research agent."""
    temperature: float = 0.6
    top_p: float = 0.95
    presence_penalty: float = 1.1
    max_tokens: int = 10000
    max_context_tokens: int = 110 * 1024
    max_llm_calls: int = MAX_LLM_CALLS
    max_time_seconds: int = MAX_TIME_SECONDS
    timeout: float = 600.0


@dataclass
class ResearchEvent:
    """Event emitted during research."""
    type: str  # "thinking", "tool_call", "tool_response", "answer", "error", "status"
    content: str
    round: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


class ResearchAgent:
    """
    Callable DeepResearch agent for conducting deep information-seeking research.
    
    Usage:
        agent = ResearchAgent()
        
        # Simple usage - get final result
        result = agent.research("What are the latest breakthroughs in quantum computing?")
        print(result["answer"])
        
        # Streaming usage - get events as they happen
        for event in agent.research_stream("Explain CRISPR gene editing"):
            print(f"[{event.type}] {event.content[:100]}...")
    """
    
    def __init__(self, config: Optional[ResearchConfig] = None):
        """Initialize the research agent."""
        self.config = config or ResearchConfig()
        self._tokenizer = None
        tool_classes = _load_tool_classes()
        
        # Initialize tools
        self.tools = {
            tool_name: self._build_tool(tool_name, *tool_classes[tool_name])
            for tool_name in TOOL_SPECS
        }
        
        # Initialize OpenAI client
        self.client = OpenAI(
            api_key=CLOUD_API_KEY,
            base_url=CLOUD_BASE_URL,
            timeout=self.config.timeout,
        )

    def _build_tool(
        self,
        tool_name: str,
        tool_cls: object | None,
        import_error: ImportError | None,
    ):
        if tool_cls is None:
            return _UnavailableTool(tool_name, import_error)

        try:
            return tool_cls()
        except Exception as exc:
            return _UnavailableTool(tool_name, exc)
    
    @property
    def tokenizer(self):
        """Lazy-load tokenizer."""
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_MODEL_ID)
        return self._tokenizer
    
    def _today_date(self) -> str:
        return datetime.date.today().strftime("%Y-%m-%d")

    def _system_prompt(self) -> str:
        return SYSTEM_PROMPT + self._today_date()

    def _select_report_prompt(self, report_type: ReportType) -> str | None:
        return REPORT_PROMPT_MAP.get(report_type)

    def _sanitize_assistant_content(self, content: str, has_tool_call: bool) -> str:
        if has_tool_call and "<answer>" in content and "</answer>" in content:
            sanitized = INLINE_ANSWER_RE.sub("\n", content).strip()
            if sanitized:
                return sanitized
        return content.strip()

    def _build_report_section(
        self,
        report_type: ReportType,
        answer: str,
        source_ids: List[str],
    ) -> ReportSection:
        report_prompt = self._select_report_prompt(report_type)
        report_body = answer

        if report_prompt:
            # Keep the current bundle body stable until report-specific synthesis is added.
            report_body = answer

        return ReportSection(
            report_type=report_type,
            title=report_type.value.replace("_", " ").title(),
            summary=answer[:160],
            body_markdown=report_body,
            source_ids=source_ids,
        )

    def _build_report_bundle(
        self,
        question: str,
        messages: List[Dict],
        answer: str,
        termination: str,
    ) -> Dict[str, Any]:
        profile = build_query_profile(question)
        ledger = build_evidence_ledger(question, messages)
        report_types = select_report_types(profile)
        reports = [
            self._build_report_section(
                report_type,
                answer,
                [source.source_id for source in ledger.sources],
            )
            for report_type in report_types
        ]
        return render_bundle_payload(profile, ledger, reports, termination)
    
    def _count_tokens(self, messages: List[Dict]) -> int:
        """Count tokens in messages."""
        full_prompt = self.tokenizer.apply_chat_template(messages, tokenize=False)
        tokens = self.tokenizer(full_prompt, return_tensors="pt")
        return len(tokens["input_ids"][0])

    def _extract_unsupported_params(self, error: Exception) -> set[str]:
        match = UNSUPPORTED_PARAMS_RE.search(str(error))
        if not match:
            return set()

        raw_params = match.group("params")
        return {
            param.strip().strip("'\"")
            for param in raw_params.split(",")
            if param.strip()
        }

    def _build_completion_kwargs(self, messages: List[Dict], disabled_params: set[str]) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "model": CLOUD_MODEL_NAME,
            "messages": messages,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "max_tokens": self.config.max_tokens,
        }

        if "stop" not in disabled_params:
            kwargs["stop"] = ["\n<tool_response>", "<tool_response>"]
        if "presence_penalty" not in disabled_params:
            kwargs["presence_penalty"] = self.config.presence_penalty

        return kwargs
    
    def _call_llm(self, messages: List[Dict], max_tries: int = 10) -> str:
        """Call the LLM with retry logic."""
        base_sleep_time = 1
        disabled_params: set[str] = set()
        attempt = 0
        
        while attempt < max_tries:
            attempt += 1
            try:
                response = self.client.chat.completions.create(
                    **self._build_completion_kwargs(messages, disabled_params)
                )
                content = response.choices[0].message.content
                
                if content and content.strip():
                    return content.strip()
                
            except (APIError, APIConnectionError, APITimeoutError) as e:
                unsupported_params = self._extract_unsupported_params(e)
                if unsupported_params and not unsupported_params.issubset(disabled_params):
                    disabled_params.update(unsupported_params)
                    attempt -= 1
                    continue

                if attempt == max_tries:
                    raise
                
            except Exception as e:
                unsupported_params = self._extract_unsupported_params(e)
                if unsupported_params and not unsupported_params.issubset(disabled_params):
                    disabled_params.update(unsupported_params)
                    attempt -= 1
                    continue

                if attempt == max_tries:
                    raise
            
            if attempt < max_tries:
                sleep_time = min(base_sleep_time * (2 ** attempt) + random.uniform(0, 1), 30)
                time.sleep(sleep_time)
        
        raise Exception("LLM call failed after all retries")
    
    def _execute_tool(self, tool_call_str: str, full_content: str) -> str:
        """Execute a tool call and return the result."""
        try:
            if "python" in tool_call_str.lower():
                # Python interpreter has special format
                code_raw = full_content.split('<tool_call>')[1].split('</tool_call>')[0]
                code_raw = code_raw.split('<code>')[1].split('</code>')[0].strip()
                return self.tools['PythonInterpreter'].call(code_raw)
            else:
                tool_call = json5.loads(tool_call_str)
                tool_name = tool_call.get('name', '')
                tool_args = tool_call.get('arguments', {})
                
                if tool_name not in self.tools:
                    return f"Error: Tool '{tool_name}' not found"
                
                tool_args["params"] = tool_args
                
                if tool_name == "parse_file":
                    params = {"files": tool_args.get("files", [])}
                    result = asyncio.run(self.tools[tool_name].call(params, file_root_path="./eval_data/file_corpus"))
                    return str(result) if not isinstance(result, str) else result
                else:
                    return self.tools[tool_name].call(tool_args)
                    
        except Exception as e:
            return f"Error executing tool: {str(e)}"
    
    def research_stream(self, question: str) -> Generator[ResearchEvent, None, Dict[str, Any]]:
        """
        Conduct research with streaming events.
        
        Args:
            question: The research question
            
        Yields:
            ResearchEvent objects for each step
            
        Returns:
            Final result dictionary
        """
        start_time = time.time()
        system_prompt = self._system_prompt()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ]
        
        yield ResearchEvent(type="status", content="Starting research...", round=0)
        
        round_num = 0
        calls_remaining = self.config.max_llm_calls
        
        while calls_remaining > 0:
            # Check timeout
            elapsed = time.time() - start_time
            if elapsed > self.config.max_time_seconds:
                yield ResearchEvent(type="error", content="Research timeout reached", round=round_num)
                return {
                    "question": question,
                    "answer": None,
                    "messages": messages,
                    "termination": "timeout",
                    "error": "Research timeout reached"
                }
            
            round_num += 1
            calls_remaining -= 1
            
            yield ResearchEvent(
                type="status", 
                content=f"Round {round_num} - Generating response...",
                round=round_num
            )
            
            try:
                content = self._call_llm(messages)
            except Exception as e:
                yield ResearchEvent(type="error", content=str(e), round=round_num)
                return {
                    "question": question,
                    "answer": None,
                    "messages": messages,
                    "termination": "error",
                    "error": str(e)
                }
            
            # Clean content
            if '<tool_response>' in content:
                content = content[:content.find('<tool_response>')]
            has_tool_call = '<tool_call>' in content and '</tool_call>' in content

            messages.append(
                {
                    "role": "assistant",
                    "content": self._sanitize_assistant_content(content, has_tool_call),
                }
            )
            
            # Emit thinking if present
            if '<think>' in content and '</think>' in content:
                thinking = content.split('<think>')[1].split('</think>')[0]
                yield ResearchEvent(type="thinking", content=thinking.strip(), round=round_num)
            
            # Check for tool calls
            if has_tool_call:
                tool_call_str = content.split('<tool_call>')[1].split('</tool_call>')[0]
                
                yield ResearchEvent(
                    type="tool_call", 
                    content=tool_call_str.strip(),
                    round=round_num
                )
                
                result = self._execute_tool(tool_call_str, content)
                
                yield ResearchEvent(
                    type="tool_response",
                    content=result[:500] + "..." if len(result) > 500 else result,
                    round=round_num
                )
                
                tool_response = f"<tool_response>\n{result}\n</tool_response>"
                messages.append({"role": "user", "content": tool_response})
            
            # Check for final answer
            if not has_tool_call and '<answer>' in content and '</answer>' in content:
                answer = content.split('<answer>')[1].split('</answer>')[0].strip()
                yield ResearchEvent(type="answer", content=answer, round=round_num)

                bundle_payload = self._build_report_bundle(
                    question,
                    messages,
                    answer,
                    "completed",
                )
                bundle_payload.update(
                    {
                        "question": question,
                        "answer": answer,
                        "messages": messages,
                        "rounds": round_num,
                    }
                )
                return bundle_payload
            
            # Check token limit
            token_count = self._count_tokens(messages)
            if token_count > self.config.max_context_tokens:
                yield ResearchEvent(
                    type="status",
                    content="Context limit reached, forcing final answer...",
                    round=round_num
                )
                
                messages[-1]['content'] = (
                    "You have now reached the maximum context length. "
                    "Stop making tool calls and provide your best answer: "
                    "<think>your final thinking</think>\n<answer>your answer</answer>"
                )
                
                try:
                    content = self._call_llm(messages)
                    messages.append({"role": "assistant", "content": content.strip()})
                    
                    if '<answer>' in content and '</answer>' in content:
                        answer = content.split('<answer>')[1].split('</answer>')[0].strip()
                        yield ResearchEvent(type="answer", content=answer, round=round_num)

                        bundle_payload = self._build_report_bundle(
                            question,
                            messages,
                            answer,
                            "context_limit",
                        )
                        bundle_payload.update(
                            {
                                "question": question,
                                "answer": answer,
                                "messages": messages,
                                "rounds": round_num,
                            }
                        )
                        return bundle_payload
                except Exception as e:
                    pass
                
                return {
                    "question": question,
                    "answer": None,
                    "messages": messages,
                    "termination": "context_limit_no_answer",
                    "rounds": round_num
                }
        
        # Exhausted LLM calls
        yield ResearchEvent(type="error", content="Max LLM calls reached", round=round_num)
        return {
            "question": question,
            "answer": None,
            "messages": messages,
            "termination": "max_calls_reached",
            "rounds": round_num
        }
    
    def research(self, question: str) -> Dict[str, Any]:
        """
        Conduct research and return final result.
        
        Args:
            question: The research question
            
        Returns:
            Dictionary with question, answer, messages, and metadata
        """
        gen = self.research_stream(question)
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            return stop.value
    
    async def research_async(self, question: str) -> Dict[str, Any]:
        """Async version of research."""
        return await asyncio.to_thread(self.research, question)
    
    async def research_stream_async(self, question: str) -> AsyncGenerator[ResearchEvent, None]:
        """Async streaming version of research."""
        def sync_generator():
            for event in self.research_stream(question):
                yield event
        
        for event in sync_generator():
            yield event
            await asyncio.sleep(0)  # Yield control


# Convenience function
def research(question: str, config: Optional[ResearchConfig] = None) -> Dict[str, Any]:
    """
    Convenience function to conduct research.
    
    Args:
        question: The research question
        config: Optional configuration
        
    Returns:
        Research result dictionary
    """
    agent = ResearchAgent(config)
    return agent.research(question)


if __name__ == "__main__":
    # Example usage
    agent = ResearchAgent()
    
    print("=== DeepResearch Agent ===\n")
    question = input("Enter your research question: ").strip()
    
    if not question:
        question = "What is the capital of France?"
    
    print(f"\nResearching: {question}\n")
    print("-" * 50)
    
    for event in agent.research_stream(question):
        if event.type == "status":
            print(f"[STATUS] {event.content}")
        elif event.type == "thinking":
            print(f"[THINKING] {event.content[:200]}...")
        elif event.type == "tool_call":
            print(f"[TOOL] {event.content[:100]}...")
        elif event.type == "tool_response":
            print(f"[RESULT] {event.content[:200]}...")
        elif event.type == "answer":
            print(f"\n{'='*50}")
            print(f"ANSWER:\n{event.content}")
            print(f"{'='*50}")
        elif event.type == "error":
            print(f"[ERROR] {event.content}")
