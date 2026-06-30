import re

from inference.reporting.models import QueryProfile, ReportType


DECISION_TOKENS = (
    "should",
    "recommend",
    "recommendation",
    "plan",
    "strategy",
)
SIMPLE_FACT_PREFIXES = (
    "what is ",
    "who is ",
)
WORD_RE = re.compile(r"[a-z]+")


def build_query_profile(question: str) -> QueryProfile:
    normalized_question = question.strip().lower()
    question_words = set(WORD_RE.findall(normalized_question))
    decision_required = any(token in question_words for token in DECISION_TOKENS)
    simple_fact = (
        normalized_question.startswith(SIMPLE_FACT_PREFIXES) and not decision_required
    )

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
