from inference.reporting.models import QueryProfile, ReportType
from inference.reporting.query_profile import build_query_profile


def test_query_profile_defaults_to_bundle_policy():
    profile = QueryProfile(
        query_type="analytical",
        audience="general",
        complexity="moderate",
        primary_report_type=ReportType.PRIMARY_ANALYST,
    )

    assert profile.bundle_policy == "adaptive"
    assert profile.primary_report_type == ReportType.PRIMARY_ANALYST


def test_build_query_profile_classifies_simple_factual_questions():
    profile = build_query_profile("What is the capital of France?")

    assert profile.query_type == "factual"
    assert profile.complexity == "simple"
    assert profile.decision_required is False
    assert profile.primary_report_type == ReportType.PRIMARY_ANALYST


def test_build_query_profile_classifies_strategy_questions():
    profile = build_query_profile(
        "What should our company do next in the AI browser market?"
    )

    assert profile.query_type == "strategic"
    assert profile.complexity == "complex"
    assert profile.decision_required is True
    assert profile.primary_report_type == ReportType.PRIMARY_ANALYST


def test_build_query_profile_prioritizes_decision_intent_over_what_is_prefix():
    profile = build_query_profile(
        "What is the best strategy for entering the AI browser market?"
    )

    assert profile.query_type == "strategic"
    assert profile.complexity == "complex"
    assert profile.decision_required is True


def test_build_query_profile_matches_decision_tokens_as_whole_words_only():
    shoulder_profile = build_query_profile(
        "How does shoulder mobility affect pitching performance?"
    )
    planarian_profile = build_query_profile(
        "How do planarian nervous systems regenerate after injury?"
    )

    assert shoulder_profile.query_type == "analytical"
    assert shoulder_profile.complexity == "moderate"
    assert shoulder_profile.decision_required is False
    assert planarian_profile.query_type == "analytical"
    assert planarian_profile.complexity == "moderate"
    assert planarian_profile.decision_required is False
