from inference.reporting.models import ReportType
from inference.reporting.query_profile import build_query_profile
from inference.reporting.report_router import select_report_types


def test_strategy_query_with_what_is_prefix_gets_action_memo():
    profile = build_query_profile(
        "What is the best strategy for entering the AI browser market?"
    )

    assert select_report_types(profile) == [
        ReportType.PRIMARY_ANALYST,
        ReportType.EXECUTIVE_BRIEF,
        ReportType.RESEARCH_DOSSIER,
        ReportType.SOURCE_APPENDIX,
        ReportType.ACTION_MEMO,
    ]


def test_non_simple_query_gets_research_companions():
    profile = build_query_profile(
        "How have electric vehicle battery costs changed over the last decade?"
    )

    assert select_report_types(profile) == [
        ReportType.PRIMARY_ANALYST,
        ReportType.EXECUTIVE_BRIEF,
        ReportType.RESEARCH_DOSSIER,
        ReportType.SOURCE_APPENDIX,
    ]


def test_simple_query_stays_small():
    profile = build_query_profile("What is the capital of France?")

    assert select_report_types(profile) == [
        ReportType.PRIMARY_ANALYST,
        ReportType.EXECUTIVE_BRIEF,
    ]
