from inference.reporting.bundle_renderer import render_bundle_payload
from inference.reporting.models import (
    EvidenceLedger,
    QueryProfile,
    ReportSection,
    ReportType,
    SourceRecord,
)


def test_render_bundle_payload_keeps_backward_compatible_fields_and_bundle_shape():
    ledger = EvidenceLedger(
        question="What is DeepResearch?",
        sources=[
            SourceRecord(
                source_id="src_1",
                title="Example",
                locator="https://example.com",
                source_type="web",
            )
        ],
    )
    profile = QueryProfile(
        query_type="analytical",
        audience="general",
        complexity="moderate",
        primary_report_type=ReportType.PRIMARY_ANALYST,
    )
    reports = [
        ReportSection(
            report_type=ReportType.EXECUTIVE_BRIEF,
            title="Executive brief",
            summary="Short version",
            body_markdown="Executive body",
            source_ids=["src_1"],
        ),
        ReportSection(
            report_type=ReportType.PRIMARY_ANALYST,
            title="Primary report",
            summary="Full answer",
            body_markdown="Primary body",
            source_ids=["src_1"],
        ),
    ]

    payload = render_bundle_payload(profile, ledger, reports, termination="completed")

    assert payload["prediction"] == "Primary body"
    assert payload["termination"] == "completed"
    assert payload["confidence"] == "moderate"
    assert payload["report_bundle"] == {
        "primary_report_type": ReportType.PRIMARY_ANALYST.value,
        "reports": [
            {
                "type": ReportType.EXECUTIVE_BRIEF.value,
                "title": "Executive brief",
                "summary": "Short version",
                "body_markdown": "Executive body",
                "source_ids": ["src_1"],
            },
            {
                "type": ReportType.PRIMARY_ANALYST.value,
                "title": "Primary report",
                "summary": "Full answer",
                "body_markdown": "Primary body",
                "source_ids": ["src_1"],
            },
        ],
    }
    assert payload["source_index"] == [
        {
            "source_id": "src_1",
            "title": "Example",
            "locator": "https://example.com",
            "source_type": "web",
        }
    ]


def test_render_bundle_payload_uses_unknown_confidence_when_ledger_has_gaps():
    ledger = EvidenceLedger(
        question="What is DeepResearch?",
        gaps=["No structured sources were extracted from the tool trace."],
    )
    profile = QueryProfile(
        query_type="analytical",
        audience="general",
        complexity="moderate",
        primary_report_type=ReportType.PRIMARY_ANALYST,
    )

    payload = render_bundle_payload(profile, ledger, [], termination="completed")

    assert payload["prediction"] == ""
    assert payload["confidence"] == "unknown"
    assert payload["report_bundle"]["reports"] == []
    assert payload["source_index"] == []


def test_render_bundle_payload_leaves_prediction_empty_when_primary_report_is_missing():
    ledger = EvidenceLedger(question="What is DeepResearch?")
    profile = QueryProfile(
        query_type="analytical",
        audience="general",
        complexity="moderate",
        primary_report_type=ReportType.PRIMARY_ANALYST,
    )
    reports = [
        ReportSection(
            report_type=ReportType.EXECUTIVE_BRIEF,
            title="Executive brief",
            summary="Short version",
            body_markdown="Executive body",
        )
    ]

    payload = render_bundle_payload(profile, ledger, reports, termination="completed")

    assert payload["prediction"] == ""
    assert payload["report_bundle"]["reports"] == [
        {
            "type": ReportType.EXECUTIVE_BRIEF.value,
            "title": "Executive brief",
            "summary": "Short version",
            "body_markdown": "Executive body",
            "source_ids": [],
        }
    ]


def test_render_bundle_payload_leaves_prediction_empty_when_primary_report_is_duplicated():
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
            title="Primary report A",
            summary="First answer",
            body_markdown="Primary body A",
        ),
        ReportSection(
            report_type=ReportType.PRIMARY_ANALYST,
            title="Primary report B",
            summary="Second answer",
            body_markdown="Primary body B",
        ),
    ]

    payload = render_bundle_payload(profile, ledger, reports, termination="completed")

    assert payload["prediction"] == ""
    assert payload["report_bundle"]["reports"] == [
        {
            "type": ReportType.PRIMARY_ANALYST.value,
            "title": "Primary report A",
            "summary": "First answer",
            "body_markdown": "Primary body A",
            "source_ids": [],
        },
        {
            "type": ReportType.PRIMARY_ANALYST.value,
            "title": "Primary report B",
            "summary": "Second answer",
            "body_markdown": "Primary body B",
            "source_ids": [],
        },
    ]
