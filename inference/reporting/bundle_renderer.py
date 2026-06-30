from inference.reporting.models import EvidenceLedger, QueryProfile, ReportSection


def render_bundle_payload(
    profile: QueryProfile,
    ledger: EvidenceLedger,
    reports: list[ReportSection],
    termination: str,
) -> dict:
    primary_reports = [
        report
        for report in reports
        if report.report_type == profile.primary_report_type
    ]
    prediction = ""
    if len(primary_reports) == 1:
        prediction = primary_reports[0].body_markdown

    return {
        "prediction": prediction,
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
