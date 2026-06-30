from inference.reporting.models import QueryProfile, ReportType


def select_report_types(profile: QueryProfile) -> list[ReportType]:
    reports = [ReportType.PRIMARY_ANALYST, ReportType.EXECUTIVE_BRIEF]

    if profile.complexity != "simple":
        reports.extend([ReportType.RESEARCH_DOSSIER, ReportType.SOURCE_APPENDIX])

    if profile.decision_required:
        reports.append(ReportType.ACTION_MEMO)

    return reports
