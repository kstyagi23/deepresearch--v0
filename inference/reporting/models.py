from dataclasses import dataclass, field
from enum import Enum


class ReportType(str, Enum):
    PRIMARY_ANALYST = "primary_analyst"
    EXECUTIVE_BRIEF = "executive_brief"
    RESEARCH_DOSSIER = "research_dossier"
    SOURCE_APPENDIX = "source_appendix"
    RISKS_MEMO = "risks_memo"
    ACTION_MEMO = "action_memo"


@dataclass
class QueryProfile:
    query_type: str
    audience: str
    complexity: str
    primary_report_type: ReportType
    bundle_policy: str = "adaptive"
    decision_required: bool = False
    time_sensitivity: str = "normal"


@dataclass
class SourceRecord:
    source_id: str
    title: str
    locator: str
    source_type: str
    published_at: str | None = None


@dataclass
class ReportSection:
    report_type: ReportType
    title: str
    summary: str
    body_markdown: str
    source_ids: list[str] = field(default_factory=list)


@dataclass
class EvidenceItem:
    evidence_id: str
    source_id: str
    excerpt: str


@dataclass
class EvidenceLedger:
    question: str
    sources: list[SourceRecord] = field(default_factory=list)
    evidence_items: list[EvidenceItem] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
