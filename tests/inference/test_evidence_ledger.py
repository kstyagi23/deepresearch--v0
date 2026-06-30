from inference.reporting.evidence_ledger import build_evidence_ledger
from inference.reporting.models import EvidenceItem


def test_build_evidence_ledger_extracts_sources_from_tool_trace():
    messages = [
        {
            "role": "assistant",
            "content": '<tool_call>{"name":"search","arguments":{"query":["deep research"]}}</tool_call>',
        },
        {
            "role": "user",
            "content": "<tool_response>1. [Example](https://example.com)\nDate published: 2026-01-01\nImportant evidence.</tool_response>",
        },
    ]

    ledger = build_evidence_ledger("What is DeepResearch?", messages)

    assert ledger.question == "What is DeepResearch?"
    assert len(ledger.sources) == 1
    assert ledger.sources[0].locator == "https://example.com"
    assert ledger.sources[0].title == "Example"
    assert ledger.evidence_items == [
        EvidenceItem(
            evidence_id="ev_1",
            source_id="src_1",
            excerpt="1. [Example](https://example.com)\nDate published: 2026-01-01\nImportant evidence.",
        )
    ]
    assert ledger.gaps == []


def test_build_evidence_ledger_deduplicates_repeated_links_and_tracks_gap_when_empty():
    duplicate_messages = [
        {
            "role": "user",
            "content": "<tool_response>[Example](https://example.com) first mention</tool_response>",
        },
        {
            "role": "assistant",
            "content": "<tool_response>[Example Again](https://example.com) second mention</tool_response>",
        },
    ]

    duplicate_ledger = build_evidence_ledger("What is DeepResearch?", duplicate_messages)

    assert [source.locator for source in duplicate_ledger.sources] == ["https://example.com"]
    assert duplicate_ledger.evidence_items == [
        EvidenceItem(
            evidence_id="ev_1",
            source_id="src_1",
            excerpt="[Example](https://example.com) first mention",
        )
    ]

    empty_ledger = build_evidence_ledger(
        "What is DeepResearch?",
        [{"role": "assistant", "content": "<tool_response>No links here.</tool_response>"}],
    )

    assert empty_ledger.sources == []
    assert empty_ledger.evidence_items == []
    assert empty_ledger.gaps == [
        "No structured sources were extracted from the tool trace."
    ]


def test_build_evidence_ledger_ignores_links_outside_tool_responses():
    messages = [
        {
            "role": "system",
            "content": "Use [System Link](https://system.example.com) for formatting only.",
        },
        {
            "role": "user",
            "content": "Can you inspect [User Link](https://user.example.com)?",
        },
        {
            "role": "assistant",
            "content": '<tool_call>{"name":"visit","arguments":{"url":"https://tool-call.example.com"}}</tool_call>',
        },
        {
            "role": "assistant",
            "content": "Here is [Assistant Link](https://assistant.example.com) in prose.",
        },
        {
            "role": "user",
            "content": "prefix <tool_response>[Tool Source](https://tool.example.com)\nRelevant fact.</tool_response> suffix [Outside Link](https://outside.example.com)",
        },
    ]

    ledger = build_evidence_ledger("What is DeepResearch?", messages)

    assert [source.locator for source in ledger.sources] == ["https://tool.example.com"]
    assert ledger.evidence_items == [
        EvidenceItem(
            evidence_id="ev_1",
            source_id="src_1",
            excerpt="[Tool Source](https://tool.example.com)\nRelevant fact.",
        )
    ]
    assert ledger.gaps == []


def test_build_evidence_ledger_extracts_sources_from_visit_plain_text_tool_output():
    messages = [
        {
            "role": "user",
            "content": (
                "<tool_response>The useful information in https://visit.example.com/report "
                "for user goal evaluate the primary source as follows: \n\n"
                "Evidence in page: \nThe report states that the pilot reduced latency by 40%.\n\n"
                "Summary: \nThe page supports the claim with direct measurements.\n\n"
                "</tool_response>"
            ),
        }
    ]

    ledger = build_evidence_ledger("What is DeepResearch?", messages)

    assert [source.locator for source in ledger.sources] == [
        "https://visit.example.com/report"
    ]
    assert ledger.sources[0].source_type == "web"
    assert ledger.evidence_items == [
        EvidenceItem(
            evidence_id="ev_1",
            source_id="src_1",
            excerpt=(
                "The useful information in https://visit.example.com/report for user goal "
                "evaluate the primary source as follows:\n\n"
                "Evidence in page:\n"
                "The report states that the pilot reduced latency by 40%."
            ),
        )
    ]
    assert ledger.gaps == []


def test_build_evidence_ledger_extracts_visit_source_when_goal_spans_multiple_lines():
    messages = [
        {
            "role": "user",
            "content": (
                "<tool_response>The useful information in https://visit.example.com/multiline "
                "for user goal compare vendor pricing\n"
                "and contractual lock-in as follows: \n\n"
                "Evidence in page: \nThe pricing table shows annual commitments for the lowest tier.\n\n"
                "Summary: \nThe page documents the lock-in terms directly.\n\n"
                "</tool_response>"
            ),
        }
    ]

    ledger = build_evidence_ledger("What is DeepResearch?", messages)

    assert [source.locator for source in ledger.sources] == [
        "https://visit.example.com/multiline"
    ]
    assert ledger.evidence_items == [
        EvidenceItem(
            evidence_id="ev_1",
            source_id="src_1",
            excerpt=(
                "The useful information in https://visit.example.com/multiline for user goal "
                "compare vendor pricing\n"
                "and contractual lock-in as follows:\n\n"
                "Evidence in page:\n"
                "The pricing table shows annual commitments for the lowest tier."
            ),
        )
    ]
    assert ledger.gaps == []


def test_build_evidence_ledger_does_not_create_visit_source_for_failed_visit_output():
    messages = [
        {
            "role": "user",
            "content": (
                "<tool_response>The useful information in https://visit.example.com/unreachable "
                "for user goal inspect the primary source as follows: \n\n"
                "Evidence in page: \n"
                "The provided webpage content could not be accessed. Please check the URL or file format.\n\n"
                "Summary: \n"
                "The webpage content could not be processed, and therefore, no information is available.\n\n"
                "</tool_response>"
            ),
        }
    ]

    ledger = build_evidence_ledger("What is DeepResearch?", messages)

    assert ledger.sources == []
    assert ledger.evidence_items == []
    assert ledger.gaps == [
        "No structured sources were extracted from the tool trace."
    ]


def test_build_evidence_ledger_extracts_file_sources_from_parse_file_tool_output():
    messages = [
        {
            "role": "user",
            "content": (
                "<tool_response>['File token number: 9\\nFile content:\\n', "
                "'# File: quarterly_report.pdf\\nRevenue increased 20% year over year.\\n"
                "The company attributed the growth to enterprise renewals.']</tool_response>"
            ),
        }
    ]

    ledger = build_evidence_ledger("What is DeepResearch?", messages)

    assert [source.locator for source in ledger.sources] == ["quarterly_report.pdf"]
    assert ledger.sources[0].title == "quarterly_report.pdf"
    assert ledger.sources[0].source_type == "file"
    assert ledger.evidence_items == [
        EvidenceItem(
            evidence_id="ev_1",
            source_id="src_1",
            excerpt=(
                "# File: quarterly_report.pdf\n"
                "Revenue increased 20% year over year.\n"
                "The company attributed the growth to enterprise renewals."
            ),
        )
    ]
    assert ledger.gaps == []


def test_build_evidence_ledger_uses_adjacent_parse_file_tool_call_for_compressed_output():
    messages = [
        {
            "role": "assistant",
            "content": (
                '<tool_call>{"name":"parse_file","arguments":{"files":['
                '"compressed_report.pdf"]}}</tool_call>'
            ),
        },
        {
            "role": "user",
            "content": (
                "<tool_response>['File token number: 11\\nFile content:\\n', "
                "'Revenue increased 20% year over year.\\n"
                "The company attributed growth to enterprise renewals.']</tool_response>"
            ),
        },
    ]

    ledger = build_evidence_ledger("What is DeepResearch?", messages)

    assert [source.locator for source in ledger.sources] == ["compressed_report.pdf"]
    assert ledger.sources[0].title == "compressed_report.pdf"
    assert ledger.sources[0].source_type == "file"
    assert ledger.evidence_items == [
        EvidenceItem(
            evidence_id="ev_1",
            source_id="src_1",
            excerpt=(
                "File token number: 11\nFile content:\n"
                "Revenue increased 20% year over year.\n"
                "The company attributed growth to enterprise renewals."
            ),
        )
    ]
    assert ledger.gaps == []


def test_build_evidence_ledger_parses_adjacent_json5_style_tool_call_for_compressed_output():
    messages = [
        {
            "role": "assistant",
            "content": (
                "<tool_call>{name: 'parse_file', arguments: {files: ['compressed_report.pdf',],},}"
                "</tool_call>"
            ),
        },
        {
            "role": "user",
            "content": (
                "<tool_response>['File token number: 11\\nFile content:\\n', "
                "'Revenue increased 20% year over year.\\n"
                "The company attributed growth to enterprise renewals.']</tool_response>"
            ),
        },
    ]

    ledger = build_evidence_ledger("What is DeepResearch?", messages)

    assert [source.locator for source in ledger.sources] == ["compressed_report.pdf"]
    assert ledger.sources[0].title == "compressed_report.pdf"
    assert ledger.sources[0].source_type == "file"
    assert ledger.evidence_items == [
        EvidenceItem(
            evidence_id="ev_1",
            source_id="src_1",
            excerpt=(
                "File token number: 11\nFile content:\n"
                "Revenue increased 20% year over year.\n"
                "The company attributed growth to enterprise renewals."
            ),
        )
    ]
    assert ledger.gaps == []


def test_build_evidence_ledger_does_not_split_file_source_on_literal_file_marker_in_content():
    messages = [
        {
            "role": "user",
            "content": (
                "<tool_response>['File token number: 16\\nFile content:\\n', "
                "'# File: report.pdf\\nExecutive summary.\\nA literal heading in the file says:"
                "\\n# File: appendix\\nBut this is content, not a second source.']</tool_response>"
            ),
        }
    ]

    ledger = build_evidence_ledger("What is DeepResearch?", messages)

    assert [source.locator for source in ledger.sources] == ["report.pdf"]
    assert ledger.evidence_items == [
        EvidenceItem(
            evidence_id="ev_1",
            source_id="src_1",
            excerpt=(
                "# File: report.pdf\nExecutive summary.\nA literal heading in the file says:\n"
                "# File: appendix\nBut this is content, not a second source."
            ),
        )
    ]
    assert ledger.gaps == []


def test_build_evidence_ledger_does_not_create_file_source_for_parse_file_failure_output():
    messages = [
        {
            "role": "assistant",
            "content": (
                '<tool_call>{"name":"parse_file","arguments":{"files":['
                '"broken_report.pdf"]}}</tool_call>'
            ),
        },
        {
            "role": "user",
            "content": (
                "<tool_response>['File token number: 5\\nFile content:\\n', "
                "'# Error processing broken_report.pdf: Document parsing failed']</tool_response>"
            ),
        },
    ]

    ledger = build_evidence_ledger("What is DeepResearch?", messages)

    assert ledger.sources == []
    assert ledger.evidence_items == []
    assert ledger.gaps == [
        "No structured sources were extracted from the tool trace."
    ]


def test_build_evidence_ledger_does_not_create_file_source_for_generic_parse_file_tool_error():
    messages = [
        {
            "role": "assistant",
            "content": (
                '<tool_call>{"name":"parse_file","arguments":{"files":['
                '"broken_report.pdf"]}}</tool_call>'
            ),
        },
        {
            "role": "user",
            "content": "<tool_response>Error executing tool: Document parsing failed</tool_response>",
        },
    ]

    ledger = build_evidence_ledger("What is DeepResearch?", messages)

    assert ledger.sources == []
    assert ledger.evidence_items == []
    assert ledger.gaps == [
        "No structured sources were extracted from the tool trace."
    ]


def test_build_evidence_ledger_does_not_invent_multi_file_provenance_from_compressed_output():
    messages = [
        {
            "role": "assistant",
            "content": (
                '<tool_call>{"name":"parse_file","arguments":{"files":['
                '"first.pdf","second.pdf"]}}</tool_call>'
            ),
        },
        {
            "role": "user",
            "content": (
                "<tool_response>['File token number: 12\\nFile content:\\n', "
                "'Combined excerpt about quarterly growth and renewal rates.']</tool_response>"
            ),
        },
    ]

    ledger = build_evidence_ledger("What is DeepResearch?", messages)

    assert ledger.sources == []
    assert ledger.evidence_items == []
    assert ledger.gaps == [
        "No structured sources were extracted from the tool trace."
    ]


def test_build_evidence_ledger_creates_source_specific_excerpts_for_multi_link_tool_response():
    messages = [
        {
            "role": "user",
            "content": "<tool_response>1. [Alpha](https://alpha.example.com)\nAlpha finding.\n\n2. [Beta](https://beta.example.com)\nBeta finding.</tool_response>",
        }
    ]

    ledger = build_evidence_ledger("What is DeepResearch?", messages)

    assert [source.locator for source in ledger.sources] == [
        "https://alpha.example.com",
        "https://beta.example.com",
    ]
    assert ledger.evidence_items == [
        EvidenceItem(
            evidence_id="ev_1",
            source_id="src_1",
            excerpt="1. [Alpha](https://alpha.example.com)\nAlpha finding.",
        ),
        EvidenceItem(
            evidence_id="ev_2",
            source_id="src_2",
            excerpt="2. [Beta](https://beta.example.com)\nBeta finding.",
        ),
    ]
    assert ledger.evidence_items[0].excerpt != ledger.evidence_items[1].excerpt
