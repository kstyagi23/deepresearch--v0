import ast
import os
import re

import json5

from inference.reporting.models import EvidenceItem, EvidenceLedger, SourceRecord


LINK_RE = re.compile(r"\[(?P<title>[^\]]+)\]\((?P<url>https?://[^)]+)\)")
TOOL_CALL_RE = re.compile(r"<tool_call>(?P<body>.*?)</tool_call>", re.DOTALL)
TOOL_RESPONSE_RE = re.compile(r"<tool_response>(?P<body>.*?)</tool_response>", re.DOTALL)
VISIT_HEADER_RE = re.compile(
    r"The useful information in (?P<url>https?://\S+) for user goal (?P<goal>.*?) as follows:\s*(?:\r?\n){2}",
    re.DOTALL,
)
VISIT_FAILURE_MARKERS = (
    "The provided webpage content could not be accessed.",
    "The webpage content could not be processed, and therefore, no information is available.",
)


def _extract_tool_response_segments(content: object) -> list[str]:
    if not isinstance(content, str):
        return []

    return [
        match.group("body").strip()
        for match in TOOL_RESPONSE_RE.finditer(content)
        if match.group("body").strip()
    ]


def _extract_tool_calls(content: object) -> list[dict]:
    if not isinstance(content, str):
        return []

    tool_calls: list[dict] = []
    for match in TOOL_CALL_RE.finditer(content):
        body = match.group("body").strip()
        if not body:
            continue

        parsed: object
        try:
            parsed = json5.loads(body)
        except ValueError:
            try:
                parsed = ast.literal_eval(body)
            except (SyntaxError, ValueError):
                continue

        if isinstance(parsed, dict):
            tool_calls.append(parsed)

    return tool_calls


def _extract_string_sequence(segment: str) -> list[str] | None:
    normalized = segment.strip()
    if not normalized or normalized[0] not in "[(":
        return None

    try:
        parsed = ast.literal_eval(normalized)
    except (SyntaxError, ValueError):
        return None

    if isinstance(parsed, str):
        stripped = parsed.strip()
        return [stripped] if stripped else []

    if isinstance(parsed, (list, tuple)):
        return [item for item in parsed if isinstance(item, str) and item.strip()]

    return None


def _normalize_tool_response_segment(segment: str, string_sequence: list[str] | None = None) -> str:
    normalized = segment.strip()
    if not normalized:
        return ""

    if string_sequence is None:
        string_sequence = _extract_string_sequence(normalized)

    if string_sequence is not None:
        string_parts = [item.strip("\n") for item in string_sequence if item.strip()]
        if string_parts:
            return "\n".join(string_parts)

    return normalized


def _build_excerpt(segment: str, link_start: int) -> str:
    lines = segment.splitlines()
    if not lines:
        return ""

    cursor = 0
    link_line_index = 0
    source_line_indexes: list[int] = []
    for index, line in enumerate(lines):
        line_start = cursor
        line_end = line_start + len(line)
        if line_start <= link_start <= line_end:
            link_line_index = index
        if LINK_RE.search(line):
            source_line_indexes.append(index)
        cursor = line_end + 1

    next_source_line_index = len(lines)
    for index in source_line_indexes:
        if index > link_line_index:
            next_source_line_index = index
            break

    return "\n".join(lines[link_line_index:next_source_line_index]).strip()[:400]


def _build_visit_excerpt(segment: str) -> str:
    excerpt = segment.replace("\r\n", "\n")
    excerpt = excerpt.split("\n\nSummary:", 1)[0].strip()
    excerpt = excerpt.replace("as follows: \n", "as follows:\n")
    excerpt = excerpt.replace("Evidence in page: \n", "Evidence in page:\n")
    return excerpt[:400]


def _is_failed_visit_segment(segment: str) -> bool:
    return all(marker in segment for marker in VISIT_FAILURE_MARKERS)


def _extract_file_blocks(string_sequence: list[str] | None) -> list[tuple[str, str]]:
    if not string_sequence:
        return []

    file_blocks: list[tuple[str, str]] = []
    for item in string_sequence:
        block = item.strip()
        if not block.startswith("# File:"):
            continue

        header, separator, remainder = block.partition("\n")
        locator = header.removeprefix("# File:").strip()
        if not locator:
            continue

        excerpt = header if not separator else f"{header}\n{remainder}"
        file_blocks.append((locator, excerpt[:400]))

    return file_blocks


def _extract_parse_file_locators(tool_call: dict | None) -> list[str]:
    if not isinstance(tool_call, dict) or tool_call.get("name") != "parse_file":
        return []

    arguments = tool_call.get("arguments", {})
    files = arguments.get("files", []) if isinstance(arguments, dict) else []
    if isinstance(files, str):
        files = [files]

    return [file_name for file_name in files if isinstance(file_name, str) and file_name.strip()]


def _build_parse_file_fallback_excerpt(
    string_sequence: list[str] | None,
    normalized_segment: str,
) -> str | None:
    if not normalized_segment:
        return None

    if string_sequence is None:
        lines = [line.strip() for line in normalized_segment.splitlines() if line.strip()]
    else:
        lines = [item.strip() for item in string_sequence if item.strip()]

    content_lines = [
        line
        for line in lines
        if line != "File content:" and not line.startswith("File token number:")
    ]
    if not content_lines:
        return None

    if any(line.startswith("Error executing tool:") for line in content_lines):
        return None

    if all(line.startswith("# Error processing ") for line in content_lines):
        return None

    return normalized_segment[:400]


def _append_source(
    ledger: EvidenceLedger,
    source_ids_by_locator: dict[str, str],
    *,
    title: str,
    locator: str,
    source_type: str,
    excerpt: str,
) -> None:
    if locator in source_ids_by_locator:
        return

    source_id = f"src_{len(ledger.sources) + 1}"
    source_ids_by_locator[locator] = source_id
    ledger.sources.append(
        SourceRecord(
            source_id=source_id,
            title=title,
            locator=locator,
            source_type=source_type,
        )
    )
    ledger.evidence_items.append(
        EvidenceItem(
            evidence_id=f"ev_{len(ledger.evidence_items) + 1}",
            source_id=source_id,
            excerpt=excerpt,
        )
    )


def build_evidence_ledger(question: str, messages: list[dict]) -> EvidenceLedger:
    ledger = EvidenceLedger(question=question)
    source_ids_by_locator: dict[str, str] = {}
    pending_tool_call: dict | None = None

    for message in messages:
        tool_calls = _extract_tool_calls(message.get("content", ""))
        if tool_calls:
            pending_tool_call = tool_calls[-1]

        for segment in _extract_tool_response_segments(message.get("content", "")):
            string_sequence = _extract_string_sequence(segment)
            normalized_segment = _normalize_tool_response_segment(segment, string_sequence)

            for match in LINK_RE.finditer(normalized_segment):
                _append_source(
                    ledger,
                    source_ids_by_locator,
                    title=match.group("title"),
                    locator=match.group("url"),
                    source_type="web",
                    excerpt=_build_excerpt(normalized_segment, match.start()),
                )

            visit_matches = list(VISIT_HEADER_RE.finditer(normalized_segment))
            for index, match in enumerate(visit_matches):
                block_end = (
                    visit_matches[index + 1].start()
                    if index + 1 < len(visit_matches)
                    else len(normalized_segment)
                )
                visit_segment = normalized_segment[match.start():block_end].strip()
                if _is_failed_visit_segment(visit_segment):
                    continue
                _append_source(
                    ledger,
                    source_ids_by_locator,
                    title=match.group("url"),
                    locator=match.group("url"),
                    source_type="web",
                    excerpt=_build_visit_excerpt(visit_segment),
                )

            explicit_file_blocks = _extract_file_blocks(string_sequence)
            for locator, excerpt in explicit_file_blocks:
                _append_source(
                    ledger,
                    source_ids_by_locator,
                    title=os.path.basename(locator.rstrip("\\/")) or locator,
                    locator=locator,
                    source_type="file",
                    excerpt=excerpt,
                )

            if not explicit_file_blocks:
                parse_file_locators = _extract_parse_file_locators(pending_tool_call)
                excerpt = _build_parse_file_fallback_excerpt(
                    string_sequence,
                    normalized_segment,
                )
                if len(parse_file_locators) == 1 and excerpt:
                    locator = parse_file_locators[0]
                    _append_source(
                        ledger,
                        source_ids_by_locator,
                        title=os.path.basename(locator.rstrip("\\/")) or locator,
                        locator=locator,
                        source_type="file",
                        excerpt=excerpt,
                    )

            pending_tool_call = None

    if not ledger.sources:
        ledger.gaps.append("No structured sources were extracted from the tool trace.")

    return ledger
