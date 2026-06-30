from inference.prompt import SYSTEM_PROMPT
from inference.reporting.prompts import (
    ACTION_MEMO_PROMPT,
    DOSSIER_PROMPT,
    EXECUTIVE_BRIEF_PROMPT,
    RISKS_MEMO_PROMPT,
)


def test_system_prompt_emphasizes_evidence_first_research():
    lowered_prompt = SYSTEM_PROMPT.lower()

    assert "source diversity" in lowered_prompt
    assert "contradiction" in lowered_prompt
    assert "evidence" in lowered_prompt
    assert "<answer></answer>" in SYSTEM_PROMPT


def test_specialized_report_prompts_capture_report_intent():
    assert "executive brief" in EXECUTIVE_BRIEF_PROMPT.lower()
    assert "supplied evidence" in EXECUTIVE_BRIEF_PROMPT.lower()
    assert "contradictions" in DOSSIER_PROMPT.lower()
    assert "source" in DOSSIER_PROMPT.lower()
    assert "confidence limits" in RISKS_MEMO_PROMPT.lower()
    assert "recommended next steps" in ACTION_MEMO_PROMPT.lower()
