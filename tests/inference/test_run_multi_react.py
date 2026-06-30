from inference.run_multi_react import normalize_batch_result


def test_normalize_batch_result_preserves_legacy_fields_for_bundle_payload():
    result = normalize_batch_result(
        {
            "report_bundle": {
                "primary_report_type": "primary_analyst",
                "reports": [
                    {
                        "type": "primary_analyst",
                        "title": "Primary Analyst",
                        "summary": "Model Paris",
                        "body_markdown": "Model Paris",
                        "source_ids": [],
                    }
                ],
            },
            "termination": "completed",
            "source_index": [],
            "confidence": "unknown",
        },
        {
            "messages": [
                {
                    "role": "user",
                    "content": "User: What is the capital of France?",
                }
            ],
            "answer": "Gold Paris",
        },
        rollout_idx=2,
    )

    assert result == {
        "question": "What is the capital of France?",
        "answer": "Gold Paris",
        "messages": [
            {
                "role": "user",
                "content": "What is the capital of France?",
            }
        ],
        "prediction": "Model Paris",
        "termination": "completed",
        "rollout_idx": 2,
        "rollout_id": 2,
        "report_bundle": {
            "primary_report_type": "primary_analyst",
            "reports": [
                {
                    "type": "primary_analyst",
                    "title": "Primary Analyst",
                    "summary": "Model Paris",
                    "body_markdown": "Model Paris",
                    "source_ids": [],
                }
            ],
        },
        "source_index": [],
        "confidence": "unknown",
    }
