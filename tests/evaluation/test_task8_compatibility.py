import pytest


@pytest.mark.parametrize(
    ("module_name", "prediction_getter"),
    [
        ("evaluation.evaluate_deepsearch_official", "get_prediction_text"),
        ("evaluation.evaluate_hle_official", "get_prediction_text"),
    ],
)
def test_evaluators_do_not_fall_back_to_gold_answer(module_name, prediction_getter):
    module = __import__(module_name, fromlist=[prediction_getter])

    prediction = getattr(module, prediction_getter)(
        {
            "question": "What is the capital of France?",
            "answer": "Gold Paris",
        }
    )

    assert prediction == ""


@pytest.mark.parametrize(
    ("module_name", "prediction_getter"),
    [
        ("evaluation.evaluate_deepsearch_official", "get_prediction_text"),
        ("evaluation.evaluate_hle_official", "get_prediction_text"),
    ],
)
def test_evaluators_do_not_fall_back_to_ambiguous_or_non_primary_bundle_reports(module_name, prediction_getter):
    module = __import__(module_name, fromlist=[prediction_getter])

    ambiguous_prediction = getattr(module, prediction_getter)(
        {
            "report_bundle": {
                "primary_report_type": "primary_analyst",
                "reports": [
                    {
                        "type": "primary_analyst",
                        "body_markdown": "Primary A",
                    },
                    {
                        "type": "primary_analyst",
                        "body_markdown": "Primary B",
                    },
                ],
            }
        }
    )
    non_primary_prediction = getattr(module, prediction_getter)(
        {
            "report_bundle": {
                "primary_report_type": "primary_analyst",
                "reports": [
                    {
                        "type": "executive_brief",
                        "body_markdown": "Executive-only fallback",
                    }
                ],
            }
        }
    )

    assert ambiguous_prediction == ""
    assert non_primary_prediction == ""


def test_deepsearch_evaluator_judge_falls_back_to_bundle_prediction_and_message_question(monkeypatch):
    import evaluation.evaluate_deepsearch_official as evaluator

    captured = {}

    class FakeResponse:
        choices = [type("Choice", (), {"message": {"content": "Correct"}})()]

    def fake_completion(*, model, messages, num_retries, **kwargs):
        captured["model"] = model
        captured["prompt"] = messages[0]["content"]
        captured["num_retries"] = num_retries
        return FakeResponse()

    monkeypatch.setattr(evaluator.litellm, "completion", fake_completion)
    monkeypatch.setattr(evaluator, "judge_prompt", "Q={question}\nA={correct_answer}\nR={response}", raising=False)
    monkeypatch.setattr(evaluator, "dataset", "gaia", raising=False)
    monkeypatch.setattr(evaluator, "judge_model", "openai/test-judge", raising=False)

    result = evaluator.call_llm_judge(
        {
            "answer": "Gold Paris",
            "messages": [
                {
                    "role": "user",
                    "content": "What is the capital of France?",
                }
            ],
            "report_bundle": {
                "primary_report_type": "primary_analyst",
                "reports": [
                    {
                        "type": "primary_analyst",
                        "body_markdown": "Model Paris",
                    }
                ],
            },
        }
    )

    assert result == {
        "question": "What is the capital of France?",
        "answer": "Gold Paris",
        "judgement": "Correct",
    }
    assert captured == {
        "model": "openai/test-judge",
        "prompt": "Q=What is the capital of France?\nA=Gold Paris\nR=Model Paris",
        "num_retries": 5,
    }


def test_hle_evaluator_process_item_falls_back_to_bundle_prediction(monkeypatch):
    import evaluation.evaluate_hle_official as evaluator

    observed = {}

    def fake_extract_answer(question, correct_answer, response):
        observed["question"] = question
        observed["correct_answer"] = correct_answer
        observed["response"] = response
        return {"correct": "yes"}

    class FakeTokenizer:
        def encode(self, text):
            return list(text)

    monkeypatch.setattr(evaluator, "extract_answer", fake_extract_answer)

    report = evaluator.process_item(
        {
            "question": "What is the capital of France?",
            "answer": "Gold Paris",
            "report_bundle": {
                "primary_report_type": "primary_analyst",
                "reports": [
                    {
                        "type": "primary_analyst",
                        "body_markdown": "Model Paris",
                    }
                ],
            },
        },
        FakeTokenizer(),
    )

    assert observed == {
        "question": "What is the capital of France?",
        "correct_answer": "Gold Paris",
        "response": "Model Paris",
    }
    assert report["acc"] == 1
    assert report["is_answer"] == 1
    assert report["turns"] == 0
