# Evaluation

This repository's supported runtime is API-only. Generate prediction JSONL files with `python -m inference.run_multi_react` or the `inference/run_cloud_infer.*` wrappers first, then evaluate those outputs with the scripts in this directory.

## Shared Judge Model Configuration

Set the judge model API credentials used by the evaluation scripts:

```bash
export API_KEY=your_judge_model_api_key
export BASE_URL=https://your-judge-model-endpoint/v1
```

## Humanity's Last Exam

Prediction records now remain backward compatible while carrying bundle metadata. A typical JSONL line looks like this:

```json
{
  "question": "What is DeepResearch?",
  "answer": "Reference answer",
  "messages": [{"role": "user", "content": "What is DeepResearch?"}],
  "prediction": "DeepResearch is an API-driven research agent.",
  "termination": "completed",
  "report_bundle": {
    "primary_report_type": "primary_analyst",
    "reports": [
      {
        "type": "primary_analyst",
        "title": "Primary Analyst",
        "summary": "DeepResearch is an API-driven research agent.",
        "body_markdown": "DeepResearch is an API-driven research agent.",
        "source_ids": []
      },
      {
        "type": "executive_brief",
        "title": "Executive Brief",
        "summary": "DeepResearch is an API-driven research agent.",
        "body_markdown": "DeepResearch is an API-driven research agent.",
        "source_ids": []
      }
    ]
  },
  "source_index": [],
  "confidence": "unknown"
}
```

Current behavior note: report routing determines which report types are present, but the batch payload does not yet contain separately synthesized per-report narratives. Today each report section reuses answer-derived text.

The evaluation scripts read `prediction` first. If that field is empty, they fall back to the `body_markdown` of the single report whose `type` matches `report_bundle.primary_report_type`.

Run the HLE evaluator against a single prediction file:

```bash
python evaluation/evaluate_hle_official.py \
  --input_fp path/to/predictions.jsonl \
  --tokenizer_path Alibaba-NLP/Tongyi-DeepResearch-30B-A3B
```

## DeepSearch-Style Benchmarks

`evaluate_deepsearch_official.py` expects a batch output folder containing rollout files such as `iter1.jsonl`, `iter2.jsonl`, and `iter3.jsonl`.

Those rollout files can now include `report_bundle`, `source_index`, and `confidence` alongside the legacy benchmark fields. This preserves compatibility with the existing evaluators while exposing the richer multi-report output for downstream inspection.

```bash
export OPENAI_API_KEY=your_openai_api_key
export OPENAI_API_BASE=https://your-openai-compatible-endpoint/v1

python evaluation/evaluate_deepsearch_official.py \
  --input_folder path/to/output_folder \
  --dataset browsecomp_en \
  --restore_result_path summary.jsonl
```

Local model paths and local serving flows are not part of the supported evaluation workflow in this repository.
