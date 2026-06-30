import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import concurrent.futures
from datetime import datetime
import math
from pathlib import Path
import threading
import time

from dotenv import load_dotenv
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = REPO_ROOT / ".env"


def load_repo_environment() -> Path:
    load_dotenv(ENV_FILE)
    return ENV_FILE


def dataset_output_name(dataset_path: str) -> str:
    dataset_filename = os.path.basename(dataset_path.replace("\\", "/").rstrip("/"))
    dataset_name, _ = os.path.splitext(dataset_filename)
    return dataset_name or dataset_filename or "dataset"


def build_dataset_output_dir(output_base: str, model: str, dataset_path: str) -> str:
    model_name = os.path.basename(model.rstrip("/\\")) or "model"
    return os.path.join(output_base, f"{model_name}_sglang", dataset_output_name(dataset_path))


def extract_question(item: dict) -> str:
    question = (item.get("question") or "").strip()
    if question:
        return question

    for message in item.get("messages") or []:
        if message.get("role") != "user":
            continue

        content = (message.get("content") or "").strip()
        if not content:
            continue
        if "User:" in content:
            return content.split("User:", 1)[1].strip()
        return content

    return ""


def extract_prediction(result: dict) -> str:
    prediction = result.get("prediction")
    if isinstance(prediction, str) and prediction.strip():
        return prediction.strip()

    bundle = result.get("report_bundle") or {}
    primary_report_type = bundle.get("primary_report_type")
    reports = bundle.get("reports") or []
    primary_bodies = [
        (report.get("body_markdown") or "").strip()
        for report in reports
        if report.get("type") == primary_report_type and (report.get("body_markdown") or "").strip()
    ]
    if len(primary_bodies) == 1:
        return primary_bodies[0]

    answer = result.get("answer")
    if isinstance(answer, str) and answer.strip():
        return answer.strip()

    return ""


def normalize_batch_result(result: dict, item: dict, rollout_idx: int) -> dict:
    question = extract_question(item)
    normalized = dict(result or {})
    prediction = extract_prediction(normalized)
    messages = normalized.get("messages")
    if not messages:
        messages = [{"role": "user", "content": question}] if question else []

    normalized["question"] = question
    normalized["answer"] = item.get("answer", "")
    normalized["messages"] = messages
    normalized["prediction"] = prediction
    normalized.setdefault("termination", "unknown")
    normalized["rollout_idx"] = rollout_idx
    normalized["rollout_id"] = rollout_idx
    return normalized


def main() -> None:
    load_repo_environment()

    # Load the agent after .env so import-time API config is populated.
    from .react_agent import MultiTurnReactAgent

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--dataset", type=str, default="gaia")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--presence_penalty", type=float, default=1.1)
    parser.add_argument("--max_workers", type=int, default=20)
    parser.add_argument("--roll_out_count", type=int, default=3)
    parser.add_argument("--total_splits", type=int, default=1)
    parser.add_argument("--worker_split", type=int, default=1)
    args = parser.parse_args()

    model = args.model
    output_base = args.output
    roll_out_count = args.roll_out_count
    total_splits = args.total_splits
    worker_split = args.worker_split

    # Validate worker_split
    if worker_split < 1 or worker_split > total_splits:
        print(f"Error: worker_split ({worker_split}) must be between 1 and total_splits ({total_splits})")
        exit(1)

    model_name = os.path.basename(model.rstrip('/\\')) or "model"
    dataset_dir = build_dataset_output_dir(output_base, model, args.dataset)

    os.makedirs(dataset_dir, exist_ok=True)

    print(f"Model name: {model_name}")
    print(f"Data set path: {args.dataset}")
    print(f"Output directory: {dataset_dir}")
    print(f"Number of rollouts: {roll_out_count}")
    print(f"Data splitting: {worker_split}/{total_splits}")

    data_filepath = f"{args.dataset}"
    try:
        if data_filepath.endswith(".json"):
            with open(data_filepath, "r", encoding="utf-8") as f:
                items = json.load(f)
            if not isinstance(items, list):
                raise ValueError("Input JSON must be a list of objects.")
            if items and not isinstance(items[0], dict):
                raise ValueError("Input JSON list items must be objects.")
        elif data_filepath.endswith(".jsonl"):
            with open(data_filepath, "r", encoding="utf-8") as f:
                items = [json.loads(line) for line in f]
        else:
            raise ValueError("Unsupported file extension. Please use .json or .jsonl files.")
        items = items
    except FileNotFoundError:
        print(f"Error: Input file not found at {data_filepath}")
        exit(1)
    except (json.JSONDecodeError, ValueError) as e:
        print(f"Error reading or parsing input file {data_filepath}: {e}")
        exit(1)

    # Apply data splitting
    total_items = len(items)
    items_per_split = math.ceil(total_items / total_splits)
    start_idx = (worker_split - 1) * items_per_split
    end_idx = min(worker_split * items_per_split, total_items)

    # Split the dataset
    items = items[start_idx:end_idx]

    print(f"Total items in dataset: {total_items}")
    print(f"Processing items {start_idx} to {end_idx-1} ({len(items)} items)")

    if total_splits > 1:
        # Add split suffix to output files when using splits
        output_files = {i: os.path.join(dataset_dir, f"iter{i}_split{worker_split}of{total_splits}.jsonl") for i in range(1, roll_out_count + 1)}
    else:
        output_files = {i: os.path.join(dataset_dir, f"iter{i}.jsonl") for i in range(1, roll_out_count + 1)}

    processed_queries_per_rollout = {}

    for rollout_idx in range(1, roll_out_count + 1):
        output_file = output_files[rollout_idx]
        processed_queries = set()
        if os.path.exists(output_file):
            try:
                with open(output_file, "r", encoding="utf-8") as f:
                    for line in f:
                        try:
                            data = json.loads(line)
                            if "question" in data and "error" not in data:
                                processed_queries.add(data["question"].strip())
                        except json.JSONDecodeError:
                            print(f"Warning: Skipping invalid line in output file: {line.strip()}")
            except FileNotFoundError:
                pass
        processed_queries_per_rollout[rollout_idx] = processed_queries

    tasks_to_run_all = []
    per_rollout_task_counts = {i: 0 for i in range(1, roll_out_count + 1)}
    # Port no longer needed for cloud API mode
    for rollout_idx in range(1, roll_out_count + 1):
        processed_queries = processed_queries_per_rollout[rollout_idx]
        for item in items:
            question = extract_question(item)
            if question:
                item["question"] = question
            if not question:
                print(f"Warning: Skipping item with empty question: {item}")
                continue

            if question not in processed_queries:
                tasks_to_run_all.append({
                    "item": item.copy(),
                    "rollout_idx": rollout_idx,
                    "planning_port": None,  # Not used in cloud mode
                })
                per_rollout_task_counts[rollout_idx] += 1

    print(f"Total questions in current split: {len(items)}")
    for rollout_idx in range(1, roll_out_count + 1):
        print(f"Rollout {rollout_idx}: already successfully processed: {len(processed_queries_per_rollout[rollout_idx])}, to run: {per_rollout_task_counts[rollout_idx]}")

    if not tasks_to_run_all:
        print("All rollouts have been completed and no execution is required.")
    else:
        llm_cfg = {
            'model': model,
            'generate_cfg': {
                'max_input_tokens': 320000,
                'max_retries': 10,
                'temperature': args.temperature,
                'top_p': args.top_p,
                'presence_penalty': args.presence_penalty
            },
            'model_type': 'qwen_dashscope'
        }

        test_agent = MultiTurnReactAgent(
            llm=llm_cfg,
            function_list=["search", "visit", "google_scholar", "PythonInterpreter"]
        )

        write_locks = {i: threading.Lock() for i in range(1, roll_out_count + 1)}

        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            future_to_task = {
                executor.submit(
                    test_agent._run,
                    task,
                    model
                ): task for task in tasks_to_run_all
            }

            for future in tqdm(as_completed(future_to_task), total=len(tasks_to_run_all), desc="Processing All Rollouts"):
                task_info = future_to_task[future]
                rollout_idx = task_info["rollout_idx"]
                output_file = output_files[rollout_idx]
                try:
                    result = normalize_batch_result(future.result(), task_info["item"], rollout_idx)
                    with write_locks[rollout_idx]:
                        with open(output_file, "a", encoding="utf-8") as f:
                            f.write(json.dumps(result, ensure_ascii=False) + "\n")
                except concurrent.futures.TimeoutError:
                    question = extract_question(task_info["item"])
                    print(f'Timeout (>1800s): "{question}" (Rollout {rollout_idx})')
                    future.cancel()
                    error_result = normalize_batch_result(
                        {
                            "error": "Timeout (>1800s)",
                            "prediction": "[Failed]",
                            "termination": "timeout",
                        },
                        task_info["item"],
                        rollout_idx,
                    )
                    with write_locks[rollout_idx]:
                        with open(output_file, "a", encoding="utf-8") as f:
                            f.write(json.dumps(error_result, ensure_ascii=False) + "\n")
                except Exception as exc:
                    question = extract_question(task_info["item"])
                    print(f'Task for question "{question}" (Rollout {rollout_idx}) generated an exception: {exc}')
                    error_result = normalize_batch_result(
                        {
                            "error": f"Future resolution failed: {exc}",
                            "prediction": "[Failed]",
                            "termination": "error",
                        },
                        task_info["item"],
                        rollout_idx,
                    )
                    print("===============================")
                    print(error_result)
                    print("===============================")
                    with write_locks[rollout_idx]:
                        with open(output_file, "a", encoding="utf-8") as f:
                            f.write(json.dumps(error_result, ensure_ascii=False) + "\n")

        print("\nAll tasks completed!")

    print(f"\nAll {roll_out_count} rollouts completed!")


if __name__ == "__main__":
    main()
