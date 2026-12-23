"""Run the Task 1 Zero-shot baseline on the first few exam questions."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.config import load_config
from src.data_loader import load_dataset
from src.evaluation import calculate_accuracy, extract_answer, is_correct
from src.llm_client import generate_response, get_llm
from src.prompting import build_prompt, load_template

# Change this value to run more questions. Override with NUM_QUESTIONS if needed.
NUM_QUESTIONS = 3

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "raw" / "1.exam.json"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_CSV = RESULTS_DIR / "zero_shot_results.csv"
METADATA_JSON = RESULTS_DIR / "zero_shot_metadata.json"


def run_baseline(num_questions: int = NUM_QUESTIONS) -> pd.DataFrame:
    """Run Zero-shot prompting on the first ``num_questions`` questions."""

    config = load_config()
    dataset = load_dataset(DATA_PATH)

    if num_questions <= 0:
        raise ValueError("num_questions must be a positive integer.")

    questions = dataset[:num_questions]
    if not questions:
        raise ValueError("No questions selected from the dataset.")

    template = load_template()
    llm = get_llm(config)
    results = []

    for index, question in enumerate(tqdm(questions, desc="Zero-shot baseline"), start=1):
        prompt = build_prompt(question, template)

        start = time.perf_counter()
        raw_response = generate_response(llm, prompt)
        response_time = time.perf_counter() - start

        predicted = extract_answer(raw_response)
        truth = question.get("answer")
        correct = is_correct(predicted, truth)

        results.append(
            {
                "question_id": index,
                "question": question.get("question", ""),
                "question_type": question.get("question_type", ""),
                "ground_truth": truth,
                "raw_response": raw_response,
                "predicted_answer": predicted,
                "is_correct": correct,
                "response_time": round(response_time, 4),
            }
        )

    dataframe = pd.DataFrame(
        results,
        columns=[
            "question_id",
            "question",
            "question_type",
            "ground_truth",
            "raw_response",
            "predicted_answer",
            "is_correct",
            "response_time",
        ],
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(RESULTS_CSV, index=False, encoding="utf-8-sig")

    correct_count = int(dataframe["is_correct"].sum())
    accuracy = calculate_accuracy(correct_count, len(dataframe))

    metadata = {
        "task": "Task 1 - Chinese Pharmacist Qualification Examination",
        "method": "Zero-shot",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dataset": str(DATA_PATH),
        "num_questions": len(dataframe),
        "model": config.model,
        "base_url": config.base_url,
        "temperature": config.temperature,
        "top_p": config.top_p,
        "max_tokens": config.max_tokens,
        "correct": correct_count,
        "accuracy": accuracy,
        "results_csv": str(RESULTS_CSV),
    }
    METADATA_JSON.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return dataframe


def main() -> None:
    try:
        dataframe = run_baseline(NUM_QUESTIONS)
    except Exception as exc:
        print(f"Baseline failed: {exc}")
        raise SystemExit(1) from exc

    correct_count = int(dataframe["is_correct"].sum())
    accuracy = calculate_accuracy(correct_count, len(dataframe))

    pd.set_option("display.max_colwidth", 60)
    print("\nResults:")
    print(
        dataframe[
            ["question_id", "ground_truth", "predicted_answer", "is_correct", "response_time"]
        ].to_string(index=False)
    )
    print(f"\nAccuracy: {accuracy:.2%} ({correct_count}/{len(dataframe)})")
    print(f"Results saved to: {RESULTS_CSV}")
    print(f"Experiment metadata saved to: {METADATA_JSON}")


if __name__ == "__main__":
    main()
