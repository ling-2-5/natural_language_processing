"""Modular experiment runner for Zero-shot, Few-shot, and CoT."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
from tqdm import tqdm

from src.config import load_config
from src.data_loader import load_dataset
from src.evaluation import calculate_accuracy, extract_answer, is_correct
from src.llm_client import generate_response, get_llm
from src.prompting import (
    COT_PROMPT_PATH,
    FEW_SHOT_PROMPT_PATH,
    ZERO_SHOT_PROMPT_PATH,
    build_cot_prompt,
    build_few_shot_prompt,
    build_prompt,
    load_template,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "1.exam.json"
RESULTS_DIR = BASE_DIR / "results"

DEMONSTRATION_COUNT = 5
EVALUATION_START_ID = DEMONSTRATION_COUNT + 1

RESULT_COLUMNS = [
    "question_id",
    "question_type",
    "question",
    "ground_truth",
    "raw_response",
    "predicted_answer",
    "is_correct",
    "response_time",
]


@dataclass(frozen=True)
class MethodSpec:
    """Prompt and output configuration for one experiment method."""

    key: str
    display_name: str
    prompt_path: Path
    results_filename: str
    metadata_filename: str


METHOD_SPECS: dict[str, MethodSpec] = {
    "zero_shot": MethodSpec(
        key="zero_shot",
        display_name="Zero-shot",
        prompt_path=ZERO_SHOT_PROMPT_PATH,
        results_filename="zero_shot_results.csv",
        metadata_filename="zero_shot_metadata.json",
    ),
    "few_shot": MethodSpec(
        key="few_shot",
        display_name="Few-shot",
        prompt_path=FEW_SHOT_PROMPT_PATH,
        results_filename="few_shot_results.csv",
        metadata_filename="few_shot_metadata.json",
    ),
    "cot": MethodSpec(
        key="cot",
        display_name="Chain-of-Thought",
        prompt_path=COT_PROMPT_PATH,
        results_filename="cot_results.csv",
        metadata_filename="cot_metadata.json",
    ),
}


def split_dataset(
    dataset: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[tuple[int, dict[str, Any]]]]:
    """Split the dataset into demonstrations and the common evaluation set.

    The first five questions are demonstrations only. Evaluation questions keep
    their original 1-based positions, starting at question 6.
    """

    if len(dataset) <= DEMONSTRATION_COUNT:
        raise ValueError(
            f"Dataset must contain more than {DEMONSTRATION_COUNT} questions for the "
            "5/95 split."
        )

    demonstrations = list(dataset[:DEMONSTRATION_COUNT])
    evaluation = [
        (question_id, question)
        for question_id, question in enumerate(
            dataset[DEMONSTRATION_COUNT:], start=EVALUATION_START_ID
        )
    ]
    return demonstrations, evaluation


def _build_method_prompt(
    method: str,
    question: Mapping[str, Any],
    demonstrations: list[dict[str, Any]],
    template: str,
) -> str:
    if method == "zero_shot":
        return build_prompt(question, template)
    if method == "few_shot":
        return build_few_shot_prompt(question, demonstrations, template)
    if method == "cot":
        return build_cot_prompt(question, template)
    raise ValueError(f"Unknown method: {method}")


def run_experiment(
    method: str,
    limit: int | None = None,
    output_dir: str | Path = RESULTS_DIR,
    data_path: str | Path = DATA_PATH,
) -> pd.DataFrame:
    """Run one experiment method and save its CSV and metadata.

    ``limit`` is intended for development only. The default evaluates all 95
    questions from positions 6-100.
    """

    if method not in METHOD_SPECS:
        raise ValueError(f"Unknown method {method!r}. Choose from {sorted(METHOD_SPECS)}.")

    spec = METHOD_SPECS[method]
    config = load_config()
    dataset = load_dataset(data_path)
    demonstrations, evaluation = split_dataset(dataset)

    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be a positive integer.")
        evaluation = evaluation[:limit]

    if not evaluation:
        raise ValueError("No evaluation questions selected.")

    template = load_template(spec.prompt_path)
    llm = get_llm(config)
    results = []
    errors: list[dict[str, Any]] = []
    empty_response_count = 0

    for question_id, question in tqdm(evaluation, desc=spec.display_name):
        prompt = _build_method_prompt(method, question, demonstrations, template)

        api_failed = False
        error_message = ""
        start = time.perf_counter()
        try:
            raw_response = generate_response(llm, prompt)
        except Exception as exc:
            api_failed = True
            error_message = str(exc)
            raw_response = f"[API ERROR] {error_message}"
            errors.append({"question_id": question_id, "error": error_message})
        response_time = time.perf_counter() - start

        if not raw_response.strip():
            empty_response_count += 1

        predicted = "" if api_failed else extract_answer(raw_response)
        truth = question.get("answer")
        correct = False if api_failed else is_correct(predicted, truth)

        results.append(
            {
                "question_id": question_id,
                "question_type": question.get("question_type", ""),
                "question": question.get("question", ""),
                "ground_truth": truth,
                "raw_response": raw_response,
                "predicted_answer": predicted,
                "is_correct": correct,
                "response_time": round(response_time, 4),
            }
        )

    dataframe = pd.DataFrame(results, columns=RESULT_COLUMNS)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_csv = output_dir / spec.results_filename
    metadata_json = output_dir / spec.metadata_filename
    dataframe.to_csv(results_csv, index=False, encoding="utf-8-sig")

    correct_count = int(dataframe["is_correct"].sum())
    accuracy = calculate_accuracy(correct_count, len(dataframe))

    metadata = {
        "task": "Task 1 - Chinese Pharmacist Qualification Examination",
        "method": spec.display_name,
        "method_key": method,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dataset": str(data_path),
        "model": config.model,
        "temperature": config.temperature,
        "top_p": config.top_p,
        "max_tokens": config.max_tokens,
        "evaluation_question_count": len(dataframe),
        "evaluation_start_id": evaluation[0][0],
        "evaluation_end_id": evaluation[-1][0],
        "demonstration_count": len(demonstrations),
        "correct": correct_count,
        "accuracy": accuracy,
        "api_error_count": len(errors),
        "empty_response_count": empty_response_count,
        "errors": errors,
        "results_csv": str(results_csv),
    }
    metadata_json.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return dataframe
